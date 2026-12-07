"""Part 1 experiments: packing, micro-batch sizing + recomputation + compile, and 1-GPU CPU offload.

    python a2/bench_memory.py

Uses zero-recompute `chunked_lm_loss` by default. Writes:
  results/a2/packing.csv   padded vs. packed token utilization on coding_agent_v1
  results/a2/recompute.csv micro-batch size sweep (recompute False/True, eager vs torch.compile, 4 layers)
  results/a2/offload.csv   1-GPU full 16-layer throughput across global batch sizes
"""
import time

from common import write_csv
import torch

from core.data import SFTDataset, default_dataset_dir, num_real_tokens, pack_sft
from core.offload import CpuOffloadAdamW
from core.prof import median
from core.train import accumulated_step, make_optimizer
from models.olmoe import OLMOE_1B_7B, build_model
from roofline import PEAK_TFLOPS, flops_per_token


def bench_packing():
    ds = SFTDataset(default_dataset_dir() / "train.npz")
    examples = ds.take_tokens(200_000)
    rows = []
    for mb_tok in (4096, 8192, 16384):
        batches = pack_sft(examples, microbatch_tokens=mb_tok, device="cpu")
        real_toks = sum(num_real_tokens(b) for b in batches)
        pack_slots = len(batches) * mb_tok
        lens = [min(len(ex.tokens) - 1, mb_tok) for ex in examples if len(ex.tokens) >= 2]
        padded_slots = sum(len(lens[i : i + 8]) * max(lens[i : i + 8]) for i in range(0, len(lens), 8))
        rows.append(dict(
            microbatch_tokens=mb_tok,
            n_examples=len(lens),
            n_packed_batches=len(batches),
            real_tokens=real_toks,
            pack_efficiency=round(real_toks / pack_slots, 4),
            naive_pad_efficiency=round(real_toks / padded_slots, 4),
        ))
        print(f"[pack] mb={mb_tok:5d} batches={len(batches):3d} "
              f"packed_eff={rows[-1]['pack_efficiency']*100:.1f}% "
              f"padded_eff={rows[-1]['naive_pad_efficiency']*100:.1f}%")
    write_csv("packing.csv", rows)


def bench_recompute():
    """4-layer micro-batch size sweep holding chunked_lm_loss fixed:
    recompute=False vs True (eager), plus recompute=True with torch.compile."""
    ds = SFTDataset(default_dataset_dir() / "train.npz")
    examples = ds.take_tokens(60_000)
    cfg = OLMOE_1B_7B.with_(n_layers=4)

    rows = []
    configs = [
        (False, False),  # eager, no recompute
        (True, False),   # eager, recompute
        (True, True),    # torch.compile(dynamic=True), recompute
    ]
    for recompute, use_compile in configs:
        model = build_model(cfg, device="cuda", recompute=recompute)
        if use_compile:
            model.compile_blocks()
        opt = make_optimizer(model, lr=1e-5)

        for mb_tok in (1024, 2048, 4096, 8192, 16384):
            mbs = pack_sft(examples, microbatch_tokens=mb_tok, device="cuda")[:3]
            mb = mbs[0]
            toks = num_real_tokens(mb)
            avg_seq = int(toks / max(1, len(mb.seqs.cu_seqlens) - 1))
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                for k in range(2):
                    accumulated_step(model, opt, [mbs[k % len(mbs)]])
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                times = []
                for k in range(5):
                    s = torch.cuda.Event(enable_timing=True)
                    e = torch.cuda.Event(enable_timing=True)
                    s.record()
                    accumulated_step(model, opt, [mbs[k % len(mbs)]])
                    e.record()
                    torch.cuda.synchronize()
                    times.append(s.elapsed_time(e))
                ms = median(times)
                peak_gib = torch.cuda.max_memory_allocated() / 2**30
                tok_s = toks / (ms / 1e3)
                tflops = tok_s * flops_per_token(cfg, avg_seq, training=True) / 1e12
                status = "ok"
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                ms, peak_gib, tok_s, tflops, status = -1.0, -1.0, 0.0, 0.0, "oom"
            rows.append(dict(
                recompute=recompute,
                compile=use_compile,
                microbatch_tokens=mb_tok,
                tokens=toks,
                step_ms=round(ms, 2),
                tok_per_s=round(tok_s, 1),
                tflops=round(tflops, 2),
                mfu=round(tflops / PEAK_TFLOPS, 4),
                peak_gib=round(peak_gib, 2),
                status=status,
            ))
            print(f"[recomp={str(recompute):5s} compile={str(use_compile):5s}] mb={mb_tok:5d} "
                  f"ms={ms:7.2f} tok/s={tok_s:8.1f} TF/s={tflops:5.1f} peak={peak_gib:5.2f} GiB ({status})")
        del model, opt
        torch.cuda.empty_cache()
    write_csv("recompute.csv", rows)


def bench_offload():
    """Full 16-layer OLMoE on 1 L40 with recompute + compile + CpuOffloadAdamW across global batch sizes."""
    ds = SFTDataset(default_dataset_dir() / "train.npz")
    examples = ds.take_tokens(150_000)
    mbs_all = pack_sft(examples, microbatch_tokens=8192, device="cuda")

    model = build_model(OLMOE_1B_7B, device="cuda", recompute=True).compile_blocks()
    opt = CpuOffloadAdamW(model.parameters(), lr=1e-5)

    # Warmup (compile + allocate CPU optimizer moments)
    accumulated_step(model, opt, mbs_all[:2])
    torch.cuda.synchronize()

    rows = []
    for n_mbs in (1, 2, 4, 8, 16):
        mbs = mbs_all[:n_mbs]
        toks = sum(num_real_tokens(mb) for mb in mbs)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        accumulated_step(model, opt, mbs)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
        rows.append(dict(
            micro_batches=n_mbs,
            global_batch_tokens=toks,
            step_s=round(dt, 3),
            tok_per_s=round(toks / dt, 1),
            peak_gib=round(peak_gib, 2),
        ))
        print(f"[offload 1xL40 16L] mbs={n_mbs:2d} gtok={toks:6d} "
              f"step={dt:6.3f}s tok/s={toks/dt:8.1f} peak={peak_gib:5.2f} GiB")
    write_csv("offload.csv", rows)


def main():
    bench_packing()
    bench_recompute()
    bench_offload()


if __name__ == "__main__":
    main()
