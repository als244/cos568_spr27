"""Part 4: Fine-tune OLMoE-1B-7B into a mini coding agent using your A2 distributed trainer.

Fixed-wallclock-time mode (default: 20 min on 4x L40 — faster systems code trains more tokens!):
    torchrun --standalone --nproc_per_node=4 a2/finetune.py \
        --time-limit-min 20 \
        --microbatch-tokens 8192 \
        --global-batch-tokens 131072 \
        --lr 1e-4 \
        --out-dir /scratch/$USER/olmoe_sft

Fixed-token mode (optional, e.g. for quick debugging):
    torchrun --standalone --nproc_per_node=4 a2/finetune.py \
        --target-tokens 10000000 \
        --microbatch-tokens 8192 \
        --global-batch-tokens 65536 \
        --lr 1e-4 \
        --out-dir /scratch/$USER/olmoe_sft_10m

Defaults: pure PyTorch BF16, recompute=True, zero-recompute chunked_lm_loss=True,
torch.compile(dynamic=True)=True, and ZeRO-1 (reduce_scatter_single + all_gather_single).
"""
import argparse
import json
import math
from pathlib import Path
import resource
import time

from common import RESULTS
import torch
import torch.distributed as dist

from core.data import IGNORE_INDEX, SFTDataset, default_dataset_dir, num_real_tokens, pack_sft
from core.dist import Zero1Optimizer, init_distributed, zero1_step
from core.offload import CpuOffloadAdamW
from core.train import accumulated_step, chunked_lm_loss, cosine_lr, set_lr
from models.olmoe import OLMOE_1B_7B, load_model, save_hf
from roofline import PEAK_TFLOPS, flops_per_token

BUCKET_ORDER = ("general_instruct", "python_coding", "tool_calling", "coding_agent")


def time_cosine_lr(progress: float, max_lr: float, warmup_ratio: float = 0.05, min_lr_ratio: float = 0.1) -> float:
    """Cosine LR schedule parameterized by normalized progress in [0, 1]."""
    p = max(0.0, min(1.0, progress))
    if warmup_ratio > 0 and p < warmup_ratio:
        return max_lr * max(1e-3, p / warmup_ratio)
    frac = (p - warmup_ratio) / max(1e-6, 1.0 - warmup_ratio)
    return max_lr * (min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * frac)))


@torch.no_grad()
def evaluate_buckets(model, val_batches: dict[str, list], device, rank: int, world_size: int) -> dict[str, float]:
    """Compute exact per-bucket mean cross-entropy loss across all validation tokens."""
    prev_recompute = model.recompute
    model.recompute = False
    model.eval()
    results = {}
    total_ce, total_sup = 0.0, 0
    for bucket in BUCKET_ORDER:
        mbs = val_batches[bucket]
        ce_sum = torch.zeros((), device=device, dtype=torch.float64)
        sup_sum = torch.zeros((), device=device, dtype=torch.int64)
        for mb in mbs[rank::world_size]:
            tokens = mb.tokens.to(device, non_blocking=True)
            targets = mb.targets.to(device, non_blocking=True)
            seqs = type(mb.seqs)(mb.seqs.cu_seqlens.to(device, non_blocking=True), mb.seqs.max_seqlen)
            sup = int((targets != IGNORE_INDEX).sum().item())
            if sup == 0:
                continue
            hidden = model(tokens, seqs, return_hidden=True)
            loss = chunked_lm_loss(hidden, model.lm_head, targets, n_tokens=1)  # summed CE
            ce_sum += loss.double()
            sup_sum += sup
        if dist.is_initialized() and world_size > 1:
            dist.all_reduce(ce_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(sup_sum, op=dist.ReduceOp.SUM)
        s = int(sup_sum.item())
        c = float(ce_sum.item())
        results[bucket] = round(c / max(1, s), 4)
        total_ce += c
        total_sup += s
    results["mean"] = round(sum(results[b] for b in BUCKET_ORDER) / len(BUCKET_ORDER), 4)
    results["w_mean"] = round(total_ce / max(1, total_sup), 4)
    model.train()
    model.recompute = prev_recompute
    return results


def _print_val_table(step: int, tokens_seen: int, m: dict[str, float], base: dict[str, float] | None = None):
    print("\n" + "─" * 96, flush=True)
    print(f"  VAL @ step {step:4d} ({tokens_seen/1e6:5.2f}M tok) │ "
          f"general={m['general_instruct']:.4f}  python={m['python_coding']:.4f}  "
          f"tools={m['tool_calling']:.4f}  agent={m['coding_agent']:.4f}", flush=True)
    delta = ""
    if base is not None:
        dm = m["mean"] - base["mean"]
        da = m["coding_agent"] - base["coding_agent"]
        delta = f"   (Δmean={dm:+.4f}, Δagent={da:+.4f})"
    print(f"                             │ mean={m['mean']:.4f}  w_mean={m['w_mean']:.4f}{delta}", flush=True)
    print("─" * 96, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--time-limit-min", type=float, default=20.0,
                   help="Fixed training wall-clock budget in minutes (excludes validation & checkpoint save; ignored if --target-tokens is set)")
    p.add_argument("--target-tokens", type=int, default=None,
                   help="Optional fixed token budget (overrides --time-limit-min)")
    p.add_argument("--max-steps", type=int, default=None,
                   help="Optional fixed optimizer step cap (used for fast CHALLENGE_SMOKE=1 admission checks)")
    p.add_argument("--skip-val", action="store_true", default=False,
                   help="Skip initial/periodic/final validation passes (used for fast smoke checks)")
    p.add_argument("--global-batch-tokens", type=int, default=131_072)
    p.add_argument("--microbatch-tokens", type=int, default=8_192)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--ep-size", type=int, default=1)
    p.add_argument("--compile", action="store_true", default=True)
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--eval-every", type=int, default=95)
    p.add_argument("--log-every", type=int, default=15)
    p.add_argument("--val-tokens-per-bucket", type=int, default=32_768)
    p.add_argument("--out-dir", type=str, required=True, help="Output directory for exported HF checkpoint")
    p.add_argument("--log-file", type=str, default=str(RESULTS / "finetune_log.jsonl"))
    args = p.parse_args()

    mesh = init_distributed(ep_size=args.ep_size)
    dev = torch.device(f"cuda:{mesh.local_rank}")

    data_dir = default_dataset_dir()
    train_ds = SFTDataset(data_dir / "train.npz")
    val_ds = SFTDataset(data_dir / "val.npz")

    use_time_budget = args.target_tokens is None and args.max_steps is None
    if args.max_steps is not None:
        pack_tokens = args.max_steps * args.global_batch_tokens + 4 * args.microbatch_tokens
    elif args.target_tokens is not None:
        pack_tokens = args.target_tokens
    else:
        pack_tokens = 105_000_000

    t_pack = time.perf_counter()
    train_examples = train_ds.take_tokens(pack_tokens)
    all_train_mbs = pack_sft(train_examples, microbatch_tokens=args.microbatch_tokens, device="cpu")
    val_by_bucket = val_ds.by_bucket(max_tokens_per_bucket=args.val_tokens_per_bucket)
    val_batches = {b: pack_sft(val_by_bucket[b], microbatch_tokens=args.microbatch_tokens, device="cpu")
                   for b in BUCKET_ORDER}
    if mesh.rank == 0:
        print(f"[data] packed {len(train_examples):,} ex -> {len(all_train_mbs):,} mbs in {time.perf_counter()-t_pack:.1f}s", flush=True)

    mbs_per_step = max(mesh.world_size, round(args.global_batch_tokens / args.microbatch_tokens))
    mbs_per_step = max(mesh.world_size, (mbs_per_step // mesh.world_size) * mesh.world_size)
    avail_steps = len(all_train_mbs) // mbs_per_step
    assert avail_steps >= 1, "Not enough packed micro-batches for a single step"

    total_steps = min(avail_steps, args.max_steps) if args.max_steps is not None else (avail_steps if not use_time_budget else 10_000_000)
    warmup_steps = max(1, int(avail_steps * args.warmup_ratio))
    time_limit_s = (args.time_limit_min * 60.0) if use_time_budget else None
    planned_tokens = sum(num_real_tokens(mb) for mb in all_train_mbs[: avail_steps * mbs_per_step])

    if mesh.rank == 0:
        budget_desc = f"time_limit={args.time_limit_min:.1f}m" if use_time_budget else f"steps={total_steps} tokens={planned_tokens:,}"
        print(f"[plan] world={mesh.world_size} (DP={mesh.dp_size}, EP={mesh.ep_size}, compile={args.compile}) "
              f"mb={args.microbatch_tokens} mbs/step={mbs_per_step} {budget_desc} lr={args.lr}", flush=True)

    model = load_model(device=dev, recompute=True, ep_group=mesh.ep_group)
    if args.compile:
        model.compile_blocks()

    if mesh.world_size == 1:
        opt = CpuOffloadAdamW(model.parameters(), lr=args.lr)
    else:
        opt = Zero1Optimizer(model.named_parameters(), dp_group=mesh.dp_group, ep_group=mesh.ep_group, lr=args.lr)

    RESULTS.mkdir(parents=True, exist_ok=True)
    log_f = open(args.log_file, "w") if mesh.rank == 0 else None

    val0 = {} if args.skip_val else evaluate_buckets(model, val_batches, dev, mesh.rank, mesh.world_size)
    avg_seqlen = int(sum(num_real_tokens(mb) / max(1, len(mb.seqs.cu_seqlens) - 1) for mb in all_train_mbs[:64]) / min(64, len(all_train_mbs)))
    fpt = flops_per_token(OLMOE_1B_7B, avg_seqlen, training=True)

    if mesh.rank == 0:
        if not args.skip_val:
            _print_val_table(0, 0, val0)
            log_f.write(json.dumps({"event": "val", "step": 0, "tokens": 0, **val0}) + "\n")
        log_f.flush()
        print(
            f"\n{'step':>10s} │ {'tokens':>7s} │ {'loss':>7s} │ {'lr':>8s} │ "
            f"{'tok/s':>8s} │ {'tok/s/g':>7s} │ {'TF/s/g':>6s} │ {'MFU':>5s} │ {'peak':>6s} │ {'rem':>6s}",
            flush=True,
        )
        print("─" * 102, flush=True)

    tokens_seen = 0
    sup_seen = 0
    train_elapsed_s = 0.0
    tok_win = 0
    win_elapsed_s = 0.0
    val_metrics = val0
    steps_done = 0
    mid_val_done = False

    if dist.is_initialized():
        dist.barrier()
    torch.cuda.synchronize()

    for step in range(total_steps):
        if use_time_budget:
            lr = time_cosine_lr(train_elapsed_s / max(1.0, time_limit_s), args.lr,
                                warmup_ratio=args.warmup_ratio, min_lr_ratio=args.min_lr_ratio)
        else:
            lr = cosine_lr(step, total_steps, args.lr, warmup_steps=warmup_steps, min_lr_ratio=args.min_lr_ratio)
        set_lr(opt, lr)

        idx = step % avail_steps
        step_mbs_cpu = all_train_mbs[idx * mbs_per_step : (idx + 1) * mbs_per_step]
        step_tokens = sum(num_real_tokens(mb) for mb in step_mbs_cpu)
        local_mbs = [
            type(mb)(mb.tokens.to(dev, non_blocking=True),
                     mb.targets.to(dev, non_blocking=True),
                     type(mb.seqs)(mb.seqs.cu_seqlens.to(dev, non_blocking=True), mb.seqs.max_seqlen),
                     mb.real_tokens)
            for mb in step_mbs_cpu[mesh.rank :: mesh.world_size]
        ]

        t_step0 = time.perf_counter()
        if mesh.world_size == 1:
            loss, sup = accumulated_step(model, opt, local_mbs)
        else:
            loss, sup = zero1_step(model, opt, local_mbs)
        torch.cuda.synchronize()
        step_dt = time.perf_counter() - t_step0

        steps_done = step + 1
        tokens_seen += step_tokens
        sup_seen += sup
        tok_win += step_tokens
        train_elapsed_s += step_dt
        win_elapsed_s += step_dt

        # Synchronize stop decision across ranks from rank 0 so no rank hangs in NCCL
        should_stop = False
        if use_time_budget:
            stop_t = torch.tensor(1 if (mesh.rank == 0 and train_elapsed_s >= time_limit_s) else 0, device=dev)
            if dist.is_initialized():
                dist.broadcast(stop_t, src=0)
            should_stop = bool(stop_t.item())
        else:
            should_stop = (steps_done >= total_steps)

        if mesh.rank == 0 and (steps_done % args.log_every == 0 or step == 0 or should_stop):
            tps = tok_win / max(1e-6, win_elapsed_s)
            tps_gpu = tps / mesh.world_size
            tflops_gpu = (tps_gpu * fpt) / 1e12
            mfu_pct = 100.0 * tflops_gpu / PEAK_TFLOPS
            avg_tps = tokens_seen / max(1e-6, train_elapsed_s)
            rem_s = max(0.0, time_limit_s - train_elapsed_s) if use_time_budget else max(0, planned_tokens - tokens_seen) / max(1.0, avg_tps)
            peak = torch.cuda.max_memory_allocated() / 2**30
            step_lbl = f"{steps_done:4d}/time " if use_time_budget else f"{steps_done:4d}/{total_steps:<5d}"
            print(
                f"{step_lbl} │ {tokens_seen/1e6:6.2f}M │ {loss:7.4f} │ {lr:8.2e} │ "
                f"{tps:8,.0f} │ {tps_gpu:7,.0f} │ {tflops_gpu:6.1f} │ {mfu_pct:4.1f}% │ {peak:5.1f}G │ {rem_s:5.0f}s",
                flush=True,
            )
            log_f.write(json.dumps({
                "event": "train", "step": steps_done, "tokens": tokens_seen, "sup_tokens": sup_seen,
                "loss": round(loss, 4), "lr": lr, "tok_per_s": round(tps, 1),
                "tok_per_s_per_gpu": round(tps_gpu, 1), "tflops_per_gpu": round(tflops_gpu, 2),
                "mfu_pct": round(mfu_pct, 2), "elapsed_s": round(train_elapsed_s, 1),
            }) + "\n")
            log_f.flush()
            tok_win, win_elapsed_s = 0, 0.0

        do_mid_val = False
        if use_time_budget and not mid_val_done:
            mid_t = torch.tensor(1 if (mesh.rank == 0 and train_elapsed_s >= 0.5 * time_limit_s) else 0, device=dev)
            if dist.is_initialized():
                dist.broadcast(mid_t, src=0)
            if bool(mid_t.item()):
                mid_val_done = True
                do_mid_val = True

        if not args.skip_val and (should_stop or do_mid_val or (not use_time_budget and steps_done % args.eval_every == 0)):
            val_metrics = evaluate_buckets(model, val_batches, dev, mesh.rank, mesh.world_size)
            if mesh.rank == 0:
                _print_val_table(steps_done, tokens_seen, val_metrics, base=val0)
                log_f.write(json.dumps({"event": "val", "step": steps_done, "tokens": tokens_seen, **val_metrics}) + "\n")
                log_f.flush()

        if should_stop:
            break

    if dist.is_initialized():
        dist.barrier()

    out_dir = Path(args.out_dir)
    if mesh.rank == 0:
        print(f"[save] exporting HF checkpoint to {out_dir} ...", flush=True)
    save_hf(model, out_dir)
    peak_gpu_t = torch.tensor(torch.cuda.max_memory_allocated() / 2**30, device=dev)
    peak_host_t = torch.tensor(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), device=dev)
    if dist.is_initialized():
        dist.all_reduce(peak_gpu_t, op=dist.ReduceOp.MAX)
        dist.all_reduce(peak_host_t, op=dist.ReduceOp.SUM)
    max_peak_gib = float(peak_gpu_t.item())
    agg_host_gib = float(peak_host_t.item())

    if mesh.rank == 0:
        avg_tps = tokens_seen / max(1e-6, train_elapsed_s)
        summary = {
            "budget_mode": "time_limit_min" if use_time_budget else "target_tokens",
            "time_limit_min": args.time_limit_min if use_time_budget else None,
            "total_steps": steps_done,
            "tokens_seen": tokens_seen,
            "sup_tokens_seen": sup_seen,
            "elapsed_s": round(train_elapsed_s, 1),
            "avg_tok_per_s": round(avg_tps, 1),
            "avg_tflops_per_gpu": round((avg_tps / mesh.world_size) * fpt / 1e12, 2),
            "peak_gib": round(max_peak_gib, 2),
            "peak_host_gib": round(agg_host_gib, 2),
            "lr": args.lr,
            "microbatch_tokens": args.microbatch_tokens,
            "global_batch_tokens": args.global_batch_tokens,
            "val_step0": val0,
            "val_final": val_metrics,
            "out_dir": str(out_dir),
        }
        (RESULTS / "finetune_summary.json").write_text(json.dumps(summary, indent=2))
        log_f.close()
        print(f"[done] {tokens_seen/1e6:.2f}M tokens in {train_elapsed_s/60:.1f} min "
              f"({summary['avg_tok_per_s']:,.0f} tok/s, {summary['avg_tflops_per_gpu']:.1f} TF/s/g), "
              f"val_final={val_metrics}")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
