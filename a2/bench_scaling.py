"""Parts 2 & 3 benchmark: 1/2/4/8 GPU scaling for Offload, DDP, DP+ZeRO-1, EP, and Hybrid DP x EP.

Defaults: recompute=True, zero-recompute chunked_lm_loss=True, torch.compile=True.
Supports `--profile-range` for Nsight Systems `--capture-range=cudaProfilerApi` over steady-state steps.

Examples:
    python a2/bench_scaling.py --mode offload --microbatch-tokens 16384 --global-batch-tokens 131072
    torchrun --standalone --nproc_per_node=4 a2/bench_scaling.py --mode dp_zero1 --microbatch-tokens 16384 --global-batch-tokens 131072 --append
    torchrun --standalone --nproc_per_node=4 a2/bench_scaling.py --mode ddp --n-layers 4 --microbatch-tokens 8192 --global-batch-tokens 65536 --csv ddp_vs_zero1.csv
    python a2/bench_scaling.py --plot
"""
import argparse
import csv
import os
import resource
import time

from common import RESULTS, save_plot, write_csv
import torch
import torch.distributed as dist

from core.data import SFTDataset, default_dataset_dir, num_real_tokens, pack_sft
from core.dist import Zero1Optimizer, ddp_step, init_distributed, zero1_step
from core.offload import CpuOffloadAdamW
from core.prof import median, nvtx
from core.train import accumulated_step, make_optimizer
from models.olmoe import OLMOE_1B_7B, build_model, load_model
from roofline import PEAK_TFLOPS, mfu


def plot_scaling(csv_name: str = "scaling.csv"):
    path = RESULTS / csv_name
    rows = list(csv.DictReader(path.open()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

    gpus_present = sorted({int(r["gpus"]) for r in rows}) or [1, 2, 4]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4))
    modes = ["offload", "ddp_offload", "dp_zero1", "ep", "hybrid"]
    labels = {
        "offload": "1-GPU CPU Offload",
        "ddp_offload": "DDP + CPU Offload",
        "dp_zero1": "DP + ZeRO-1 (RS+AG)",
        "ep": "Pure EP (AllToAll)",
        "hybrid": "Hybrid DP x EP",
    }
    colors = {
        "offload": "#64748b",
        "ddp_offload": "#d97706",
        "dp_zero1": "#1d4ed8",
        "ep": "#15803d",
        "hybrid": "#7c3aed",
    }
    for m in modes:
        sub = [r for r in rows if r["mode"] == m]
        if not sub:
            continue
        sub.sort(key=lambda r: (int(r["gpus"]), int(r["ep_size"])))
        xs = [int(r["gpus"]) for r in sub]
        ys = [float(r.get("tok_per_s_per_gpu", float(r["tok_per_s"]) / int(r["gpus"]))) for r in sub]
        mem = [float(r["peak_gib"]) for r in sub]
        ax1.plot(xs, ys, "o-", label=labels[m], color=colors[m], lw=2, ms=6.5)
        ax2.plot(xs, mem, "s-", label=labels[m], color=colors[m], lw=2, ms=6.5)
        for x, y, r in zip(xs, ys, sub):
            if m == "hybrid":
                ax1.annotate(f"DP{r['dp_size']}xEP{r['ep_size']}", (x, y),
                             textcoords="offset points", xytext=(-6, 8), ha="right", fontsize=8.2)

    ax1.set(xlabel="GPUs (NVIDIA L40, PCIe)", ylabel="Throughput per GPU (tokens / s / GPU)",
            title="Full 16-Layer OLMoE Throughput per GPU", xticks=gpus_present, ylim=(0, max(7800, ax1.get_ylim()[1] * 1.12)))
    ax1.xaxis.set_minor_locator(NullLocator())
    ax1.yaxis.set_minor_locator(NullLocator())
    ax1.grid(True, which="major", alpha=0.32, lw=0.75)
    ax1.legend(fontsize=8.2, loc="lower left", framealpha=0.92)

    ax2.axhline(44.4, color="#b91c1c", ls="--", lw=1.3, label="L40 VRAM (44.4 GiB)")
    ax2.set(xlabel="GPUs (NVIDIA L40, PCIe)", ylabel="Peak GPU Memory (GiB / GPU)",
            title="Peak Memory per GPU", xticks=gpus_present, ylim=(0, 49))
    ax2.xaxis.set_minor_locator(NullLocator())
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.grid(True, which="major", alpha=0.32, lw=0.75)
    ax2_r = ax2.twinx()
    ax2_r.set_ylim(ax2.get_ylim())
    ax2_r.yaxis.set_major_locator(FixedLocator([44.4]))
    ax2_r.yaxis.set_major_formatter(FixedFormatter(["44.4"]))
    ax2_r.tick_params(axis="y", labelsize=9, colors="#b91c1c", length=5)
    for lbl in ax2_r.get_yticklabels():
        lbl.set_fontweight("bold")
    ax2.legend(fontsize=8.2, loc="lower left", framealpha=0.92)

    fig.tight_layout()
    save_plot(fig, "scaling.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["offload", "ddp", "ddp_offload", "dp_zero1", "ep", "hybrid"], default="dp_zero1")
    p.add_argument("--ep-size", type=int, default=1)
    p.add_argument("--n-layers", type=int, default=16)
    p.add_argument("--microbatch-tokens", type=int, default=8192)
    p.add_argument("--global-batch-tokens", type=int, default=131072)
    p.add_argument("--compile", action="store_true", default=True)
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--pretrained", action="store_true", help="Load pretrained OLMoE weights (e.g. for real EP routing skew)")
    p.add_argument("--routing", choices=["learned", "uniform"], default="learned",
                   help="Routing mode: learned (router top-k) or uniform (round-robin balanced baseline)")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=4)
    p.add_argument("--profile-range", action="store_true",
                   help="Emit cudaProfilerStart/Stop around timed steps (for nsys --capture-range=cudaProfilerApi)")
    p.add_argument("--csv", default="scaling.csv")
    p.add_argument("--append", action="store_true")
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()

    if args.plot:
        plot_scaling(args.csv)
        return

    ep_size = args.ep_size if args.mode in ("ep", "hybrid") else 1
    mesh = init_distributed(ep_size=ep_size)
    if args.mode == "ep":
        assert mesh.ep_size == mesh.world_size, f"--mode ep requires --ep-size == world_size ({mesh.world_size})"

    target_mbs = max(mesh.world_size, round(args.global_batch_tokens / args.microbatch_tokens))
    target_mbs = max(mesh.world_size, (target_mbs // mesh.world_size) * mesh.world_size)
    ds = SFTDataset(default_dataset_dir() / "train.npz")
    examples = ds.take_tokens(int(target_mbs * args.microbatch_tokens * 1.15))
    all_mbs = pack_sft(examples, microbatch_tokens=args.microbatch_tokens, device="cpu")
    while len(all_mbs) < target_mbs:
        all_mbs.append(all_mbs[len(all_mbs) % len(all_mbs)])
    all_mbs = all_mbs[:target_mbs]

    dev = torch.device(f"cuda:{mesh.local_rank}")
    local_mbs = [
        type(mb)(mb.tokens.to(dev), mb.targets.to(dev),
                 type(mb.seqs)(mb.seqs.cu_seqlens.to(dev), mb.seqs.max_seqlen), mb.real_tokens)
        for mb in all_mbs[mesh.rank :: mesh.world_size]
    ]
    global_tokens = sum(num_real_tokens(mb) for mb in all_mbs)

    cfg = OLMOE_1B_7B.with_(n_layers=args.n_layers)
    if args.pretrained:
        model = load_model(n_layers=args.n_layers, device=dev, recompute=True, ep_group=mesh.ep_group)
    else:
        model = build_model(cfg, device=dev, recompute=True, ep_group=mesh.ep_group)
    if args.routing == "uniform":
        for layer in model.layers:
            layer.moe.force_uniform_routing = True

    ep_mean_skew, ep_worst_skew = 1.0, 1.0
    if mesh.ep_size > 1:
        local_e = cfg.n_experts // mesh.ep_size
        layer_skews = []
        hooks = []
        def _make_hook():
            def _hook(mod, inp, out):
                _, experts = mod.route(inp[0])
                rank_ids = experts.reshape(-1) // local_e
                counts = torch.bincount(rank_ids, minlength=mesh.ep_size).to(torch.float32)
                dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=mesh.ep_group)
                mean_c = counts.mean().clamp_min(1.0)
                layer_skews.append((counts.max() / mean_c).item())
            return _hook
        for layer in model.layers:
            hooks.append(layer.moe.register_forward_hook(_make_hook()))
        with torch.no_grad():
            model(local_mbs[0].tokens, local_mbs[0].seqs, return_hidden=True)
        for h in hooks:
            h.remove()
        if layer_skews:
            ep_mean_skew = sum(layer_skews) / len(layer_skews)
            ep_worst_skew = max(layer_skews)

    if args.compile:
        model.compile_blocks()

    if args.mode in ("offload", "ddp_offload"):
        if mesh.world_size > 1:
            torch.set_num_threads(max(1, (os.cpu_count() or 8) // mesh.world_size))
        opt = CpuOffloadAdamW(model.parameters(), lr=1e-5)
    elif args.mode == "ddp":
        opt = make_optimizer(model, lr=1e-5)
    else:
        opt = Zero1Optimizer(model.named_parameters(), dp_group=mesh.dp_group, ep_group=mesh.ep_group, lr=1e-5)

    def one_step():
        if args.mode == "offload" or mesh.world_size == 1:
            return accumulated_step(model, opt, local_mbs, chunked_head=True)
        if args.mode in ("ddp", "ddp_offload"):
            return ddp_step(model, opt, local_mbs, dp_group=mesh.dp_group, ep_group=mesh.ep_group, chunked_head=True)
        return zero1_step(model, opt, local_mbs, chunked_head=True)

    # Warmup (includes torch.compile + allocator warmup)
    for _ in range(args.warmup):
        one_step()
    torch.cuda.synchronize()
    if dist.is_initialized():
        dist.barrier()
    torch.cuda.reset_peak_memory_stats()

    if args.profile_range:
        torch.cuda.cudart().cudaProfilerStart()

    times = []
    for it in range(args.iters):
        if dist.is_initialized():
            dist.barrier()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with nvtx(f"step_{it}"):
            one_step()
        torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()
        times.append(time.perf_counter() - t0)

    if args.profile_range:
        torch.cuda.cudart().cudaProfilerStop()

    step_s = median(times)
    tok_per_s = global_tokens / step_s
    tok_per_s_per_gpu = tok_per_s / mesh.world_size
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    peak_t = torch.tensor(peak_gib, device=dev)
    host_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    host_t = torch.tensor(host_gib, device=dev)
    if dist.is_initialized():
        dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)
        dist.all_reduce(host_t, op=dist.ReduceOp.SUM)
    max_peak_gib = float(peak_t.item())
    agg_host_gib = float(host_t.item())
    avg_seqlen = int(sum(num_real_tokens(mb) / max(1, len(mb.seqs.cu_seqlens) - 1) for mb in all_mbs) / len(all_mbs))
    agg_mfu = mfu(cfg, avg_seqlen, tok_per_s_per_gpu, training=True)
    tflops_per_gpu = agg_mfu * PEAK_TFLOPS

    if mesh.rank == 0:
        row = dict(
            mode=args.mode,
            weights="pretrained" if args.pretrained else "random",
            routing=args.routing,
            n_layers=args.n_layers,
            gpus=mesh.world_size,
            dp_size=mesh.dp_size,
            ep_size=mesh.ep_size,
            compile=args.compile,
            microbatch_tokens=args.microbatch_tokens,
            global_batch_tokens=global_tokens,
            step_s=round(step_s, 4),
            tok_per_s=round(tok_per_s, 1),
            tok_per_s_per_gpu=round(tok_per_s_per_gpu, 1),
            tflops_per_gpu=round(tflops_per_gpu, 2),
            mfu=round(agg_mfu, 4),
            peak_gib=round(max_peak_gib, 2),
            peak_host_gib=round(agg_host_gib, 2),
            ep_max_over_mean=round(ep_mean_skew, 3),
            ep_worst_layer=round(ep_worst_skew, 3),
        )
        skew_str = f" skew={ep_mean_skew:.2f}x(max {ep_worst_skew:.2f}x)" if mesh.ep_size > 1 else ""
        print(f"[{args.mode:11s}] {row['weights']:10s} {args.routing:7s} L={args.n_layers:2d} gpus={mesh.world_size} DP={mesh.dp_size} EP={mesh.ep_size} "
              f"mb={args.microbatch_tokens} gtok={global_tokens} step={step_s:.3f}s tok/s={tok_per_s:,.1f} "
              f"({tok_per_s_per_gpu:,.1f}/gpu, {tflops_per_gpu:.1f} TF/s/g, MFU={agg_mfu*100:.1f}%) peak_gpu={max_peak_gib:.2f} GiB peak_host={agg_host_gib:.2f} GiB{skew_str}")
        if not args.profile_range:
            write_csv(args.csv, [row], append=args.append)

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
