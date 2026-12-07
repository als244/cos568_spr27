"""Part 3 microbenchmark: single MoE layer forward pass — DP=4 vs. EP=4 across tokens/rank.

Sweeps T in [64, 256, 1024, 4096, 8192, 16384] tokens/rank (4T global tokens across 4 GPUs)
for one OLMoE MoE layer (64 experts, top-8, D=2048, I=1024, bf16), holding weights & routing
apples-to-apples (both uniform balanced routing and learned pretrained routing):
  - DP=4: each GPU holds all 64 experts (805 MB) and runs its local T tokens (0 forward comm).
  - EP=4: each GPU holds 16 experts (201 MB) and pools 4T tokens via dispatch/combine AllToAll.

Usage:
    torchrun --standalone --nproc_per_node=4 a2/bench_moe_ep.py
"""
import argparse
import csv
import torch
import torch.distributed as dist

from common import RESULTS, save_plot, write_csv
from core.dist import init_distributed
from core.prof import cuda_time, median
from models.olmoe.config import OLMOE_1B_7B as cfg
from models.olmoe.model import MoE
from roofline import PEAK_TFLOPS


def moe_flops_per_rank(tokens_per_rank: int) -> float:
    """Exact bf16 GEMM FLOPs per rank for one MoE layer (router + 3 SwiGLU expert projections)."""
    D, I, E, k = cfg.hidden_size, cfg.intermediate_size, cfg.n_experts, cfg.top_k
    router = 2 * tokens_per_rank * D * E
    experts = tokens_per_rank * k * 3 * (2 * D * I)
    return float(router + experts)


def plot_moe_sweep(csv_name: str = "moe_dp_vs_ep.csv"):
    path = RESULTS / csv_name
    rows = list(csv.DictReader(path.open()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4))
    series = [
        ("dp", "uniform", "DP=4 (64 experts/GPU, 0 comm)", "#1d4ed8", "o-"),
        ("ep", "uniform", "EP=4 (16 experts/GPU, uniform)", "#15803d", "s-"),
        ("ep", "random",  "EP=4 (16 experts/GPU, skewed)",  "#d97706", "^--"),
    ]
    xs_all = sorted({int(r["tokens_per_rank"]) for r in rows})
    for mode, routing, label, color, fmt in series:
        sub = [r for r in rows if r["mode"] == mode and r["routing"] == routing]
        if not sub:
            continue
        sub.sort(key=lambda r: int(r["tokens_per_rank"]))
        xs = [int(r["tokens_per_rank"]) for r in sub]
        tfs = [float(r["tflops_per_gpu"]) for r in sub]
        ms = [float(r["ms"]) for r in sub]
        ax1.plot(xs, tfs, fmt, label=label, color=color, lw=2, ms=6)
        ax2.plot(xs, ms, fmt, label=label, color=color, lw=2, ms=6)

    ax1.axhline(109.0, color="#444444", ls="--", lw=1.1, alpha=0.8, label="L40 sustained GEMM (~109 TF/s)")
    ax1.set(xscale="log", xlabel="tokens per rank (T)", ylabel="Achieved TFLOP/s per GPU",
            title="Single MoE Layer Forward: DP=4 vs. EP=4 (Throughput)", ylim=(0, 120))
    ax1.xaxis.set_major_locator(FixedLocator(xs_all))
    ax1.xaxis.set_major_formatter(FixedFormatter([str(x) for x in xs_all]))
    ax1.xaxis.set_minor_locator(NullLocator())
    ax1.yaxis.set_minor_locator(NullLocator())
    ax1.grid(True, which="major", alpha=0.32, lw=0.75)
    ax1.legend(fontsize=8.0, loc="upper left", framealpha=0.92)

    ax2.set(xscale="log", yscale="log", xlabel="tokens per rank (T)", ylabel="Layer Forward Time (ms)",
            title="Single MoE Layer Forward: DP=4 vs. EP=4 (Latency)")
    ax2.xaxis.set_major_locator(FixedLocator(xs_all))
    ax2.xaxis.set_major_formatter(FixedFormatter([str(x) for x in xs_all]))
    ax2.yaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50, 100]))
    ax2.yaxis.set_major_formatter(FixedFormatter(["2", "5", "10", "20", "50", "100"]))
    ax2.xaxis.set_minor_locator(NullLocator())
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.grid(True, which="major", alpha=0.32, lw=0.75)
    ax2.legend(fontsize=8.2, loc="upper left", framealpha=0.92)

    fig.tight_layout()
    save_plot(fig, "moe_dp_vs_ep.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="64,256,1024,4096,8192,16384")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=25)
    p.add_argument("--csv", default="moe_dp_vs_ep.csv")
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()

    if args.plot:
        plot_moe_sweep(args.csv)
        return

    mesh = init_distributed(ep_size=4)
    assert mesh.world_size == 4, f"Expected 4 GPUs, got {mesh.world_size}"
    dev = torch.device(f"cuda:{mesh.local_rank}")
    token_list = [int(t) for t in args.tokens.split(",") if t.strip()]

    torch.manual_seed(42)
    moe_dp = MoE(cfg, impl="grouped", ep_group=None).to(dev, dtype=torch.bfloat16)
    moe_ep = MoE(cfg, impl="grouped", ep_group=mesh.ep_group).to(dev, dtype=torch.bfloat16)
    for m in (moe_dp, moe_ep):
        for param in m.parameters():
            torch.nn.init.normal_(param, std=0.02)

    rows = []
    configs = [
        ("dp", "uniform", moe_dp, True),
        ("ep", "uniform", moe_ep, True),
        ("ep", "random",  moe_ep, False),
    ]
    for mode, routing, mod, uniform in configs:
        mod.force_uniform_routing = uniform
        for T in token_list:
            torch.manual_seed(100 + mesh.rank)
            x = torch.randn(T, cfg.hidden_size, device=dev, dtype=torch.bfloat16)
            with torch.no_grad():
                def _run():
                    return mod(x)
                dist.barrier()
                ms = median(cuda_time(_run, warmup=args.warmup, iters=args.iters))
                ms_t = torch.tensor(ms, device=dev)
                dist.all_reduce(ms_t, op=dist.ReduceOp.MAX)
                ms = float(ms_t.item())
            flops = moe_flops_per_rank(T)
            tflops = flops / (ms * 1e-3) / 1e12
            rows_per_exp = (T * cfg.top_k / cfg.n_experts) if mode == "dp" else (4 * T * cfg.top_k / cfg.n_experts)
            if mesh.rank == 0:
                rows.append(dict(
                    mode=mode,
                    routing=routing,
                    gpus=4,
                    tokens_per_rank=T,
                    rows_per_expert=round(rows_per_exp, 1),
                    ms=round(ms, 4),
                    tflops_per_gpu=round(tflops, 2),
                ))
                print(f"[{mode:2s} {routing:7s}] T={T:5d} (rows/exp={rows_per_exp:6.1f})  {ms:7.3f} ms  {tflops:6.2f} TF/s/gpu")

    if mesh.rank == 0:
        write_csv(args.csv, rows)
        plot_moe_sweep(args.csv)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
