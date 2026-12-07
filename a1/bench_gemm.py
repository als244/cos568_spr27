"""Exercise 4: measure matrix multiplies and place them on the L40 roofline.

    python a1/bench_gemm.py        # writes results/a1/gemm.csv, roofline.png, gemm_sustained.csv

For each GEMM shape that appears in OLMoE, sweeps M, the number of rows
(tokens), and times  C = torch.matmul(A, B)  in bf16, for A: [M, k] and B: [k, n]. Then runs one
large GEMM back to back for a few seconds, starting from an idle GPU.
"""
import time

from common import require_gpu, save_plot, steady_ms, write_csv

import torch

from models.olmoe.config import OLMOE_1B_7B as cfg
from core.prof import GpuMonitor, cuda_time, median
from roofline import PEAK_GBPS, PEAK_TFLOPS, gemm_bytes, gemm_flops, roofline_tflops

H, I, V = cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size
SHAPES = {  # name: (n, k)
    "attention q_proj": (H, H),
    "expert gate_proj": (I, H),
    "expert down_proj": (H, I),
    "lm_head": (V, H),
    "square, n = k = 8192": (8192, 8192),
}
ROWS = [2**i for i in range(0, 16)]


def main():
    require_gpu()
    rows = []
    for name, (n, k) in SHAPES.items():
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        for m in ROWS:
            a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            ms = steady_ms(lambda: torch.matmul(a, b))
            flops, nbytes = gemm_flops(m, n, k), gemm_bytes(m, n, k)
            rows.append(dict(shape=name, m=m, n=n, k=k, ms=ms,
                             intensity=flops / nbytes,
                             tflops=flops / ms / 1e9,
                             gbps=nbytes / ms / 1e6,
                             roofline_tflops=roofline_tflops(flops / nbytes)))
            print(f"{name:22s} M={m:6d}  {ms:9.4f} ms  {rows[-1]['tflops']:7.2f} TFLOP/s  "
                  f"{rows[-1]['gbps']:7.1f} GB/s  intensity {flops / nbytes:7.1f}")
    write_csv("gemm.csv", rows)
    plot(rows)
    sustained()


def sustained(n: int = 8192, seconds: float = 60.0):
    """Start from an idle GPU and run one large GEMM back to back for a minute, watching the GPU's
    clock, power and temperature."""
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    torch.matmul(a, b)  # once, untimed: the result's memory is then in PyTorch's cache
    torch.cuda.synchronize()
    time.sleep(5)  # then let the GPU idle
    rows, start, shown = [], time.time(), -5.0
    while time.time() - start < seconds:
        with GpuMonitor(interval=0.02) as mon:
            ms = median(cuda_time(lambda: torch.matmul(a, b), warmup=0, iters=8))
        rows.append(dict(seconds=round(time.time() - start, 2), tflops=round(gemm_flops(n, n, n) / ms / 1e9, 1),
                         clock_mhz=round(mon.clock_mhz), power_w=round(mon.power_w), temp_c=round(mon.temp_c)))
        if rows[-1]["seconds"] < 1 or rows[-1]["seconds"] - shown >= 5:  # the first second in full, then every 5 s
            shown = rows[-1]["seconds"]
            print(f"t = {rows[-1]['seconds']:5.2f} s  {rows[-1]['tflops']:6.1f} TFLOP/s  clock {rows[-1]['clock_mhz']} MHz  "
                  f"power {rows[-1]['power_w']} W  {rows[-1]['temp_c']} C")
    write_csv("gemm_sustained.csv", rows)


def plot(rows):
    """Measured TFLOP/s against arithmetic intensity, over the roofline."""
    import statistics
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

    ridge = PEAK_TFLOPS * 1e3 / PEAK_GBPS
    hi = [r["tflops"] for r in rows if r["intensity"] >= 2 * ridge]
    plateau = statistics.median(hi) if hi else None

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    xs = sorted([2.0**i for i in range(-1, 14)] + [ridge])
    ax.plot(xs, [roofline_tflops(x) for x in xs], "k-", lw=1.8, zorder=4,
            label=f"roofline ({PEAK_TFLOPS:.0f} TFLOP/s, {PEAK_GBPS:.0f} GB/s)")
    for name in SHAPES:
        pts = [r for r in rows if r["shape"] == name]
        ax.plot([r["intensity"] for r in pts], [r["tflops"] for r in pts], "o-", ms=3.2, lw=1.4, label=name)
    ax.set(xscale="log", yscale="log", xlabel="arithmetic intensity (FLOPs per byte)",
           ylabel="TFLOP/s", title=f"bf16 GEMM on an L40 ({PEAK_TFLOPS:.0f} TFLOP/s peak, {PEAK_GBPS:.0f} GB/s GDDR6)")
    ax.set_ylim(0.16, max(300.0, PEAK_TFLOPS * 1.65))
    ax.set_xlim(0.3, 1.3e4)

    yticks = [1, 5, 10, 25, 50, 100, 140]
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.yaxis.set_major_formatter(FixedFormatter([str(t) for t in yticks]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(True, which="major", alpha=0.32, lw=0.75)

    ax.axhline(PEAK_TFLOPS, color="black", lw=0.85, ls=":", alpha=0.55)
    ax.axvline(ridge, color="gray", lw=0.9, ls=":", alpha=0.7)
    r_ticks, r_labels = [PEAK_TFLOPS], [f"{PEAK_TFLOPS:.0f}"]
    if plateau is not None:
        ax.hlines(plateau, ridge, 1.3e4, colors="#444444", lw=1.25, ls="--", alpha=0.85, zorder=3)
        r_ticks.insert(0, plateau)
        r_labels.insert(0, f"~{plateau:.0f}")
        ax.text(2400, plateau * 0.72, f"Measured plateau:\n~{plateau:.0f} TFLOP/s",
                fontsize=8.3, color="#333333", ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.85))

    ax_r = ax.twinx()
    ax_r.set_yscale("log")
    ax_r.set_ylim(ax.get_ylim())
    ax_r.yaxis.set_major_locator(FixedLocator(r_ticks))
    ax_r.yaxis.set_major_formatter(FixedFormatter(r_labels))
    ax_r.yaxis.set_minor_locator(NullLocator())
    ax_r.tick_params(axis="y", labelsize=9, colors="#111111", length=5)
    for lbl in ax_r.get_yticklabels():
        lbl.set_fontweight("bold")

    ax.text(ridge * 1.35, PEAK_TFLOPS * 1.18, f"Peak compute: {PEAK_TFLOPS:.0f} TFLOP/s",
            fontsize=8.8, fontweight="bold", color="#111111")
    ax.annotate(f"Peak memory:\n{PEAK_GBPS:.0f} GB/s",
                xy=(6.5, roofline_tflops(6.5)), xytext=(2.8, 12.0),
                fontsize=8.4, fontweight="bold", color="#222222", ha="center",
                arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9, shrinkA=2, shrinkB=4))
    ax.text(ridge * 1.12, 0.24, f"ridge = {ridge:.0f} FLOPs/B", fontsize=8.0, color="#555555")
    ax.legend(fontsize=8, loc="upper left", framealpha=0.92)
    fig.tight_layout()
    save_plot(fig, "roofline.png")


if __name__ == "__main__":
    main()
