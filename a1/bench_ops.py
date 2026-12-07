"""Experiment 2: memory-bound operations. Achieved bandwidth against tensor size.

    python a1/bench_ops.py         # writes results/a1/ops.csv and ops.png

"Bytes" is the least traffic each operation needs: every input read once and
the output written once. Bandwidth = bytes / time.
"""
from common import require_gpu, save_plot, steady_ms, write_csv

import torch
import torch.nn.functional as F
from roofline import L2_BYTES, PEAK_GBPS

H = 2048
OPS = {  # name: (function of two [rows, H] bf16 tensors, tensors read + tensors written)
    "copy": (lambda x, y: x.clone(), 2),
    "add": (lambda x, y: x + y, 3),
    "silu(x) * y": (lambda x, y: F.silu(x) * y, 3),
    "rms_norm": (lambda x, y: F.rms_norm(x, (H,)), 2),
}


def main():
    require_gpu()
    rows = []
    for name, (fn, tensors) in OPS.items():
        for n in [2**i for i in range(4, 19)]:
            x = torch.randn(n, H, device="cuda", dtype=torch.bfloat16)
            y = torch.randn_like(x)
            ms = steady_ms(lambda: fn(x, y))
            nbytes = tensors * n * H * 2
            rows.append(dict(op=name, rows=n, mib=nbytes / 2**20, ms=ms, gbps=nbytes / ms / 1e6))
            print(f"{name:12s} {nbytes / 2**20:9.2f} MiB  {ms:8.4f} ms  {rows[-1]['gbps']:7.1f} GB/s")
    write_csv("ops.csv", rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

    l2_mib = L2_BYTES / 2**20
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for name in OPS:
        pts = [r for r in rows if r["op"] == name]
        ax.plot([r["mib"] for r in pts], [r["gbps"] for r in pts], "o-", ms=3.2, lw=1.4, label=name)
    ax.axhline(PEAK_GBPS, color="k", lw=1.3, ls="--", label=f"GDDR6 peak ({PEAK_GBPS:.0f} GB/s)")
    ax.axvline(l2_mib, color="gray", lw=1.2, ls=":", label=f"L2 cache ({l2_mib:.0f} MiB)")
    ax.set(xscale="log", xlabel="bytes moved (MiB)", ylabel="achieved GB/s",
           title=f"Elementwise Bandwidth on an L40 ({PEAK_GBPS:.0f} GB/s GDDR6, {l2_mib:.0f} MiB L2)")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(True, which="major", alpha=0.32, lw=0.75)

    ax_r = ax.twinx()
    ax_r.set_ylim(ax.get_ylim())
    ax_r.yaxis.set_major_locator(FixedLocator([PEAK_GBPS]))
    ax_r.yaxis.set_major_formatter(FixedFormatter([f"{PEAK_GBPS:.0f}"]))
    ax_r.tick_params(axis="y", labelsize=9, colors="#111111", length=5)
    for lbl in ax_r.get_yticklabels():
        lbl.set_fontweight("bold")

    ax.text(0.15, PEAK_GBPS + 110, f"GDDR6 peak: {PEAK_GBPS:.0f} GB/s",
            fontsize=8.6, fontweight="bold", color="#111111")
    ax.text(l2_mib * 1.15, ax.get_ylim()[1] * 0.87, f"{l2_mib:.0f} MiB L2",
            fontsize=8.4, fontweight="bold", color="#555555")
    ax.legend(fontsize=8, loc="upper left", framealpha=0.92)
    fig.tight_layout()
    save_plot(fig, "ops.png")


if __name__ == "__main__":
    main()
