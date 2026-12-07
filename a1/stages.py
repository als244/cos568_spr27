"""Exercise 10: time the forward, backward, and optimizer phases of a training step.

    python a1/stages.py --layers 4 --micro-batch-size 4 --seqlen 2048   # results/a1/stages.csv
"""
import argparse
import time

from common import require_gpu, write_csv

import torch

from core import random_batch
from models.olmoe import OLMOE_1B_7B, build_model
from core.prof import GpuMonitor, warm_up
from core.train import make_optimizer, phase_times, train_step
from roofline import mfu, optimizer_floor_ms, state_bytes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--micro-batch-size", type=int, default=4, help="sequences per step")
    p.add_argument("--seqlen", type=int, default=2048)
    args = p.parse_args()
    require_gpu()

    cfg = OLMOE_1B_7B.with_(n_layers=args.layers)
    model = build_model(cfg)  # random weights: step time is within ~3% of pretrained
    opt = make_optimizer(model)
    batch = random_batch([args.seqlen] * args.micro_batch_size, cfg.vocab_size)
    warm_up(lambda: train_step(model, opt, batch))
    torch.cuda.reset_peak_memory_stats()
    phases = phase_times(model, opt, batch)
    peak = torch.cuda.max_memory_allocated()

    step_ms = phases["forward"] + phases["backward"] + phases["optimizer"]
    tokens_per_s = args.micro_batch_size * args.seqlen / step_ms * 1e3
    opt_floor = optimizer_floor_ms(cfg)
    state_gib = state_bytes(cfg) / 2**30
    peak_gib = peak / 2**30

    print(f"{'phase':12s} {'GPU ms':>10s} {'share':>8s}")
    rows = []
    for name in ("forward", "backward", "optimizer"):
        ms = phases[name]
        share = ms / step_ms
        rows.append(dict(phase=name, gpu_ms=round(ms, 3), share=round(share, 4)))
        print(f"{name:12s} {ms:10.2f} {share:8.1%}")
    rows.append(dict(phase="total", gpu_ms=round(step_ms, 3), share=1.0))
    print(f"{'total':12s} {step_ms:10.2f} {1.0:8.1%}")
    print(f"optimizer {phases['optimizer']:.2f} ms   (floor {opt_floor:.2f} ms)")
    print(f"step {step_ms:.1f} ms = {tokens_per_s:,.0f} tokens/s, MFU {mfu(cfg, args.seqlen, tokens_per_s):.1%}")
    print(f"peak memory {peak_gib:.2f} GiB   (weights + gradients + Adam: {state_gib:.2f} GiB)")
    write_csv("stages.csv", rows)

    # Sample NVML counters over a few seconds of steady training steps.
    start = time.time()
    with GpuMonitor() as mon:
        while time.time() - start < 4:
            train_step(model, opt, batch)
            torch.cuda.synchronize()
    print(f"counters: kernel running {mon.gpu_util:.0f}%, memory busy {mon.mem_util:.0f}%, "
          f"clock {mon.clock_mhz:.0f} MHz, {mon.power_w:.0f} W, {mon.temp_c:.0f} C")


if __name__ == "__main__":
    main()
