"""CPU-offloaded AdamW optimizer (Assignment 2, Exercise 4).

Keeps model weights and gradients on GPU (4 B/param in bf16 -> 25.8 GiB for
16-layer OLMoE-1B-7B) while storing the optimizer shadow parameters and AdamW
moments in host RAM. Once per global step:
  1. Copy GPU gradients to CPU;
  2. Run AdamW step on CPU;
  3. Copy updated bf16 weights back to GPU.

This lets the full 16-layer model train on a single 44.4 GiB L40 GPU, with
PCIe and CPU optimizer cost amortized across all micro-batches in a global step.
"""
import torch

from .prof import nvtx


class CpuOffloadAdamW:
    """AdamW whose moments live in host RAM instead of GPU memory."""

    def __init__(self, params, lr: float = 1e-5, betas=(0.9, 0.95),
                 weight_decay: float = 0.0, eps: float = 1e-8):
        raise NotImplementedError("A2 Exercise 4: CpuOffloadAdamW.__init__")

    def zero_grad(self, set_to_none: bool = True):
        raise NotImplementedError("A2 Exercise 4: CpuOffloadAdamW.zero_grad")

    @torch.no_grad()
    def step(self):
        raise NotImplementedError("A2 Exercise 4: CpuOffloadAdamW.step")
