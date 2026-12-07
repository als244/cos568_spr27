"""Expert Parallelism (EP) dispatch and combine via all-to-all (Assignment 2, Exercise 7).

Each rank in `ep_group` owns `local_E = n_experts // ep_size` contiguous experts:
rank `r` owns global experts `[r * local_E, (r + 1) * local_E)`.

Forward pass:
  1. Sort local (token, slot) assignments by destination expert (and therefore by EP rank).
  2. Exchange per-rank token counts with `dist.all_to_all_single`.
  3. Dispatch token activations `x` (autograd-tracked via `_AllToAll`) and local expert IDs
     across `ep_group`.
  4. Sort received rows by local expert ID and run local grouped SwiGLU (`torch._grouped_mm`).
  5. Un-sort back to receive order and combine outputs back to originating ranks via `_AllToAll`.
  6. Multiply by routing weights and `index_add_` into `[T, D]`.

Because `_AllToAll.backward` runs the transpose `all_to_all_single` (swapping input and
output split sizes), gradients flow seamlessly back to both the originating tokens'
representations and the remote experts' weights.
"""
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .prof import nvtx


class _AllToAll(torch.autograd.Function):
    """Differentiable variable-size all_to_all_single over `group`."""

    @staticmethod
    def forward(ctx, group, send_buf: torch.Tensor, output_splits: list[int], input_splits: list[int]):
        raise NotImplementedError("A2 Exercise 7: _AllToAll.forward")

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        raise NotImplementedError("A2 Exercise 7: _AllToAll.backward")


def ep_experts(x: torch.Tensor, weights: torch.Tensor, experts: torch.Tensor,
               w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor,
               ep_group) -> torch.Tensor:
    """Expert-parallel SwiGLU MoE forward (matches single-GPU `_experts_grouped`).

    x: [T, D]; weights, experts: [T, k] (global expert IDs in 0..n_experts-1);
    w_gate, w_up: [local_E, I, D]; w_down: [local_E, D, I]; returns [T, D].
    """
    raise NotImplementedError("A2 Exercise 7: ep_experts")
