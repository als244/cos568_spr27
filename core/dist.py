"""Data Parallelism: Standard DDP (all_reduce) and ZeRO-1 (reduce_scatter + all_gather).

Assignment 2, Exercises 5 & 6:
  - Exercise 5 (`ddp_step`): Standard DDP — `all_reduce` summed gradients across
    replication groups, then every rank steps its replicated optimizer over all params.
    Communication volume = 2 * (W - 1) / W * Psi bytes; optimizer memory = 100% per GPU.
  - Exercise 6 (`Zero1Optimizer`): True ZeRO Stage-1 — partitions parameters into
    contiguous buckets padded to a multiple of W. Each step:
      1. `reduce_scatter_tensor` gradients -> each rank gets summed grads for its 1/W shard
         (volume = (W - 1) / W * Psi bytes);
      2. local fused AdamW step on ONLY the 1/W parameter shards (1/W optimizer state!);
      3. `all_gather_into_tensor` updated shards back to all ranks
         (volume = (W - 1) / W * Psi bytes).
    Total communication volume = 2 * (W - 1) / W * Psi bytes (identical to DDP!), while
    cutting optimizer state memory by Wx!

Supports pure DP (ep_size=1), pure EP (dp_size=1), and hybrid DP x EP:
  - Non-expert parameters are replicated across ALL ranks (world group).
  - Expert parameters (`.moe.w_`) are sharded across `ep_group` and replicated across `dp_group`.
"""
import math
import os
from typing import NamedTuple

import torch
import torch.distributed as dist

from .data import Batch, IGNORE_INDEX
from .prof import nvtx
from .train import compute_microbatch_loss


class ProcessMesh(NamedTuple):
    rank: int
    world_size: int
    local_rank: int
    dp_group: dist.ProcessGroup | None
    ep_group: dist.ProcessGroup | None
    dp_rank: int
    dp_size: int
    ep_rank: int
    ep_size: int


def init_distributed(ep_size: int = 1) -> ProcessMesh:
    """Initialize NCCL process group from torchrun env vars and build DP x EP sub-groups."""
    if not dist.is_initialized():
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        if world_size > 1:
            backend = "nccl" if torch.cuda.is_available() else "gloo"
            dist.init_process_group(backend=backend)
    else:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    assert world_size % ep_size == 0, f"world_size={world_size} must be divisible by ep_size={ep_size}"
    dp_size = world_size // ep_size
    dp_rank = rank // ep_size
    ep_rank = rank % ep_size

    if world_size == 1:
        return ProcessMesh(0, 1, local_rank, None, None, 0, 1, 0, 1)

    ep_group = None
    for d in range(dp_size):
        ranks = [d * ep_size + e for e in range(ep_size)]
        g = dist.new_group(ranks)
        if d == dp_rank:
            ep_group = g

    dp_group = None
    for e in range(ep_size):
        ranks = [d * ep_size + e for d in range(dp_size)]
        g = dist.new_group(ranks)
        if e == ep_rank:
            dp_group = g

    return ProcessMesh(rank, world_size, local_rank, dp_group, ep_group, dp_rank, dp_size, ep_rank, ep_size)


def is_expert_param(name: str) -> bool:
    """True for MoE expert weight tensors (sharded along dim 0 when ep_size > 1)."""
    return ".moe.w_" in name


def _run_fwd_bwd(model, micro_batches: list[Batch], chunked_head: bool) -> tuple[torch.Tensor, int]:
    """Compute global supervised token count and run forward + backward on local micro-batches."""
    dev = next(model.parameters()).device
    local_sup = sum(int((mb.targets != IGNORE_INDEX).sum().item()) for mb in micro_batches)
    sup_t = torch.tensor(local_sup, device=dev, dtype=torch.int64)
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(sup_t, op=dist.ReduceOp.SUM)
    total_sup = int(sup_t.item())

    local_loss = torch.zeros((), device=dev, dtype=torch.float32)
    if total_sup == 0:
        return local_loss, 0

    for mb in micro_batches:
        with nvtx("forward"):
            loss = compute_microbatch_loss(model, mb, n_tokens=total_sup, chunked_head=chunked_head)
        with nvtx("backward"):
            loss.backward()
        local_loss += loss.detach().float()

    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(local_loss, op=dist.ReduceOp.SUM)
    return local_loss, total_sup


# --------------------------------------------------------------- Exercise 5: Standard DDP
def ddp_step(model, opt, micro_batches: list[Batch], dp_group=None,
             ep_group=None, chunked_head: bool = True) -> tuple[float, int]:
    """Standard DDP step: forward/backward -> all_reduce gradients -> replicated optimizer step.

    1. Sum supervised tokens globally across all ranks and run forward + backward.
    2. All-reduce gradients:
       - Non-expert parameters across all ranks (world group);
       - Expert parameters across `dp_group` only (when ep_size > 1).
    3. Step the optimizer and clear gradients.

    Returns (global_mean_loss, global_supervised_tokens).
    """
    raise NotImplementedError("A2 Exercise 5: ddp_step")


# --------------------------------------------------------------- Exercise 6: ZeRO-1 (reduce_scatter + all_gather)
class _Zero1Bucket:
    """One contiguous shard bucket (~<=512 MiB) for reduce_scatter_tensor + all_gather_into_tensor."""

    def __init__(self, params: list[torch.nn.Parameter], group: dist.ProcessGroup | None, is_expert: bool):
        self.params = params
        self.group = group
        self.is_expert = is_expert
        self.world_size = dist.get_world_size(group) if dist.is_initialized() else 1
        self.rank = dist.get_rank(group) if dist.is_initialized() else 0
        self.dtype = params[0].dtype
        self.device = params[0].device

        self.offsets: list[tuple[int, int]] = []
        cursor = 0
        for p in params:
            n = p.numel()
            self.offsets.append((cursor, cursor + n))
            cursor += n
        self.total_numel = cursor
        self.shard_size = math.ceil(self.total_numel / self.world_size)
        self.padded_numel = self.shard_size * self.world_size

        # Pack params into one contiguous buffer and re-point p.data as views (zero extra param memory!)
        self.flat_param = torch.zeros(self.padded_numel, dtype=self.dtype, device=self.device)
        for p, (a, b) in zip(params, self.offsets):
            self.flat_param[a:b].copy_(p.data.view(-1))
            p.data = self.flat_param[a:b].view_as(p)

        # This rank's 1/W shard is a zero-copy view directly into flat_param
        lo = self.rank * self.shard_size
        self.shard_param = torch.nn.Parameter(self.flat_param[lo : lo + self.shard_size])


class Zero1Optimizer:
    """True ZeRO Stage-1 sharded AdamW using reduce_scatter_tensor + all_gather_into_tensor.

    Same math and same total communication volume as DDP (`2 * (W - 1) / W * Psi`),
    while reducing optimizer state memory (m, v) by Wx.
    """

    def __init__(self, named_params, dp_group=None, ep_group=None,
                 lr: float = 1e-5, betas=(0.9, 0.95), weight_decay: float = 0.0,
                 eps: float = 1e-8, bucket_bytes: int = 512 * 2**20):
        raise NotImplementedError("A2 Exercise 6: Zero1Optimizer.__init__")

    def zero_grad(self, set_to_none: bool = True):
        raise NotImplementedError("A2 Exercise 6: Zero1Optimizer.zero_grad")

    @torch.no_grad()
    def reduce_scatter_grads(self):
        """Pack each bucket's gradients, reduce-scatter into each rank's 1/W shard_param.grad,
        and immediately free full parameter gradients."""
        raise NotImplementedError("A2 Exercise 6: Zero1Optimizer.reduce_scatter_grads")

    @torch.no_grad()
    def step(self):
        """Step local fused AdamW on 1/W shards, then all_gather updated weights back to all ranks."""
        raise NotImplementedError("A2 Exercise 6: Zero1Optimizer.step")


def zero1_step(model, opt: Zero1Optimizer, micro_batches: list[Batch],
               chunked_head: bool = True) -> tuple[float, int]:
    """One ZeRO-1 distributed training step:
    forward/backward -> reduce_scatter_grads -> local AdamW + all_gather."""
    opt.zero_grad(set_to_none=True)
    global_loss, total_sup = _run_fwd_bwd(model, micro_batches, chunked_head=chunked_head)
    if total_sup == 0:
        return 0.0, 0
    opt.reduce_scatter_grads()
    opt.step()
    return float(global_loss.item()), total_sup
