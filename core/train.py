"""Training step primitives: masked loss, phase timing, gradient accumulation, LR schedule."""
import math
import torch
import torch.nn.functional as F

from .data import Batch, IGNORE_INDEX
from .prof import median, nvtx


def lm_loss(logits, targets, n_tokens=None):
    """Language-model cross-entropy loss of one micro batch.

    logits: [T, vocab], targets: [T] (entries equal to IGNORE_INDEX=-100 are masked).
    Adds per-token cross-entropies over supervised tokens and divides by `n_tokens`
    (defaults to the number of supervised tokens in `targets`).
    """
    if n_tokens is None:
        n_tokens = int((targets != IGNORE_INDEX).sum().item())
    if n_tokens == 0:
        return logits.sum() * 0.0
    return F.cross_entropy(logits.float(), targets, ignore_index=IGNORE_INDEX, reduction="sum") / n_tokens


class _ChunkedCrossEntropy(torch.autograd.Function):
    """Chunked lm_head + FP32 cross-entropy with zero recomputation and O(chunk_size * vocab) memory.

    Processes `hidden: [T, D]` in chunks of `chunk_size` tokens. For each chunk, computes
    logits = h_c @ weight.T, exact FP32 log-softmax loss, and exact gradients (grad_h_c and
    accumulated grad_weight) in a single pass before freeing the chunk logits—avoiding both
    the [T, vocab] peak memory spike and recomputing lm_head during backward.
    """

    @staticmethod
    def forward(ctx, hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor,
                n_tokens: int, chunk_size: int):
        raise NotImplementedError("A2 Exercise 3: chunked_lm_loss")

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_h, grad_w = ctx.saved_tensors
        scale = grad_output.to(grad_h.dtype)
        return grad_h * scale, grad_w * scale, None, None, None


def chunked_lm_loss(hidden: torch.Tensor, lm_head, targets: torch.Tensor,
                    n_tokens: int | None = None, chunk_size: int = 2048) -> torch.Tensor:
    """Memory-bounded lm_head + cross-entropy without recomputation (Assignment 2, Exercise 3)."""
    if n_tokens is None:
        n_tokens = int((targets != IGNORE_INDEX).sum().item())
    if n_tokens == 0:
        return hidden.sum() * 0.0 + lm_head.weight.sum() * 0.0
    return _ChunkedCrossEntropy.apply(hidden, lm_head.weight, targets, n_tokens, chunk_size)


def make_optimizer(model, lr=1e-5, betas=(0.9, 0.95), weight_decay=0.0):
    """Fused AdamW over every parameter, with its state in the parameters' dtype.

    Keeps weights, gradients, and Adam moments in bf16: 8 bytes per parameter in total.
    """
    fused = next(model.parameters()).is_cuda
    return torch.optim.AdamW(model.parameters(), lr=lr, betas=betas,
                             weight_decay=weight_decay, fused=fused)


def cosine_lr(step: int, total_steps: int, max_lr: float,
              warmup_steps: int = 0, min_lr_ratio: float = 0.1) -> float:
    """Linear warmup followed by cosine decay to max_lr * min_lr_ratio."""
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return max_lr * (min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress)))


def set_lr(opt, lr: float):
    """Update learning rate on any PyTorch or custom optimizer with param_groups."""
    for group in opt.param_groups:
        group["lr"] = lr


def train_step(model, opt, micro_batch):
    """One optimizer step on a single micro batch (a Batch, see data.py).
    Returns the step's detached mean token loss."""
    with nvtx("forward"):
        loss = lm_loss(model(micro_batch.tokens, micro_batch.seqs), micro_batch.targets)
    with nvtx("backward"):
        loss.backward()
    with nvtx("optimizer"):
        opt.step()
        opt.zero_grad(set_to_none=True)
    return loss.detach()


def phase_times(model, opt, micro_batch, warmup: int = 2, iters: int = 5) -> dict[str, float]:
    """Median GPU time (ms) of forward, backward, and optimizer in train_step.

    Run `warmup` untimed steps first, then `iters` timed steps recording four
    CUDA events per step around forward, backward, and optimizer (do not call
    torch.cuda.synchronize() inside a step). Synchronize once after the loop
    and return {"forward": ms, "backward": ms, "optimizer": ms}.
    """
    for _ in range(warmup):
        train_step(model, opt, micro_batch)
    marks = []
    for _ in range(iters):
        e0, e1, e2, e3 = (torch.cuda.Event(enable_timing=True) for _ in range(4))
        e0.record()
        loss = lm_loss(model(micro_batch.tokens, micro_batch.seqs), micro_batch.targets)
        e1.record()
        loss.backward()
        e2.record()
        opt.step()
        opt.zero_grad(set_to_none=True)
        e3.record()
        marks.append((e0, e1, e2, e3))
    torch.cuda.synchronize()
    return {
        "forward": median([e0.elapsed_time(e1) for e0, e1, _, _ in marks]),
        "backward": median([e1.elapsed_time(e2) for _, e1, e2, _ in marks]),
        "optimizer": median([e2.elapsed_time(e3) for _, _, e2, e3 in marks]),
    }


def compute_microbatch_loss(model, mb: Batch, n_tokens: int, chunked_head: bool = True) -> torch.Tensor:
    """Compute cross-entropy loss for one micro-batch, using zero-recompute chunked_lm_loss by default."""
    if chunked_head:
        hidden = model(mb.tokens, mb.seqs, return_hidden=True)
        return chunked_lm_loss(hidden, model.lm_head, mb.targets, n_tokens=n_tokens)
    return lm_loss(model(mb.tokens, mb.seqs), mb.targets, n_tokens=n_tokens)


def accumulated_step(model, opt, micro_batches: list[Batch],
                     chunked_head: bool = True) -> tuple[float, int]:
    """Run one optimizer step over a list of packed micro-batches with exact gradient accumulation.

    Each micro-batch's summed cross-entropy loss is divided by the *global* number of
    supervised tokens (targets != IGNORE_INDEX) across all micro-batches, so gradients
    exactly match a single concatenated batch even when micro-batches have uneven
    supervised token counts.

    Returns (mean_loss, total_supervised_tokens).
    """
    raise NotImplementedError("A2 Exercise 2: accumulated_step")
