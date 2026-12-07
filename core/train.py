"""One training step: forward, backward, optimizer."""
import torch
import torch.nn.functional as F

from .prof import median, nvtx


def lm_loss(logits, targets, n_tokens=None):
    """Language-model cross-entropy loss of one micro batch.

    logits: [T, vocab], targets: [T]. Adds per-token cross-entropies and
    divides by `n_tokens` (defaults to T, the mean over the micro batch).
    """
    n_tokens = targets.numel() if n_tokens is None else n_tokens
    return F.cross_entropy(logits.float(), targets, reduction="sum") / n_tokens


def make_optimizer(model, lr=1e-5):
    """AdamW over every parameter, with its state in the parameters' dtype.

    Assignment 1 keeps weights, gradients, and Adam moments in bf16:
    8 bytes per parameter in total.
    """
    fused = next(model.parameters()).is_cuda
    return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                             weight_decay=0.0, fused=fused)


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
    raise NotImplementedError("Exercise 8: training phase timing")
