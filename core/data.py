"""Micro batches of token sequences, stored flat (no padding).

A micro batch is the set of sequences that goes through the model in one
pass. Nothing in this codebase has a [batch, seqlen] shape: a micro batch is
all of its sequences concatenated, so tokens are [T] and activations are
[T, D], where T is the total number of tokens and D the hidden size. A `Seqs`
says where each sequence starts and ends, so the sequences of one micro batch
may have different lengths and nothing is ever padded.
"""
from itertools import accumulate
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

IGNORE_INDEX = -100


class Seqs(NamedTuple):
    """Where each of the N sequences lives in a flat micro batch of T tokens."""
    cu_seqlens: torch.Tensor  # [N + 1] int32, cumulative lengths: sequence i is rows cu_seqlens[i]:cu_seqlens[i + 1]
    max_seqlen: int           # length of the longest sequence (a Python int, so nobody has to ask the GPU)


class Batch(NamedTuple):
    """One micro batch for training: T input tokens, the token that follows each, and where the sequences are."""
    tokens: torch.Tensor   # [T] int64: input tokens (tail zero-padded to microbatch_tokens in pack_sft)
    targets: torch.Tensor  # [T] int64: next-token targets (IGNORE_INDEX=-100 on masked & pad tokens)
    seqs: Seqs
    real_tokens: int = -1  # count of real (non-padded) input tokens; -1 means all tokens.numel() are real


def num_real_tokens(mb: Batch) -> int:
    """Number of real (non-padded) input tokens in `mb` (used for throughput, MFU, and token budgets)."""
    return mb.tokens.numel() if mb.real_tokens < 0 else mb.real_tokens


class SFTExample(NamedTuple):
    """One tokenized SFT conversation with a per-token supervision mask."""
    tokens: torch.Tensor   # [L] int64 token ids
    mask: torch.Tensor     # [L] bool/uint8: 1 on assistant tokens that contribute to loss, 0 on prompt/tool-output
    bucket: str = ""


def make_seqs(seqlens: list[int], device="cuda") -> Seqs:
    """The Seqs of a micro batch whose sequences have these lengths, in this order."""
    cu_seqlens = torch.tensor([0, *accumulate(seqlens)], dtype=torch.int32, device=device)
    return Seqs(cu_seqlens, max(seqlens))


def pack(sequences: list[torch.Tensor], device="cuda") -> Batch:
    """Build a micro batch from 1-D token sequences of any lengths.
    A sequence of L + 1 tokens gives L inputs (all but its last token) and L targets (all but its first)."""
    tokens = torch.cat([s[:-1] for s in sequences]).to(device)
    targets = torch.cat([s[1:] for s in sequences]).to(device)
    return Batch(tokens, targets, make_seqs([len(s) - 1 for s in sequences], device))


def random_batch(seqlens: list[int], vocab: int, device="cuda", seed: int = 0) -> Batch:
    """A micro batch of random tokens: one sequence per entry of `seqlens`, so T = sum(seqlens).
    Assignment 1 needs nothing more, because speed depends on shapes, not on the text."""
    g = torch.Generator().manual_seed(seed)
    return pack([torch.randint(0, vocab, (n + 1,), generator=g) for n in seqlens], device)


def default_dataset_dir() -> Path:
    """Locate the pre-tokenized coding_agent_v1 dataset directory."""
    candidates = [
        os.environ.get("COS568_DATA_DIR"),
        os.path.join(os.environ["COS568_ROOT"], "shared", "datasets", "coding_agent_v1")
        if os.environ.get("COS568_ROOT") else None,
        "/u/as1669/cos568_data/datasets/coding_agent_v1",
    ]
    for c in candidates:
        if c and Path(c).is_dir() and (Path(c) / "train.npz").exists():
            return Path(c)
    raise FileNotFoundError(
        "coding_agent_v1 dataset not found; set COS568_DATA_DIR or check $COS568_ROOT/shared/datasets/coding_agent_v1"
    )


class SFTDataset:
    """Fast zero-dependency loader for pre-tokenized SFT splits (train.npz / val.npz)."""

    def __init__(self, path: Path | str):
        data = np.load(path, allow_pickle=False)
        self.tokens = data["tokens"]                              # uint16 [total_tokens]
        self.mask = np.unpackbits(data["mask_bits"])[: len(self.tokens)]  # uint8 [total_tokens]
        self.offsets = data["offsets"]                            # int64 [N + 1]
        self.bucket_id = data["bucket_id"]                        # uint8 [N]
        self.curriculum_stage = data["curriculum_stage"]          # uint8 [N]
        self.buckets = [str(b) for b in data["buckets"]]

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, idx: int) -> SFTExample:
        a, b = int(self.offsets[idx]), int(self.offsets[idx + 1])
        tok = torch.from_numpy(self.tokens[a:b].astype(np.int64))
        msk = torch.from_numpy(self.mask[a:b].copy())
        return SFTExample(tok, msk, self.buckets[int(self.bucket_id[idx])])

    def take_tokens(self, max_tokens: int, offset: int = 0) -> list[SFTExample]:
        """Return contiguous examples starting at `offset` until cumulative tokens >= max_tokens."""
        out, total = [], 0
        for i in range(offset, len(self)):
            ex = self[i]
            out.append(ex)
            total += len(ex.tokens) - 1
            if total >= max_tokens:
                break
        return out

    def by_bucket(self, max_tokens_per_bucket: int | None = None) -> dict[str, list[SFTExample]]:
        """Group examples by bucket name, optionally capping tokens per bucket."""
        groups: dict[str, list[SFTExample]] = {b: [] for b in self.buckets}
        counts = {b: 0 for b in self.buckets}
        for i in range(len(self)):
            b = self.buckets[int(self.bucket_id[i])]
            if max_tokens_per_bucket is not None and counts[b] >= max_tokens_per_bucket:
                continue
            ex = self[i]
            groups[b].append(ex)
            counts[b] += len(ex.tokens) - 1
        return groups


def pack_sft(examples: list[SFTExample], microbatch_tokens: int, device="cuda") -> list[Batch]:
    """Pack variable-length SFT examples into fixed-size flat micro-batches of length `microbatch_tokens`.

    For each example with length L >= 2:
      - inputs  = ex.tokens[:-1]                                  (length L - 1)
      - targets = ex.tokens[1:] where ex.mask[1:] == 1 else -100  (length L - 1)
    Examples with L - 1 > microbatch_tokens are truncated to microbatch_tokens input tokens
    (i.e. keeping the first microbatch_tokens + 1 tokens of the example).

    Packs sequences into bins whose real input tokens <= microbatch_tokens (first-fit bin
    packing), then zero-pads any leftover tail slots (`pad = microbatch_tokens - real_tokens`)
    with token id 0, target IGNORE_INDEX (-100), and a separate trailing segment in `Seqs` so
    every returned `Batch` has exact fixed shape `[microbatch_tokens]` (avoiding torch.compile
    recompilations and allocator churn) while recording `real_tokens` for throughput metrics.
    """
    raise NotImplementedError("A2 Exercise 1: pack_sft")
