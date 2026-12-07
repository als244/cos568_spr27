"""Analytical roofline and FLOP/memory bounds for OLMoE on one L40 (Exercises 3, 5, and 9).

Everything in this file is plain arithmetic: no GPU and no torch. Conventions:
  * one multiply-add is 2 FLOPs;
  * sizes are in bytes and times in milliseconds;
  * bandwidth is in GB/s (1e9 bytes/s) and compute in TFLOP/s (1e12 FLOP/s).
"""
from models.olmoe.config import OlmoeConfig

# NVIDIA L40 specifications
PEAK_TFLOPS = 181.05     # dense bf16 tensor-core peak at 2.49 GHz boost clock
PEAK_GBPS = 864.0        # GDDR6 memory bandwidth (48 GB)
MEMORY_GIB = 44.4        # device memory usable by PyTorch
L2_BYTES = 96 * 2**20    # L2 cache


# --------------------------------------------------------------- Exercise 3
def gemm_flops(m: int, n: int, k: int) -> int:
    """FLOPs of the matrix multiply C = torch.matmul(A, B), for A: [m, k] and B: [k, n]."""
    raise NotImplementedError("Exercise 3: gemm_flops")


def gemm_bytes(m: int, n: int, k: int, itemsize: int = 2) -> int:
    """Minimum memory traffic of that GEMM: read A and B once, write C once."""
    raise NotImplementedError("Exercise 3: gemm_bytes")


def roofline_tflops(intensity: float, peak_tflops: float = PEAK_TFLOPS,
                    peak_gbps: float = PEAK_GBPS) -> float:
    """Roofline ceiling: highest TFLOP/s a kernel with `intensity` FLOPs/byte can reach."""
    raise NotImplementedError("Exercise 3: roofline_tflops")


# --------------------------------------------------------------- Exercise 5
def param_count(cfg: OlmoeConfig) -> int:
    """Total parameters: embedding, norms, attention, routers, experts, lm_head."""
    raise NotImplementedError("Exercise 5: param_count")


def active_params(cfg: OlmoeConfig) -> int:
    """Weights multiplied by one token in a forward pass: attention projections,
    router, top_k experts, and lm_head. (Norms are not matmuls; embedding is a lookup.)"""
    raise NotImplementedError("Exercise 5: active_params")


def flops_per_token(cfg: OlmoeConfig, seqlen: int, training: bool = False) -> int:
    """Model FLOPs per token for sequences of `seqlen` tokens.
        forward  = 2 * active_params + 2 * n_layers * seqlen * hidden_size
        training = 3 * forward        (backward costs about twice forward)
    The second term is causal attention (4 * hidden_size FLOPs per pair, attending
    to seqlen / 2 positions on average).
    """
    raise NotImplementedError("Exercise 5: flops_per_token")


def rows_per_expert(cfg: OlmoeConfig, tokens: int) -> float:
    """Average rows per expert GEMM for `tokens` tokens under perfectly balanced routing."""
    raise NotImplementedError("Exercise 5: rows_per_expert")


def forward_floor_ms(cfg: OlmoeConfig, tokens: int, seqlen: int) -> tuple[float, float]:
    """Two lower bounds (compute_ms, memory_ms) on one forward pass over `tokens`
    tokens in sequences of length `seqlen`:
        compute_ms  forward FLOPs at PEAK_TFLOPS;
        memory_ms   reading every bf16 weight once at PEAK_GBPS, excluding the
                    embedding table (which is only indexed).
    """
    raise NotImplementedError("Exercise 5: forward_floor_ms")


def mfu(cfg: OlmoeConfig, seqlen: int, tokens_per_s: float, training: bool = True) -> float:
    """Model FLOPs utilization: fraction of peak compute spent on model arithmetic."""
    return flops_per_token(cfg, seqlen, training) * tokens_per_s / (PEAK_TFLOPS * 1e12)


# --------------------------------------------------------------- Exercise 9
def state_bytes(cfg: OlmoeConfig, itemsize: int = 2) -> int:
    """Total bytes of static training state: weight, gradient, and AdamW's two moments."""
    raise NotImplementedError("Exercise 9: state_bytes")


def optimizer_floor_ms(cfg: OlmoeConfig, itemsize: int = 2) -> float:
    """Lower bound (ms) on one AdamW step at PEAK_GBPS: reads weight, grad, m, v
    and writes weight, m, v (7 tensors per parameter)."""
    raise NotImplementedError("Exercise 9: optimizer_floor_ms")
