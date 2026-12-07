"""Public tests for Assignment 1. Run them with `make test`.

The hidden tests check the same properties with other shapes, seeds, and
configurations, so code that passes these honestly will pass those too.
"""
import copy
import csv
import statistics
from pathlib import Path

import pytest
import torch

import roofline as rf
from core import make_seqs, pack, prof, random_batch
from models.olmoe import OLMOE_1B_7B, TINY, build_model, load_model, save_hf
from models.olmoe.model import Block, causal_attention
from core.train import lm_loss, make_optimizer, phase_times, train_step

points = pytest.mark.points
gpu = pytest.mark.gpu
weights = pytest.mark.weights
ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------- helpers
def _gpu_ms(fn):
    """GPU time of fn(), measured directly with CUDA events."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)


def _busy_cycles(ms: float) -> int:
    """Argument that makes torch.cuda._sleep keep the GPU busy for about `ms` milliseconds."""
    n = 5_000_000
    _gpu_ms(lambda: torch.cuda._sleep(n))  # warm up
    return int(ms * n / _gpu_ms(lambda: torch.cuda._sleep(n)))


def _grads(model, batch):
    model.zero_grad()
    lm_loss(model(batch.tokens, batch.seqs), batch.targets).backward()
    return {n: p.grad.clone() for n, p in model.named_parameters()}


def _hf_logits(hf, batch):
    """HuggingFace's model, run on one sequence at a time. Returns [T, vocab]."""
    cu = batch.seqs.cu_seqlens.tolist()
    return torch.cat([hf(batch.tokens[a:b][None]).logits[0] for a, b in zip(cu, cu[1:])])


def _cpu_model(cfg=TINY, **kw):
    torch.manual_seed(0)
    return build_model(cfg, device="cpu", dtype=torch.float32, **kw)


# ------------------------------------------------- Setup (provided; 0 points)
def _tiny_hf(tmp_path):
    """A small random HuggingFace Olmoe, saved to tmp_path/hf."""
    transformers = pytest.importorskip("transformers")
    hf_cfg = transformers.OlmoeConfig(
        vocab_size=TINY.vocab_size, hidden_size=TINY.hidden_size,
        intermediate_size=TINY.intermediate_size, num_hidden_layers=TINY.n_layers,
        num_attention_heads=TINY.n_heads, num_key_value_heads=TINY.n_heads,
        num_experts=TINY.n_experts, num_experts_per_tok=TINY.top_k, tie_word_embeddings=False)
    torch.manual_seed(0)
    hf = transformers.OlmoeForCausalLM(hf_cfg).eval()
    hf.save_pretrained(tmp_path / "hf", safe_serialization=True)
    return hf


@points(0, "Setup")
@pytest.mark.parametrize("impl", ["grouped", "naive"])
def test_matches_huggingface_tiny(tmp_path, impl):
    hf = _tiny_hf(tmp_path)
    ours = load_model(tmp_path / "hf", device="cpu", dtype=torch.float32, moe_impl=impl).eval()
    batch = random_batch([16, 5, 9], TINY.vocab_size, device="cpu")
    with torch.no_grad():
        torch.testing.assert_close(ours(batch.tokens, batch.seqs), _hf_logits(hf, batch), atol=1e-4, rtol=1e-4)


@points(0, "Setup")
def test_moe_implementations_agree():
    a = _cpu_model()
    b = copy.deepcopy(a)
    for layer in b.layers:
        layer.moe.impl = "naive"
    batch = random_batch([32, 20], TINY.vocab_size, device="cpu")
    ga, gb = _grads(a, batch), _grads(b, batch)
    for name in ga:
        torch.testing.assert_close(ga[name], gb[name], atol=1e-6, rtol=1e-4, msg=name)


@points(0, "Setup")
def test_save_hf_roundtrip(tmp_path):
    transformers = pytest.importorskip("transformers")
    _tiny_hf(tmp_path)
    ours = load_model(tmp_path / "hf", device="cpu", dtype=torch.float32).eval()
    save_hf(ours, tmp_path / "out", src_dir=tmp_path / "hf")
    back = transformers.OlmoeForCausalLM.from_pretrained(tmp_path / "out").eval()
    batch = random_batch([16], TINY.vocab_size, device="cpu")
    with torch.no_grad():
        torch.testing.assert_close(ours(batch.tokens, batch.seqs), _hf_logits(back, batch), atol=1e-4, rtol=1e-4)


@points(0, "Setup")
@gpu
def test_varlen_attention_matches_reference():
    """FlashAttention over packed sequences of different lengths, against one sequence at a time."""
    seqs = make_seqs([7, 64, 1, 33])
    q, k, v = (torch.randn(105, 4, 32, device="cuda") for _ in range(3))
    fast = causal_attention(q.bfloat16(), k.bfloat16(), v.bfloat16(), seqs)
    slow = causal_attention(q, k, v, seqs)
    torch.testing.assert_close(fast.float(), slow, atol=3e-2, rtol=3e-2)


@points(0, "Setup")
@gpu
@weights
def test_checkpoint_matches_huggingface():
    """The first 4 layers of the real checkpoint, in fp32, against HuggingFace."""
    transformers = pytest.importorskip("transformers")
    from models.olmoe.load import default_weights_path
    batch = random_batch([64, 24], OLMOE_1B_7B.vocab_size)
    with torch.no_grad():
        ours = load_model(n_layers=4, dtype=torch.float32).eval()(batch.tokens, batch.seqs)
        hf = transformers.OlmoeForCausalLM.from_pretrained(
            default_weights_path(), num_hidden_layers=4, torch_dtype=torch.float32).cuda().eval()
        torch.testing.assert_close(ours, _hf_logits(hf, batch), atol=5e-3, rtol=5e-3)


@points(0, "Setup")
@gpu
@weights
def test_checkpoint_models_english():
    """The full model, in bf16, should find easy English text unsurprising."""
    from tokenizers import Tokenizer
    from models.olmoe.load import default_weights_path
    text = ("The capital of France is Paris. The capital of Germany is Berlin. "
            "The capital of Italy is Rome. The capital of Spain is Madrid. "
            "The capital of Japan is Tokyo. The capital of Egypt is Cairo.")
    tok = Tokenizer.from_file(str(default_weights_path() / "tokenizer.json"))
    batch = pack([torch.tensor(tok.encode(text).ids)])
    with torch.no_grad():
        loss = lm_loss(load_model().eval()(batch.tokens, batch.seqs), batch.targets).item()
    assert loss < 3.0, f"{loss:.2f} nats per token on easy English (random weights give about 10.8)"


# ----------------------------------------------------------- Exercise 2: cuda_time
@points(10, "Exercise 2")
@gpu
def test_cuda_time_measures_gpu_time():
    cycles, calls = _busy_cycles(20), []

    def fn():
        calls.append(1)
        torch.cuda._sleep(cycles)

    times = prof.cuda_time(fn, warmup=2, iters=5)
    assert len(calls) == 7, "fn must run exactly warmup + iters times"
    assert len(times) == 5, "return one time per timed call"
    for t in times:
        assert t == pytest.approx(20, rel=0.2), f"measured {t:.2f} ms for 20 ms of GPU work"


@points(5, "Exercise 2")
@gpu
def test_cuda_time_waits_for_the_gpu():
    cycles = _busy_cycles(50)
    torch.cuda.synchronize()
    prof.cuda_time(lambda: torch.cuda._sleep(cycles), warmup=0, iters=1)
    assert torch.cuda.current_stream().query(), "the GPU was still busy when cuda_time returned"


# -------------------------------------------------------- Exercise 3: GEMM roofline
@points(10, "Exercise 3")
def test_gemm_model():
    assert rf.gemm_flops(128, 256, 512) == 2 * 128 * 256 * 512
    assert rf.gemm_bytes(128, 256, 512) == 2 * (128 * 512 + 512 * 256 + 128 * 256)
    assert rf.gemm_bytes(8, 8, 8, itemsize=4) == 4 * 3 * 64
    assert rf.roofline_tflops(1.0, peak_tflops=100.0, peak_gbps=1000.0) == pytest.approx(1.0)
    assert rf.roofline_tflops(1e6, peak_tflops=100.0, peak_gbps=1000.0) == pytest.approx(100.0)
    ridge = rf.PEAK_TFLOPS * 1e3 / rf.PEAK_GBPS
    assert rf.roofline_tflops(ridge) == pytest.approx(rf.PEAK_TFLOPS)
    assert rf.roofline_tflops(ridge / 2) == pytest.approx(rf.PEAK_TFLOPS / 2)


# ---------------------------------------------------- Exercise 5: model accounting
@points(5, "Exercise 5")
def test_param_count():
    for cfg in [TINY, TINY.with_(n_layers=3, n_experts=4, top_k=1)]:
        model = _cpu_model(cfg, init=False)
        assert rf.param_count(cfg) == sum(p.numel() for p in model.parameters())
    assert rf.param_count(OLMOE_1B_7B) == 6_919_161_856


@points(5, "Exercise 5")
def test_flops_per_token():
    c = OLMOE_1B_7B
    active = 16 * (4 * 2048**2 + 64 * 2048 + 8 * 3 * 2048 * 1024) + 2048 * 50304
    assert rf.active_params(c) == active
    forward = 2 * active + 2 * 16 * 1024 * 2048
    assert rf.flops_per_token(c, 1024) == forward
    assert rf.flops_per_token(c, 1024, training=True) == 3 * forward
    assert rf.rows_per_expert(c, 4 * 1024) == pytest.approx(512.0)
    assert rf.rows_per_expert(TINY, 100) == pytest.approx(25.0)


@points(5, "Exercise 5")
def test_forward_floor():
    c = OLMOE_1B_7B
    compute, memory = rf.forward_floor_ms(c, tokens=512, seqlen=512)
    assert compute == pytest.approx(512 * rf.flops_per_token(c, 512) / (rf.PEAK_TFLOPS * 1e12) * 1e3)
    assert memory == pytest.approx(2 * (6_919_161_856 - 50304 * 2048) / (rf.PEAK_GBPS * 1e9) * 1e3)
    compute4, memory4 = rf.forward_floor_ms(c.with_(n_layers=4), tokens=8192, seqlen=2048)
    assert compute4 > memory4 > 0


# --------------------------------------------------- Exercise 6: NVTX annotations
@pytest.fixture
def nvtx_log(monkeypatch):
    log = []
    monkeypatch.setattr(prof, "_push", lambda name: log.append(name))
    monkeypatch.setattr(prof, "_pop", lambda: log.append(None))
    return log


def _check_nesting(log):
    depth = 0
    for name in log:
        depth += 1 if name is not None else -1
        assert depth >= 0, "a range was closed before it was opened"
    assert depth == 0, "some ranges were never closed"


@points(10, "Exercise 6")
def test_nvtx_annotations(nvtx_log):
    model = _cpu_model()
    batch = random_batch([8], TINY.vocab_size, device="cpu")
    model(batch.tokens, batch.seqs)
    names = [n for n in nvtx_log if n is not None]
    for want in [
        "embed",
        "layers.0", "layers.0.attn_norm", "layers.0.attn", "layers.0.moe_norm", "layers.0.moe",
        "layers.1", "layers.1.attn_norm", "layers.1.attn", "layers.1.moe_norm", "layers.1.moe",
        "norm", "lm_head",
    ]:
        assert names.count(want) == 1, f"expected exactly one NVTX range named {want!r}, got {names}"
    assert names.index("embed") < names.index("layers.0") < names.index("layers.0.attn") < names.index("router")
    assert names.index("layers.1.moe") < names.index("norm") < names.index("lm_head")
    _check_nesting(nvtx_log)


# -------------------------------------------------------- Exercise 8: phase_times
class _Busy(torch.autograd.Function):
    """Identity that keeps the GPU busy for `fwd` cycles going forward and `bwd` going backward."""

    @staticmethod
    def forward(ctx, x, fwd, bwd):
        ctx.bwd = bwd
        torch.cuda._sleep(fwd)
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        torch.cuda._sleep(ctx.bwd)
        return grad, None, None


class _SlowBlock(Block):
    def forward(self, x, seqs, rope, layer_idx: int = 0):
        return super().forward(_Busy.apply(x, self.fwd, self.bwd), seqs, rope, layer_idx=layer_idx)


@points(8, "Exercise 8")
@gpu
def test_phase_times_cover_the_step():
    cfg = OLMOE_1B_7B.with_(n_layers=2, vocab_size=8192)
    model = build_model(cfg)
    opt = make_optimizer(model)
    batch = random_batch([512] * 4, cfg.vocab_size)
    t = phase_times(model, opt, batch, warmup=2, iters=3)
    assert set(t) == {"forward", "backward", "optimizer"}
    assert all(v > 0 for v in t.values())
    step = statistics.median(_gpu_ms(lambda: train_step(model, opt, batch)) for _ in range(3))
    total = t["forward"] + t["backward"] + t["optimizer"]
    assert total == pytest.approx(step, rel=0.20), "forward + backward + optimizer should match train_step"


@points(12, "Exercise 8")
@gpu
def test_phase_times_separate_forward_backward_optimizer():
    """Add 25 ms to forward and 45 ms to backward via a slow block and check phase attribution."""
    base_model = build_model(TINY)
    base_opt = make_optimizer(base_model)
    batch = random_batch([64, 40], TINY.vocab_size)
    t_base = phase_times(base_model, base_opt, batch, warmup=1, iters=3)

    slow_model = build_model(TINY)
    slow = slow_model.layers[1]
    slow.__class__ = _SlowBlock
    slow.fwd, slow.bwd = _busy_cycles(25), _busy_cycles(45)
    slow_opt = make_optimizer(slow_model)
    t_slow = phase_times(slow_model, slow_opt, batch, warmup=1, iters=3)

    assert (t_slow["forward"] - t_base["forward"]) == pytest.approx(25, rel=0.25)
    assert (t_slow["backward"] - t_base["backward"]) == pytest.approx(45, rel=0.25)
    assert abs(t_slow["optimizer"] - t_base["optimizer"]) < 5.0


# ------------------------------------------------ Exercise 9: optimizer/state floor
@points(10, "Exercise 9")
def test_training_state_and_optimizer_floor():
    c = OLMOE_1B_7B.with_(n_layers=4)
    params = rf.param_count(c)
    assert rf.state_bytes(c) == 8 * params
    assert rf.state_bytes(c, itemsize=4) == 16 * params
    assert rf.optimizer_floor_ms(c) == pytest.approx(14 * params / (rf.PEAK_GBPS * 1e9) * 1e3)
    assert rf.optimizer_floor_ms(c, itemsize=4) == pytest.approx(2 * rf.optimizer_floor_ms(c))


# -------------------------------------------- Experiment checks (Exercises 4, 7, 10, 11)
RESULTS = ROOT / "results" / "a1"


def _rows(name):
    path = RESULTS / name
    assert path.exists(), f"results/a1/{name} is missing: run the experiment that writes it"
    with open(path) as f:
        return list(csv.DictReader(f))


def _ranges(name):
    return {row["range"]: row for row in _rows(f"{name}_ranges.csv")}


@points(5, "Exercise 4")
def test_results_roofline_and_regimes():
    gemm = _rows("gemm.csv")
    assert len({row["shape"] for row in gemm}) == 5 and len(gemm) == 80, "gemm.csv is incomplete"
    best = max(float(row["tflops"]) for row in gemm)
    assert 60 < best < 1.05 * rf.PEAK_TFLOPS, f"the fastest GEMM ran at {best:.0f} TFLOP/s"
    assert len(_rows("gemm_sustained.csv")) >= 5 and len(_rows("ops.csv")) >= 30
    regimes = {row["workload"].split(",")[0]: row for row in _rows("regimes.csv")}
    assert float(regimes["add two 1 GiB tensors"]["mem_util"]) > 60
    assert float(regimes["large GEMM"]["mem_util"]) < 50
    assert float(regimes["small GEMM"]["gpu_util"]) < 85
    assert (RESULTS / "roofline.png").exists() and (RESULTS / "ops.png").exists()


@points(5, "Exercise 7")
def test_results_forward_profiles():
    small, large, naive = _ranges("fwd_small"), _ranges("fwd_large"), _ranges("fwd_small_naive")
    for ranges in (small, large, naive):
        assert {"forward", "experts", "router", "layers.*.attn", "lm_head", "embed"} <= set(ranges)
        assert float(ranges["layers.*"]["instances_per_step"]) == 16, "profile all 16 layers"
    ms = lambda ranges: float(ranges["forward"]["gpu_ms_per_step"])
    ops = lambda ranges: float(ranges["forward"]["gpu_ops_per_step"])
    assert ms(large) > 3 * ms(small), "fwd_large should have 32 times the tokens of fwd_small"
    assert ms(naive) > 1.5 * ms(small) and ops(naive) > 2 * ops(small), "is fwd_small_naive really naive?"


@points(5, "Exercise 10")
def test_results_training_step():
    stages = {row["phase"]: float(row["gpu_ms"]) for row in _rows("stages.csv")}
    assert {"forward", "backward", "optimizer", "total"} <= set(stages)
    assert 1.2 < stages["backward"] / stages["forward"] < 3.5, "expected backward ~2x forward"
    assert stages["optimizer"] > 0

    train, naive = _ranges("train"), _ranges("train_naive")
    assert float(train["layers.*"]["instances_per_step"]) == 4, "use --layers 4"
    assert float(naive["step"]["gpu_ms_per_step"]) > 2 * float(train["step"]["gpu_ms_per_step"])
    assert float(train["(backward)"]["gpu_ms_per_step"]) > float(train["forward"]["gpu_ms_per_step"])
    assert (ROOT / "reports" / "a1" / "train.pickle").exists(), "reports/a1/train.pickle is missing"


@points(5, "Exercise 11")
def test_results_routing():
    rows = _rows("routing.csv")
    weights_seen = {row["weights"] for row in rows}
    assert weights_seen == {"pretrained", "random"}, "routing.csv should contain pretrained and random rows"
    pre = [float(r["max_over_mean"]) for r in rows if r["weights"] == "pretrained"]
    rnd = [float(r["max_over_mean"]) for r in rows if r["weights"] == "random"]
    assert len(pre) == 16 and len(rnd) == 16, "routing.py should cover all 16 layers"
    ep8 = [float(r["ep8_max_over_mean"]) for r in rows if r["weights"] == "pretrained"]
    assert statistics.mean(pre) > 1.5 and max(pre) > 2.0, f"unexpectedly flat pretrained routing: {pre}"
    assert statistics.mean(rnd) > 1.5 and len(ep8) == 16 and statistics.mean(ep8) > 1.1
    assert (RESULTS / "routing.png").exists(), "results/a1/routing.png is missing"
