"""Public autograder tests for Assignment 2.

    pytest grade/test_a2.py               # full suite (runs single-GPU + 2-GPU subprocess tests)
    make test A=2 E=6                     # one exercise
"""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest
import torch

from core.data import IGNORE_INDEX, SFTDataset, SFTExample, default_dataset_dir, pack_sft, random_batch
from core.offload import CpuOffloadAdamW
from core.train import accumulated_step, chunked_lm_loss, lm_loss, make_optimizer
from models.olmoe import OLMOE_1B_7B, TINY, build_model

points = pytest.mark.points
gpu = pytest.mark.gpu
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "a2"

two_gpus = pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="requires >= 2 CUDA GPUs",
)


def _run_torchrun(nproc: int, script_code: str):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script_code)
        tpath = tf.name
    try:
        env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="2")
        res = subprocess.run(
            [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}", tpath],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=180,
        )
        assert res.returncode == 0, f"torchrun failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    finally:
        Path(tpath).unlink(missing_ok=True)


# --------------------------------------------------------------- Setup (0 pts)
@points(0, "Setup")
def test_a2_dataset_loads():
    ds = SFTDataset(default_dataset_dir() / "val.npz")
    assert len(ds) >= 100
    ex = ds[0]
    assert ex.tokens.ndim == 1 and ex.mask.shape == ex.tokens.shape
    assert ex.bucket in ("general_instruct", "python_coding", "tool_calling", "coding_agent")


# --------------------------------------------------------------- Exercise 1: pack_sft (10 pts)
@points(10, "Exercise 1")
def test_pack_sft_masking_and_efficiency():
    g = torch.Generator().manual_seed(42)
    exs = []
    for L in (40, 110, 65, 95, 30, 80, 55, 70, 120, 45):
        toks = torch.randint(0, 1000, (L,), generator=g)
        msk = torch.zeros(L, dtype=torch.uint8)
        msk[L // 2 :] = 1
        exs.append(SFTExample(toks, msk, "test"))

    mb_tok = 200
    batches = pack_sft(exs, microbatch_tokens=mb_tok, device="cpu")
    assert len(batches) >= 1
    expected_toks = sum(len(ex.tokens) - 1 for ex in exs)
    expected_sup = sum(int(ex.mask[1:].sum().item()) for ex in exs)

    got_toks = sum(b.real_tokens for b in batches)
    got_sup = sum(int((b.targets != IGNORE_INDEX).sum().item()) for b in batches)
    assert got_toks == expected_toks, f"real_tokens mismatch: {got_toks} != {expected_toks}"
    assert got_sup == expected_sup, f"supervised token mismatch: {got_sup} != {expected_sup}"

    for b in batches:
        assert b.tokens.numel() == mb_tok, f"packed batch must be zero-padded to exact microbatch_tokens={mb_tok}, got {b.tokens.numel()}"
        assert b.targets.numel() == mb_tok
        assert 0 < b.real_tokens <= mb_tok
        if b.real_tokens < mb_tok:
            assert (b.tokens[b.real_tokens :] == 0).all(), "tail pad tokens must be 0"
            assert (b.targets[b.real_tokens :] == IGNORE_INDEX).all(), "tail pad targets must be IGNORE_INDEX"
        assert int(b.seqs.cu_seqlens[-1].item()) == mb_tok
        assert b.seqs.max_seqlen == int(b.seqs.cu_seqlens.diff().max().item())

    eff = got_toks / (len(batches) * mb_tok)
    assert eff >= 0.80, f"packing efficiency too low: {eff:.2f}"


# --------------------------------------------------------------- Exercise 2: accumulated_step (10 pts)
@points(10, "Exercise 2")
@gpu
def test_accumulated_step_exact_equivalence():
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(7)
    exs = []
    for L, sup_k in ((16, 2), (24, 18), (14, 1), (22, 15), (18, 10)):
        toks = torch.randint(0, TINY.vocab_size, (L,), generator=g)
        msk = torch.zeros(L, dtype=torch.uint8)
        msk[-sup_k:] = 1
        exs.append(SFTExample(toks, msk, "test"))

    mb_big = pack_sft(exs, microbatch_tokens=512, device=dev)
    assert len(mb_big) == 1
    mbs_small = pack_sft(exs, microbatch_tokens=40, device=dev)
    assert len(mbs_small) >= 3

    m1 = build_model(TINY, device=dev, dtype=torch.float32)
    m2 = build_model(TINY, device=dev, dtype=torch.float32)
    o1 = make_optimizer(m1, lr=1e-3)
    o2 = make_optimizer(m2, lr=1e-3)

    l1, s1 = accumulated_step(m1, o1, mb_big, chunked_head=False)
    l2, s2 = accumulated_step(m2, o2, mbs_small, chunked_head=False)
    assert s1 == s2 == (2 + 18 + 1 + 15 + 10)
    assert abs(l1 - l2) < 1e-4, f"loss mismatch {l1} vs {l2}"
    max_diff = max((p1 - p2).abs().max().item() for p1, p2 in zip(m1.parameters(), m2.parameters()))
    assert max_diff < 1e-4, f"weight diff {max_diff} (check global supervised token normalization!)"


# --------------------------------------------------------------- Exercise 3: recompute + chunked_lm_loss (10 pts)
@points(10, "Exercise 3")
@gpu
def test_recompute_and_chunked_loss_parity_and_memory():
    dev = torch.device("cuda")
    mb = random_batch([64, 96], TINY.vocab_size, device=dev, seed=3)
    m_ref = build_model(TINY, device=dev, dtype=torch.bfloat16, recompute=False)
    m_rec = build_model(TINY, device=dev, dtype=torch.bfloat16, recompute=True)

    l_ref = lm_loss(m_ref(mb.tokens, mb.seqs), mb.targets)
    l_ref.backward()
    h_rec = m_rec(mb.tokens, mb.seqs, return_hidden=True)
    l_rec = chunked_lm_loss(h_rec, m_rec.lm_head, mb.targets, chunk_size=32)
    l_rec.backward()

    assert abs(l_ref.item() - l_rec.item()) < 1e-3, f"loss mismatch {l_ref.item()} vs {l_rec.item()}"
    gdiff = max((p1.grad - p2.grad).abs().max().item() for p1, p2 in zip(m_ref.parameters(), m_rec.parameters()))
    assert gdiff < 2e-3, f"recompute + chunked_lm_loss gradient mismatch: {gdiff}"

    # Verify memory savings on a 4-layer model at 8,192 tokens
    cfg = OLMOE_1B_7B.with_(n_layers=4)
    model = build_model(cfg, device=dev, dtype=torch.bfloat16, recompute=False)
    big_mb = random_batch([4096, 4096], cfg.vocab_size, device=dev, seed=4)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    lm_loss(model(big_mb.tokens, big_mb.seqs), big_mb.targets).backward()
    peak_no = torch.cuda.max_memory_allocated()
    model.zero_grad(set_to_none=True)

    model.recompute = True
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    h = model(big_mb.tokens, big_mb.seqs, return_hidden=True)
    chunked_lm_loss(h, model.lm_head, big_mb.targets, chunk_size=2048).backward()
    peak_yes = torch.cuda.max_memory_allocated()
    assert peak_yes < peak_no - 2.0 * 2**30, (
        f"recompute + chunked_lm_loss did not save >=2.0 GiB on 4-layer 8192-tok batch: "
        f"{peak_yes/2**30:.2f} vs {peak_no/2**30:.2f} GiB"
    )


# --------------------------------------------------------------- Exercise 4: CpuOffloadAdamW (15 pts)
@points(15, "Exercise 4")
@gpu
def test_cpu_offload_adamw_parity_and_vram():
    dev = torch.device("cuda")
    mbs = [random_batch([32, 32], TINY.vocab_size, device=dev, seed=s) for s in (1, 2)]
    m_gpu = build_model(TINY, device=dev, dtype=torch.bfloat16)
    m_cpu = build_model(TINY, device=dev, dtype=torch.bfloat16)
    o_gpu = make_optimizer(m_gpu, lr=1e-3)
    o_cpu = CpuOffloadAdamW(m_cpu.parameters(), lr=1e-3)

    for _ in range(3):
        accumulated_step(m_gpu, o_gpu, mbs)
        accumulated_step(m_cpu, o_cpu, mbs)

    max_diff = max((p1 - p2).abs().max().item() for p1, p2 in zip(m_gpu.parameters(), m_cpu.parameters()))
    assert max_diff < 1e-2, f"CpuOffloadAdamW diverged from GPU AdamW: max_diff={max_diff}"

    for st in o_cpu.cpu_opt.state.values():
        for v in st.values():
            if isinstance(v, torch.Tensor):
                assert v.device.type == "cpu", "optimizer state tensor must live on CPU"


# --------------------------------------------------------------- Exercise 5: Standard DDP (15 pts)
@points(15, "Exercise 5")
@two_gpus
def test_ddp_step_two_gpus():
    code = """
import torch, torch.distributed as dist
from core.data import SFTExample, pack_sft
from core.dist import ddp_step, init_distributed
from core.train import accumulated_step, make_optimizer
from models.olmoe import TINY, build_model

mesh = init_distributed(ep_size=1)
dev = torch.device(f"cuda:{mesh.local_rank}")
g = torch.Generator().manual_seed(99)
exs = []
for L, sup_k in ((20, 3), (28, 22), (16, 4), (30, 20)):
    toks = torch.randint(0, TINY.vocab_size, (L,), generator=g)
    msk = torch.zeros(L, dtype=torch.uint8)
    msk[-sup_k:] = 1
    exs.append(SFTExample(toks, msk, "t"))
mbs = pack_sft(exs, microbatch_tokens=35, device=dev)
assert len(mbs) >= 2

m_ref = build_model(TINY, device=dev, dtype=torch.bfloat16)
o_ref = make_optimizer(m_ref, lr=1e-3)
l_ref, s_ref = accumulated_step(m_ref, o_ref, mbs)

m_dp = build_model(TINY, device=dev, dtype=torch.bfloat16)
o_dp = make_optimizer(m_dp, lr=1e-3)
l_dp, s_dp = ddp_step(m_dp, o_dp, mbs[mesh.rank::mesh.world_size], dp_group=mesh.dp_group)

assert s_dp == s_ref, f"sup mismatch {s_dp} vs {s_ref}"
assert abs(l_dp - l_ref) < 2e-3, f"loss mismatch {l_dp} vs {l_ref}"
diff = max((a - b).abs().max().item() for a, b in zip(m_ref.parameters(), m_dp.parameters()))
assert diff < 5e-3, f"DDP weight diff {diff}"
dist.destroy_process_group()
"""
    _run_torchrun(2, code)


# --------------------------------------------------------------- Exercise 6: ZeRO-1 RS+AG (15 pts)
@points(15, "Exercise 6")
@two_gpus
def test_zero1_reduce_scatter_all_gather_parity():
    code = """
import torch, torch.distributed as dist
from core.data import random_batch
from core.dist import Zero1Optimizer, ddp_step, init_distributed, zero1_step
from core.train import make_optimizer
from models.olmoe import TINY, build_model

mesh = init_distributed(ep_size=1)
dev = torch.device(f"cuda:{mesh.local_rank}")
mbs = [random_batch([32, 32], TINY.vocab_size, device=dev, seed=s) for s in (10, 11)]

# Compare ZeRO-1 (reduce_scatter + all_gather) directly against Standard DDP (all_reduce)!
m_ddp = build_model(TINY, device=dev, dtype=torch.bfloat16)
o_ddp = make_optimizer(m_ddp, lr=1e-3)
m_z1 = build_model(TINY, device=dev, dtype=torch.bfloat16)
o_z1 = Zero1Optimizer(m_z1.named_parameters(), dp_group=mesh.dp_group, lr=1e-3)

total_numel = sum(p.numel() for p in m_z1.parameters())
owned_numel = sum(p.numel() for p in o_z1.owned_params)
assert 0.45 * total_numel <= owned_numel <= 0.55 * total_numel, f"ZeRO-1 shard not ~1/W: {owned_numel}/{total_numel}"

for _ in range(2):
    ddp_step(m_ddp, o_ddp, [mbs[mesh.rank]], dp_group=mesh.dp_group)
    zero1_step(m_z1, o_z1, [mbs[mesh.rank]])

diff = max((a - b).abs().max().item() for a, b in zip(m_ddp.parameters(), m_z1.parameters()))
assert diff < 5e-3, f"ZeRO-1 diverged from DDP: diff={diff}"
dist.destroy_process_group()
"""
    _run_torchrun(2, code)


# --------------------------------------------------------------- Exercise 7: EP (15 pts)
@points(15, "Exercise 7")
@two_gpus
def test_ep_forward_backward_parity():
    code = """
import torch, torch.distributed as dist
from core.data import random_batch
from core.dist import Zero1Optimizer, init_distributed, is_expert_param, zero1_step
from core.train import accumulated_step, make_optimizer
from models.olmoe import TINY, build_model

mesh = init_distributed(ep_size=2)
dev = torch.device(f"cuda:{mesh.local_rank}")
mbs = [random_batch([36, 28], TINY.vocab_size, device=dev, seed=s) for s in (20, 21)]

m_ref = build_model(TINY, device=dev, dtype=torch.bfloat16)
o_ref = make_optimizer(m_ref, lr=1e-3)
l_ref, s_ref = accumulated_step(m_ref, o_ref, mbs)

m_ep = build_model(TINY, device=dev, dtype=torch.bfloat16, ep_group=mesh.ep_group)
assert m_ep.layers[0].moe.w_gate.shape[0] == TINY.n_experts // 2
o_ep = Zero1Optimizer(m_ep.named_parameters(), dp_group=mesh.dp_group, ep_group=mesh.ep_group, lr=1e-3)
l_ep, s_ep = zero1_step(m_ep, o_ep, [mbs[mesh.rank]])

assert s_ep == s_ref
assert abs(l_ep - l_ref) < 3e-3, f"EP loss mismatch {l_ep} vs {l_ref}"
ref_map = dict(m_ref.named_parameters())
max_diff = 0.0
for name, p in m_ep.named_parameters():
    rp = ref_map[name]
    if is_expert_param(name):
        le = p.shape[0]
        rp = rp[mesh.ep_rank * le : (mesh.ep_rank + 1) * le]
    max_diff = max(max_diff, (p - rp).abs().max().item())
assert max_diff < 5e-3, f"EP weight diff {max_diff}"
dist.destroy_process_group()
"""
    _run_torchrun(2, code)


# --------------------------------------------------------------- Exercise 8: Scaling results (5 pts)
@points(5, "Exercise 8")
def test_results_memory_and_scaling():
    for fname in ("packing.csv", "recompute.csv", "offload.csv", "ddp_vs_zero1.csv", "moe_dp_vs_ep.csv", "scaling.csv", "ep_imbalance.csv"):
        p = RESULTS / fname
        assert p.exists(), f"results/a2/{fname} missing"
        rows = list(csv.DictReader(p.open()))
        assert len(rows) >= 2, f"results/a2/{fname} has too few rows"
    assert (RESULTS / "scaling.png").exists(), "results/a2/scaling.png missing"
    assert (RESULTS / "moe_dp_vs_ep.png").exists(), "results/a2/moe_dp_vs_ep.png missing"
    sc = list(csv.DictReader((RESULTS / "scaling.csv").open()))
    modes = {r["mode"] for r in sc}
    assert {"offload", "ddp_offload", "dp_zero1", "ep"} <= modes, f"scaling.csv missing modes: {modes}"
    gpus_seen = {int(r["gpus"]) for r in sc}
    assert {1, 2, 4} <= gpus_seen, f"scaling.csv must cover 1, 2, and 4 GPUs; got {gpus_seen}"


# --------------------------------------------------------------- Exercise 9: Fine-tuning & eval (5 pts)
@points(5, "Exercise 9")
def test_results_finetune_and_eval():
    sum_p = RESULTS / "finetune_summary.json"
    eval_p = RESULTS / "eval_sft.json"
    assert sum_p.exists(), "results/a2/finetune_summary.json missing"
    assert eval_p.exists(), "results/a2/eval_sft.json missing"
    s = json.loads(sum_p.read_text())
    assert s["tokens_seen"] >= 9_000_000, f"expected >=10M tokens, got {s['tokens_seen']}"
    assert s["val_final"]["mean"] < s["val_step0"]["mean"] - 0.15, "validation loss did not improve enough"
    ev = json.loads(eval_p.read_text())
    t1 = ev.get("tier1_tool_calling", {})
    assert t1.get("n", 0) >= 50, f"Tool Calling sanity eval needs n >= 50, got {t1.get('n', 0)}"
    assert t1.get("valid_json_rate", 0) >= 0.85, f"Tool Calling valid JSON too low: {t1}"
    assert t1.get("exact_match_acc", 0) >= 0.35, f"Tool Calling exact match too low: {t1}"
