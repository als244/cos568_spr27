"""Load and save checkpoints in HuggingFace format.

save_hf() writes the same layout the official checkpoint uses, so a model
you fine-tune in Assignment 2 loads directly in vLLM and SGLang in Assignment 3.
"""
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .config import OlmoeConfig
from .model import Olmoe, build_model

_TOP = {
    "model.embed_tokens.weight": "embed.weight",
    "model.norm.weight": "norm.weight",
    "lm_head.weight": "lm_head.weight",
}
_LAYER = {
    "input_layernorm.weight": "attn_norm.weight",
    "self_attn.q_proj.weight": "attn.q_proj.weight",
    "self_attn.k_proj.weight": "attn.k_proj.weight",
    "self_attn.v_proj.weight": "attn.v_proj.weight",
    "self_attn.o_proj.weight": "attn.o_proj.weight",
    "self_attn.q_norm.weight": "attn.q_norm.weight",
    "self_attn.k_norm.weight": "attn.k_norm.weight",
    "post_attention_layernorm.weight": "moe_norm.weight",
    "mlp.gate.weight": "moe.router.weight",
}
_EXPERT = {"gate_proj": "w_gate", "up_proj": "w_up", "down_proj": "w_down"}
_EXTRA_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                "generation_config.json"]


def default_weights_path() -> Path:
    """The checkpoint directory that setup/env.sh points to ($OLMOE_WEIGHTS)."""
    p = os.environ.get("OLMOE_WEIGHTS")
    if not p:
        raise RuntimeError("OLMOE_WEIGHTS is not set; did you `source setup/env.sh`?")
    return Path(p)


def hf_to_ours(name: str, n_layers: int):
    """HF tensor name -> (our param name, expert index or None); None if layer is dropped."""
    if name in _TOP:
        return _TOP[name], None
    parts = name.split(".")  # model.layers.{i}.<rest>
    assert parts[:2] == ["model", "layers"], f"unexpected tensor {name}"
    i = int(parts[2])
    if i >= n_layers:
        return None
    rest = ".".join(parts[3:])
    if rest in _LAYER:
        return f"layers.{i}.{_LAYER[rest]}", None
    # model.layers.{i}.mlp.experts.{e}.{gate,up,down}_proj.weight
    assert parts[3:5] == ["mlp", "experts"], f"unexpected tensor {name}"
    return f"layers.{i}.moe.{_EXPERT[parts[6]]}", int(parts[5])


def load_model(path=None, n_layers=None, device="cuda", dtype=torch.bfloat16, **kw) -> Olmoe:
    """Load a HF-format OLMoE checkpoint, optionally keeping only the first n_layers.
    Extra keyword arguments (moe_impl, recompute, ep_group) go to Olmoe.
    When ep_group has ep_size > 1, each rank loads only its local expert shard."""
    path = Path(path) if path else default_weights_path()
    cfg = OlmoeConfig.from_hf(path)
    if n_layers is not None:
        cfg = cfg.with_(n_layers=n_layers)
    model = build_model(cfg, device, dtype, init=False, **kw)
    ep_size = model.layers[0].moe.ep_size if len(model.layers) else 1
    ep_rank = model.layers[0].moe.ep_rank if len(model.layers) else 0
    local_e = cfg.n_experts // ep_size
    e_start, e_end = ep_rank * local_e, (ep_rank + 1) * local_e

    params = dict(model.named_parameters())
    expected = {(n, e) for n, p in params.items()
                for e in (range(local_e) if ".moe.w_" in n else [None])}
    loaded = set()
    for f in sorted(path.glob("*.safetensors")):
        with safe_open(f, framework="pt") as st:
            for hf_name in st.keys():
                target = hf_to_ours(hf_name, cfg.n_layers)
                if target is None:
                    continue
                name, e = target
                if e is not None:
                    if not (e_start <= e < e_end):
                        continue
                    local_idx = e - e_start
                    p = params[name][local_idx]
                    key = (name, local_idx)
                else:
                    p = params[name]
                    key = (name, None)
                with torch.no_grad():
                    p.copy_(st.get_tensor(hf_name))
                loaded.add(key)
    missing = expected - loaded
    assert not missing, f"{len(missing)} tensors missing from checkpoint, e.g. {next(iter(missing))}"
    return model


def hf_state_items(model: Olmoe):
    """Yield (HF name, tensor) pairs for every weight in the model."""
    inv_top = {v: k for k, v in _TOP.items()}
    inv_layer = {v: k for k, v in _LAYER.items()}
    inv_expert = {v: k for k, v in _EXPERT.items()}
    for name, p in model.named_parameters():
        name = name.replace("._orig_mod.", ".")
        if name in inv_top:
            yield inv_top[name], p
            continue
        _, i, rest = name.split(".", 2)  # layers.{i}.<rest>
        if rest in inv_layer:
            yield f"model.layers.{i}.{inv_layer[rest]}", p
        else:  # moe.w_{gate,up,down}: one HF tensor per expert
            proj = inv_expert[rest.split(".")[1]]
            for e in range(p.shape[0]):
                yield f"model.layers.{i}.mlp.experts.{e}.{proj}.weight", p[e]


@torch.no_grad()
def save_hf(model: Olmoe, out_dir, src_dir=None, shard_bytes=5 * 2**30):
    """Save in HF format: sharded safetensors + index + config + tokenizer files.
    When expert parallelism (ep_size > 1) is active, gathers expert slices across
    ep_group onto rank 0 so all ranks must call save_hf() together."""
    import torch.distributed as dist

    ep_group = model.ep_group
    ep_size = model.layers[0].moe.ep_size if len(model.layers) else 1
    ep_rank = model.layers[0].moe.ep_rank if len(model.layers) else 0
    is_writer = (not dist.is_initialized()) or (dist.get_rank() == 0)

    inv_top = {v: k for k, v in _TOP.items()}
    inv_layer = {v: k for k, v in _LAYER.items()}
    inv_expert = {v: k for k, v in _EXPERT.items()}

    # Collect (hf_name, cpu_tensor) shard-by-shard so memory stays bounded.
    out_dir, src_dir = Path(out_dir), Path(src_dir) if src_dir else default_weights_path()
    if is_writer:
        out_dir.mkdir(parents=True, exist_ok=True)

    shard_dict, shard_size = {}, 0
    shard_idx = 0
    weight_map, total = {}, 0
    written_files = []

    def flush_shard():
        nonlocal shard_dict, shard_size, shard_idx
        if not shard_dict:
            return
        shard_idx += 1
        fname = f"model-shard-{shard_idx:05d}.safetensors"
        save_file(shard_dict, out_dir / fname, metadata={"format": "pt"})
        for k in shard_dict:
            weight_map[k] = fname
        written_files.append(fname)
        shard_dict, shard_size = {}, 0

    def emit(hf_name: str, cpu_t: torch.Tensor):
        nonlocal shard_size, total
        nbytes = cpu_t.numel() * cpu_t.element_size()
        if shard_dict and shard_size + nbytes > shard_bytes:
            flush_shard()
        shard_dict[hf_name] = cpu_t
        shard_size += nbytes
        total += nbytes

    for name, p in model.named_parameters():
        name = name.replace("._orig_mod.", ".")
        if name in inv_top:
            if is_writer:
                emit(inv_top[name], p.detach().to("cpu", copy=True))
            continue
        _, i, rest = name.split(".", 2)
        if rest in inv_layer:
            if is_writer:
                emit(f"model.layers.{i}.{inv_layer[rest]}", p.detach().to("cpu", copy=True))
        else:
            proj = inv_expert[rest.split(".")[1]]
            if ep_size > 1 and dist.is_initialized():
                gathered = [torch.empty_like(p) for _ in range(ep_size)] if ep_rank == 0 else None
                dist.gather(p.detach().contiguous(), gather_list=gathered,
                            dst=dist.get_process_group_ranks(ep_group)[0], group=ep_group)
                if is_writer:
                    full = torch.cat(gathered, dim=0).to("cpu", copy=True)
                    for e in range(full.shape[0]):
                        emit(f"model.layers.{i}.mlp.experts.{e}.{proj}.weight", full[e].clone())
            elif is_writer:
                cpu_p = p.detach().to("cpu", copy=True)
                for e in range(cpu_p.shape[0]):
                    emit(f"model.layers.{i}.mlp.experts.{e}.{proj}.weight", cpu_p[e].clone())

    if is_writer:
        flush_shard()
        # Rename shards to standard HF model-00001-of-0000N.safetensors format
        n_shards = len(written_files)
        rename_map = {}
        for idx, old_fname in enumerate(written_files, 1):
            new_fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            (out_dir / old_fname).rename(out_dir / new_fname)
            rename_map[old_fname] = new_fname
        weight_map = {k: rename_map[v] for k, v in weight_map.items()}
        index = {"metadata": {"total_size": total}, "weight_map": weight_map}
        (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
        hf_cfg = json.loads((src_dir / "config.json").read_text())
        hf_cfg["num_hidden_layers"] = model.cfg.n_layers
        hf_cfg["torch_dtype"] = str(next(model.parameters()).dtype).removeprefix("torch.")
        (out_dir / "config.json").write_text(json.dumps(hf_cfg, indent=2))
        for f in _EXTRA_FILES:
            if (src_dir / f).exists():
                shutil.copy(src_dir / f, out_dir / f)
    if dist.is_initialized():
        dist.barrier()
