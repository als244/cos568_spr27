"""Exercise 11: measure expert routing balance on ~33K real tokens from coding_agent_v1.

    python a1/routing.py           # writes results/a1/routing.csv and routing.png

Runs pretrained OLMoE-1B-7B (Base) and random weights over 36 real conversations
(~33K tokens balanced across general instruction, Python coding, tool calling,
and multi-turn coding-agent traces from the Assignment 2 corpus). Plots:
  * Top row:    16-layer x 64-expert normalized token load (pretrained vs random)
  * Bottom row: per-expert load distributions for layers 0, 7, and 15 (pretrained),
                colored by 8-GPU Expert Parallelism rank (8 experts per GPU)
"""
import json
from pathlib import Path

from common import require_gpu, save_plot, write_csv

import torch
from tokenizers import Tokenizer

from core import pack
from models.olmoe import OLMOE_1B_7B, build_model, load_model
from models.olmoe.load import default_weights_path

SAMPLE_PATH = Path(__file__).with_name("routing_sample.jsonl")
MAX_CHUNK_TOKENS = 4096
HIST_LAYERS = (0, 7, 15)


def load_sample_batches(tok: Tokenizer, max_chunk_tokens: int = MAX_CHUNK_TOKENS):
    """Tokenize routing_sample.jsonl and pack sequences into <= max_chunk_tokens chunks."""
    seqs = []
    total_tokens = 0
    with open(SAMPLE_PATH, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            ids = tok.encode(row["text"]).ids[:max_chunk_tokens]
            if len(ids) >= 2:
                seqs.append(torch.tensor(ids, dtype=torch.long))
                total_tokens += len(ids) - 1
    batches, cur, cur_tok = [], [], 0
    for s in seqs:
        n = len(s) - 1
        if cur and cur_tok + n > max_chunk_tokens:
            batches.append(pack(cur, device="cuda"))
            cur, cur_tok = [], 0
        cur.append(s)
        cur_tok += n
    if cur:
        batches.append(pack(cur, device="cuda"))
    return batches, len(seqs), total_tokens


@torch.no_grad()
def expert_counts(model, batches):
    """Count tokens routed to each expert in each layer across `batches`: [n_layers, n_experts]."""
    n_layers, E, k = len(model.layers), model.cfg.n_experts, model.cfg.top_k
    totals = torch.zeros(n_layers, E, dtype=torch.float64)

    def make_hook(layer_idx):
        def hook(router, args, logits):  # logits: [T, n_experts]
            chosen = logits.topk(k, dim=-1).indices
            totals[layer_idx] += torch.bincount(chosen.flatten(), minlength=E).cpu()
        return hook

    handles = [layer.moe.router.register_forward_hook(make_hook(i)) for i, layer in enumerate(model.layers)]
    try:
        for batch in batches:
            model(batch.tokens, batch.seqs)
    finally:
        for h in handles:
            h.remove()
    return totals.float()


def main():
    require_gpu()
    tok = Tokenizer.from_file(str(default_weights_path() / "tokenizer.json"))
    batches, n_seqs, total_tokens = load_sample_batches(tok)
    print(f"{total_tokens:,} tokens across {n_seqs} coding_agent_v1 conversations ({len(batches)} packed chunks)")

    counts = {"pretrained": expert_counts(load_model().eval(), batches)}
    torch.cuda.empty_cache()
    counts["random"] = expert_counts(build_model(OLMOE_1B_7B).eval(), batches)

    rows = []
    for name, c in counts.items():
        ep8 = c.view(c.shape[0], 8, -1).sum(dim=-1)  # 8 contiguous experts per GPU
        for layer, row in enumerate(c):
            ep_row = ep8[layer]
            rows.append(dict(
                weights=name,
                layer=layer,
                max_over_mean=round((row.max() / row.mean()).item(), 3),
                min_over_mean=round((row.min() / row.mean()).item(), 3),
                unused_experts=int((row == 0).sum()),
                ep8_max_over_mean=round((ep_row.max() / ep_row.mean()).item(), 3),
            ))
        print(
            f"{name:10s} busiest expert {c.max(1).values.div(c.mean(1)).mean():.2f}x mean | "
            f"busiest 8-GPU EP rank {ep8.max(1).values.div(ep8.mean(1)).mean():.2f}x mean (avg over layers)"
        )
    write_csv("routing.csv", rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 7), constrained_layout=True)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 1.0])

    # Top row: 16-layer x 64-expert normalized load heatmaps (pretrained vs random)
    for col, name in enumerate(("pretrained", "random")):
        ax = fig.add_subplot(gs[0, col * 3 : (col + 1) * 3])
        c = counts[name]
        im = ax.imshow(c / c.mean(1, keepdim=True), aspect="auto", cmap="viridis", vmin=0, vmax=3)
        ax.set(title=f"{name} weights ({total_tokens:,} coding_agent_v1 tokens)", xlabel="expert", ylabel="layer")
        if col == 1:
            fig.colorbar(im, ax=ax, label="routed tokens / mean")

    # Bottom row: per-expert normalized distributions for 3 representative pretrained layers
    pre = counts["pretrained"]
    ep_colors = [plt.cm.tab10(e // 8) for e in range(pre.shape[1])]
    for idx, layer in enumerate(HIST_LAYERS):
        ax = fig.add_subplot(gs[1, idx * 2 : (idx + 1) * 2])
        normed = (pre[layer] / pre[layer].mean()).numpy()
        ax.bar(range(len(normed)), normed, color=ep_colors, width=0.85)
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0, label="uniform (1.0x)")
        ax.set(
            title=f"Pretrained Layer {layer} (max {normed.max():.2f}x)",
            xlabel="expert id (colored by 8-GPU EP rank)",
            ylabel="load / mean" if idx == 0 else "",
            xlim=(-1, len(normed)),
        )
        if idx == 0:
            ax.legend(fontsize=8, loc="upper right")

    save_plot(fig, "routing.png")


if __name__ == "__main__":
    main()
