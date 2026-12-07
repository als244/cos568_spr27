#!/usr/bin/env python3
"""Generate a self-contained, zero-dependency interactive HTML Trace Viewer for 3-Tier Evals.

Supports loading one or multiple evaluation JSON reports for single-run inspection or
side-by-side comparison across checkpoints (e.g., Base vs Instruct vs Fine-Tuned).

Usage:
  # Build a portable single-file HTML viewer from one or more JSON reports:
  python eval/trace_viewer.py \
      eval/results_step0_base.json \
      eval/results_step0_instruct.json \
      eval/results_base_50m_shuffled.json \
      --out eval/trace_viewer.html

  # Build and launch a local web server so you can open it immediately in a browser:
  python eval/trace_viewer.py eval/results_*.json --out eval/trace_viewer.html --serve 8765
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import socketserver
from pathlib import Path
from typing import Any


def _normalize_run(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    label = path.stem.removeprefix("results_")

    t1 = raw.get("tier1_tool_calling") or {}
    t2 = raw.get("tier2_coding") or {}
    he = t2.get("humaneval") or {}
    mb = t2.get("mbpp_sanitized") or {}
    t3 = raw.get("tier3_minidebug") or {}

    return {
        "label": label,
        "file": path.name,
        "model": raw.get("model") or raw.get("engine") or label,
        "engine": raw.get("engine", "hf"),
        "summary": {
            "tier1": {k: v for k, v in t1.items() if k != "traces"} if t1 else None,
            "humaneval": {k: v for k, v in he.items() if k != "traces"} if he else None,
            "mbpp": {k: v for k, v in mb.items() if k != "traces"} if mb else None,
            "tier3": {k: v for k, v in t3.items() if k != "transcripts"} if t3 else None,
        },
        "traces": {
            "tier3": t3.get("transcripts") or [],
            "tier1": t1.get("traces") or [],
            "humaneval": he.get("traces") or [],
            "mbpp": mb.get("traces") or [],
        },
    }


def _safe_json_for_html(obj: Any) -> str:
    """Serialize JSON safely for embedding inside <script> (escapes '</' and line seps)."""
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return (
        s.replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>OLMoE Coding-Agent · Eval Trace Viewer</title>
<style>
  :root {
    --bg: #0d1117;
    --bg-elev: #161b22;
    --bg-card: #1c222b;
    --bg-code: #0b0f14;
    --border: #2d3542;
    --text: #e6edf3;
    --text-muted: #8b949e;
    --accent: #58a6ff;
    --accent-soft: rgba(88, 166, 255, 0.14);
    --green: #3fb950;
    --green-soft: rgba(63, 185, 80, 0.14);
    --red: #f85149;
    --red-soft: rgba(248, 81, 73, 0.14);
    --amber: #d29922;
    --amber-soft: rgba(210, 153, 34, 0.15);
    --purple: #bc8cff;
    --purple-soft: rgba(188, 140, 255, 0.14);
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
  }
  [data-theme="light"] {
    --bg: #f6f8fa;
    --bg-elev: #ffffff;
    --bg-card: #ffffff;
    --bg-code: #f0f3f6;
    --border: #d0d7de;
    --text: #1f2328;
    --text-muted: #59636e;
    --accent: #0969da;
    --accent-soft: rgba(9, 105, 218, 0.10);
    --green: #1a7f37;
    --green-soft: rgba(26, 127, 55, 0.11);
    --red: #cf222e;
    --red-soft: rgba(207, 34, 46, 0.10);
    --amber: #9a6700;
    --amber-soft: rgba(154, 103, 0, 0.12);
    --purple: #8250df;
    --purple-soft: rgba(130, 80, 223, 0.11);
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; background: var(--bg); color: var(--text); font-family: var(--sans); font-size: 14px; }
  body { display: flex; flex-direction: column; overflow: hidden; }

  /* Top header */
  header {
    background: var(--bg-elev);
    border-bottom: 1px solid var(--border);
    padding: 10px 16px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
    flex-shrink: 0;
  }
  .brand { font-weight: 700; font-size: 15px; letter-spacing: -0.01em; display: flex; align-items: center; gap: 8px; }
  .brand-dot { width: 9px; height: 9px; border-radius: 50%; background: var(--accent); display: inline-block; }
  .run-pills { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .pill {
    border: 1px solid var(--border);
    background: var(--bg-card);
    color: var(--text);
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.12s;
  }
  .pill:hover { border-color: var(--accent); }
  .pill.active { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); font-weight: 600; }
  .header-right { margin-left: auto; display: flex; align-items: center; gap: 8px; }
  .btn {
    border: 1px solid var(--border);
    background: var(--bg-card);
    color: var(--text);
    padding: 5px 10px;
    border-radius: 6px;
    font-size: 12px;
    cursor: pointer;
  }
  .btn:hover { border-color: var(--accent); }
  .btn.active { background: var(--purple-soft); border-color: var(--purple); color: var(--purple); font-weight: 600; }

  /* Summary scorecard strip */
  .scorebar {
    background: var(--bg-elev);
    border-bottom: 1px solid var(--border);
    padding: 8px 16px;
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    flex-shrink: 0;
  }
  .metric-chip {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 5px 10px;
    display: flex;
    align-items: baseline;
    gap: 6px;
    font-size: 12px;
  }
  .metric-chip .k { color: var(--text-muted); }
  .metric-chip .v { font-weight: 700; font-family: var(--mono); }
  .v-good { color: var(--green); }
  .v-mid { color: var(--amber); }
  .v-low { color: var(--red); }

  /* Workspace layout */
  .workspace { flex: 1; display: flex; min-height: 0; overflow: hidden; }

  /* Sidebar */
  aside {
    width: 340px;
    min-width: 280px;
    max-width: 420px;
    background: var(--bg-elev);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    flex-shrink: 0;
  }
  .tier-tabs {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 4px;
    padding: 8px;
    border-bottom: 1px solid var(--border);
  }
  .tier-tab {
    border: 1px solid var(--border);
    background: var(--bg-card);
    color: var(--text-muted);
    padding: 6px 8px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .tier-tab.active { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }
  .tier-tab .cnt { font-family: var(--mono); font-size: 11px; opacity: 0.85; }
  .controls { padding: 8px; border-bottom: 1px solid var(--border); display: flex; flex-direction: column; gap: 6px; }
  .search {
    width: 100%;
    padding: 6px 10px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    font-size: 12.5px;
    outline: none;
  }
  .search:focus { border-color: var(--accent); }
  .filters { display: flex; flex-wrap: wrap; gap: 4px; }
  .f-pill {
    border: 1px solid var(--border);
    background: transparent;
    color: var(--text-muted);
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    cursor: pointer;
  }
  .f-pill.active { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); font-weight: 600; }
  .task-list { flex: 1; overflow-y: auto; padding: 6px; }
  .task-item {
    padding: 8px 10px;
    border-radius: 7px;
    border: 1px solid transparent;
    cursor: pointer;
    margin-bottom: 4px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .task-item:hover { background: var(--bg-card); }
  .task-item.active { background: var(--accent-soft); border-color: var(--accent); }
  .task-top { display: flex; align-items: center; gap: 7px; }
  .dots-group { display: inline-flex; align-items: center; gap: 3px; flex-shrink: 0; }
  .dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
  .dot-pass { background: var(--green); }
  .dot-fail { background: var(--red); }
  .dot-partial { background: var(--amber); }
  .dot-none { background: var(--border); }
  .task-id { font-family: var(--mono); font-weight: 600; font-size: 12.5px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .task-meta { display: flex; flex-wrap: wrap; gap: 5px; font-size: 11px; color: var(--text-muted); padding-left: 15px; }
  .mini-tag {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0 5px;
    font-size: 10.5px;
    font-family: var(--mono);
  }
  .mini-tag.repair { color: var(--purple); border-color: var(--purple); background: var(--purple-soft); }
  .mini-tag.warn { color: var(--amber); border-color: var(--amber); background: var(--amber-soft); }

  /* Main content pane */
  main { flex: 1; overflow-y: auto; padding: 16px 20px; min-width: 0; }
  .empty-state {
    max-width: 560px;
    margin: 60px auto;
    text-align: center;
    color: var(--text-muted);
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 28px;
  }
  .empty-state h3 { color: var(--text); margin-top: 0; }
  .empty-state code { background: var(--bg-code); padding: 2px 6px; border-radius: 4px; font-family: var(--mono); font-size: 12px; }

  .compare-grid { display: grid; gap: 16px; }
  .compare-col {
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--bg-elev);
    padding: 14px;
    min-width: 0;
  }
  .compare-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 10px;
    margin-bottom: 12px;
    border-bottom: 1px solid var(--border);
    font-weight: 700;
    font-size: 13.5px;
  }

  .trace-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-bottom: 14px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border);
  }
  .trace-title { font-family: var(--mono); font-size: 16px; font-weight: 700; margin-right: 4px; }
  .badge {
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
    font-family: var(--mono);
  }
  .badge-pass { background: var(--green-soft); color: var(--green); border: 1px solid var(--green); }
  .badge-fail { background: var(--red-soft); color: var(--red); border: 1px solid var(--red); }
  .badge-warn { background: var(--amber-soft); color: var(--amber); border: 1px solid var(--amber); }
  .badge-info { background: var(--accent-soft); color: var(--accent); border: 1px solid var(--accent); }
  .badge-purple { background: var(--purple-soft); color: var(--purple); border: 1px solid var(--purple); }
  .badge-muted { background: var(--bg-card); color: var(--text-muted); border: 1px solid var(--border); }

  /* Conversation cards */
  .msg-card {
    border: 1px solid var(--border);
    border-radius: 9px;
    background: var(--bg-elev);
    margin-bottom: 12px;
    overflow: hidden;
  }
  .msg-head {
    padding: 7px 12px;
    font-size: 11.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid var(--border);
    background: var(--bg-card);
  }
  .role-system { color: var(--text-muted); }
  .role-user { color: var(--accent); }
  .role-assistant { color: var(--green); }
  .role-tool { color: var(--amber); }
  .msg-body { padding: 11px 13px; line-height: 1.5; white-space: pre-wrap; word-break: break-word; }

  details.collapsible > summary {
    cursor: pointer;
    list-style: none;
    user-select: none;
  }
  details.collapsible > summary::-webkit-details-marker { display: none; }
  details.collapsible > summary::after {
    content: "▸ show";
    font-weight: 500;
    font-size: 11px;
    color: var(--text-muted);
    text-transform: none;
    letter-spacing: 0;
  }
  details.collapsible[open] > summary::after { content: "▾ hide"; }

  /* Tool call & response cards inside messages */
  .tool-card {
    margin-top: 8px;
    border: 1px solid var(--border);
    border-radius: 7px;
    background: var(--bg-code);
    overflow: hidden;
  }
  .tool-card-head {
    padding: 5px 10px;
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 600;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid var(--border);
    background: var(--bg-card);
  }
  .tool-run { color: var(--amber); }
  .tool-read { color: var(--accent); }
  .tool-write { color: var(--purple); }
  .tool-err { color: var(--red); }

  pre.code-block {
    margin: 0;
    padding: 10px 12px;
    font-family: var(--mono);
    font-size: 12px;
    line-height: 1.48;
    overflow-x: auto;
    white-space: pre;
    background: var(--bg-code);
    color: var(--text);
  }
  pre.wrap-block {
    margin: 0;
    padding: 10px 12px;
    font-family: var(--mono);
    font-size: 12px;
    line-height: 1.48;
    overflow-x: auto;
    white-space: pre-wrap;
    word-break: break-word;
    background: var(--bg-code);
    color: var(--text);
  }
  .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .sys-prose { font-family: var(--sans); font-size: 13px; line-height: 1.55; color: var(--text); white-space: pre-wrap; margin-bottom: 10px; }
  .tool-def-list { display: flex; flex-direction: column; gap: 10px; margin: 10px 0; }
  .tool-def {
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--bg-card);
    overflow: hidden;
  }
  .tool-def-head {
    padding: 7px 11px;
    background: var(--bg-code);
    border-bottom: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 12.5px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
  }
  .tool-def-name { font-weight: 700; color: var(--accent); }
  .tool-def-sig { color: var(--text-muted); font-size: 12px; }
  .tool-def-desc { padding: 8px 11px 6px; font-size: 12.5px; line-height: 1.45; color: var(--text); }
  .param-table { width: 100%; border-collapse: collapse; font-size: 12px; }
  .param-table th {
    text-align: left;
    padding: 5px 11px;
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--text-muted);
    border-top: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
    background: var(--bg-code);
  }
  .param-table td {
    padding: 6px 11px;
    vertical-align: top;
    border-bottom: 1px solid var(--border);
    line-height: 1.45;
  }
  .param-table tr:last-child td { border-bottom: none; }
  .param-name { font-family: var(--mono); font-weight: 600; color: var(--text); white-space: nowrap; }
  .param-type { font-family: var(--mono); font-size: 11px; color: var(--purple); white-space: nowrap; }
  .req-pill {
    display: inline-block;
    font-size: 10px;
    font-weight: 700;
    padding: 1px 5px;
    border-radius: 4px;
    background: var(--amber-soft);
    color: var(--amber);
    margin-left: 4px;
  }
  .opt-pill {
    display: inline-block;
    font-size: 10px;
    padding: 1px 5px;
    border-radius: 4px;
    background: var(--bg-code);
    color: var(--text-muted);
    border: 1px solid var(--border);
    margin-left: 4px;
  }
  .raw-toggle { margin-top: 10px; border: 1px solid var(--border); border-radius: 6px; background: var(--bg-code); overflow: hidden; }
  .raw-toggle > summary { padding: 6px 10px; font-size: 11.5px; color: var(--text-muted); font-weight: 600; display: flex; justify-content: space-between; }
  @media (max-width: 960px) { .two-col { grid-template-columns: 1fr; } aside { width: 260px; } }
  .kbd-hint { font-size: 11px; color: var(--text-muted); padding: 6px 10px; border-top: 1px solid var(--border); display: flex; justify-content: space-between; }
  kbd { background: var(--bg-card); border: 1px solid var(--border); border-radius: 3px; padding: 0 4px; font-family: var(--mono); font-size: 10.5px; }
</style>
</head>
<body>
<header>
  <div class="brand"><span class="brand-dot"></span> OLMoE Coding-Agent · Eval Trace Viewer</div>
  <div class="run-pills" id="runPills"></div>
  <div class="header-right">
    <button class="btn" id="compareBtn" title="Compare all loaded runs side by side on the selected task (Shortcut: c)">Compare Runs</button>
    <button class="btn" id="themeBtn" title="Toggle light/dark theme">Dark Mode</button>
  </div>
</header>
<div class="scorebar" id="scorebar"></div>
<div class="workspace">
  <aside>
    <div class="tier-tabs" id="tierTabs"></div>
    <div class="controls">
      <input class="search" id="searchInput" type="search" placeholder="Filter by task ID, bug kind, tool, code..." />
      <div class="filters" id="filterPills"></div>
    </div>
    <div class="task-list" id="taskList"></div>
    <div class="kbd-hint">
      <span><kbd>j</kbd>/<kbd>k</kbd> navigate</span>
      <span><kbd>c</kbd> compare</span>
      <span id="listCount">0 tasks</span>
    </div>
  </aside>
  <main id="mainPane"></main>
</div>

<script id="eval-data" type="application/json">__EVAL_DATA_JSON__</script>
<script>
(() => {
  const RUNS = JSON.parse(document.getElementById("eval-data").textContent);
  const TIERS = [
    { key: "tier3", label: "MiniDebug-60" },
    { key: "tier1", label: "Tool Calling" },
    { key: "humaneval", label: "HumanEval" },
    { key: "mbpp", label: "MBPP" },
  ];

  const state = {
    runIdx: Math.max(0, RUNS.length - 1),
    selectedRuns: RUNS.map((_, i) => i),
    tier: "tier3",
    filter: "all",
    search: "",
    selectedTaskId: null,
    compareMode: RUNS.length > 1,
  };

  // Pick first tier that actually has saved traces in the active run
  function pickInitialTier() {
    const r = RUNS[state.runIdx];
    for (const t of TIERS) {
      if ((r.traces[t.key] || []).length > 0) {
        state.tier = t.key;
        return;
      }
    }
  }
  pickInitialTier();

  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function pct(v) { return v == null ? "—" : (v * 100).toFixed(1) + "%"; }
  function pctClass(v) { return v == null ? "" : (v >= 0.60 ? "v-good" : (v >= 0.25 ? "v-mid" : "v-low")); }

  function renderRunPills() {
    const el = document.getElementById("runPills");
    el.innerHTML = RUNS.map((r, i) => {
      const active = state.compareMode
        ? state.selectedRuns.includes(i)
        : i === state.runIdx;
      return `<button class="pill ${active ? "active" : ""}" data-idx="${i}" title="${esc(r.model)}${state.compareMode ? " (click to toggle in side-by-side compare)" : ""}">${esc(r.label)}</button>`;
    }).join("");
    el.querySelectorAll("button").forEach(btn => {
      btn.onclick = () => {
        const idx = Number(btn.dataset.idx);
        if (state.compareMode) {
          if (state.selectedRuns.includes(idx)) {
            if (state.selectedRuns.length > 1) {
              state.selectedRuns = state.selectedRuns.filter(x => x !== idx);
            }
          } else {
            state.selectedRuns = [...state.selectedRuns, idx].sort((a, b) => a - b);
          }
          if (!state.selectedRuns.includes(state.runIdx)) {
            state.runIdx = state.selectedRuns[state.selectedRuns.length - 1];
          }
        } else {
          state.runIdx = idx;
        }
        renderAll();
      };
    });
    const cmpBtn = document.getElementById("compareBtn");
    cmpBtn.style.display = RUNS.length > 1 ? "" : "none";
    cmpBtn.classList.toggle("active", state.compareMode);
    cmpBtn.textContent = state.compareMode ? "Side-by-Side: ON" : "Side-by-Side: OFF";
  }

  function renderScorebar() {
    const runsToShow = state.compareMode ? state.selectedRuns.map(i => RUNS[i]) : [RUNS[state.runIdx]];
    if (runsToShow.length === 1) {
      const r = runsToShow[0];
      const s = r.summary;
      const chips = [];
      chips.push(`<div class="metric-chip"><span class="k">Model</span><span class="v">${esc(r.model)}</span></div>`);
      if (s.tier1) {
        chips.push(`<div class="metric-chip"><span class="k">Tool Calling</span><span class="v ${pctClass(s.tier1.exact_match_acc)}">${pct(s.tier1.exact_match_acc)}</span><span class="k">(JSON ${pct(s.tier1.valid_json_rate)})</span></div>`);
      }
      if (s.humaneval) {
        chips.push(`<div class="metric-chip"><span class="k">HumanEval</span><span class="v ${pctClass(s.humaneval.pass_at_1)}">${pct(s.humaneval.pass_at_1)}</span></div>`);
      }
      if (s.mbpp) {
        chips.push(`<div class="metric-chip"><span class="k">MBPP</span><span class="v ${pctClass(s.mbpp.pass_at_1)}">${pct(s.mbpp.pass_at_1)}</span></div>`);
      }
      if (s.tier3) {
        chips.push(`<div class="metric-chip"><span class="k">MiniDebug-60</span><span class="v ${pctClass(s.tier3.final_pass_rate)}">${pct(s.tier3.final_pass_rate)}</span><span class="k">(1f ${pct(s.tier3.single_file_pass_rate)} / mf ${pct(s.tier3.multi_file_pass_rate)} · tools ${pct(s.tier3.valid_tool_call_rate)})</span></div>`);
      }
      document.getElementById("scorebar").innerHTML = chips.join("");
    } else {
      const chips = runsToShow.map(r => {
        const s = r.summary;
        const parts = [];
        if (s.tier1) parts.push(`Tools <span class="v ${pctClass(s.tier1.exact_match_acc)}">${pct(s.tier1.exact_match_acc)}</span>`);
        if (s.humaneval) parts.push(`HumanEval <span class="v ${pctClass(s.humaneval.pass_at_1)}">${pct(s.humaneval.pass_at_1)}</span>`);
        if (s.mbpp) parts.push(`MBPP <span class="v ${pctClass(s.mbpp.pass_at_1)}">${pct(s.mbpp.pass_at_1)}</span>`);
        if (s.tier3) parts.push(`MiniDebug <span class="v ${pctClass(s.tier3.final_pass_rate)}">${pct(s.tier3.final_pass_rate)}</span>`);
        return `<div class="metric-chip"><span class="v">${esc(r.label)}</span><span class="k">·</span>${parts.join(' <span class="k">·</span> ')}</div>`;
      });
      document.getElementById("scorebar").innerHTML = chips.join("");
    }
  }

  function renderTierTabs() {
    const r = RUNS[state.runIdx];
    const el = document.getElementById("tierTabs");
    el.innerHTML = TIERS.map(t => {
      const n = (r.traces[t.key] || []).length;
      return `<button class="tier-tab ${state.tier === t.key ? "active" : ""}" data-tier="${t.key}"><span>${t.label}</span><span class="cnt">${n}</span></button>`;
    }).join("");
    el.querySelectorAll("button").forEach(btn => {
      btn.onclick = () => {
        state.tier = btn.dataset.tier;
        state.filter = "all";
        state.selectedTaskId = null;
        renderSidebarAndMain();
      };
    });
  }

  function getEndReason(it) {
    if (it.end_reason) return it.end_reason;
    const asst = (it.messages || []).filter(m => m.role === "assistant");
    const last = asst[asst.length - 1];
    const maxT = it.max_turns || 6;
    if ((it.turns_used || 0) >= maxT && last && (last.content || "").includes("<tool_call>")) {
      return "max_turns";
    }
    return "agent_stop";
  }

  function filterDefsForTier(tier) {
    const multi = RUNS.length > 1 ? [["diff", "Run Diff"]] : [];
    if (tier === "tier3") {
      return [
        ["all", "All"],
        ["passed", "Solved"],
        ["failed", "Failed"],
        ...multi,
        ["max_turns", "Hit Max Turns"],
        ["agent_stop", "Model Finished"],
        ["repaired", "Self-Repaired"],
        ["single", "Single-File"],
        ["multi", "Multi-File"],
      ];
    }
    if (tier === "tier1") {
      return [
        ["all", "All"],
        ["exact", "Exact Match"],
        ["name_only", "Name Only"],
        ["bad_json", "Invalid JSON"],
        ["truncated", "Truncated (len)"],
        ...multi,
      ];
    }
    return [
      ["all", "All"],
      ["passed", "Passed"],
      ["failed", "Failed"],
      ["syntax_err", "Syntax Err"],
      ["truncated", "Truncated (len)"],
      ...multi,
    ];
  }

  function isPassedItem(it) {
    if (!it) return null;
    if (state.tier === "tier3") return Boolean(it.solved);
    if (state.tier === "tier1") return Boolean(it.exact_match);
    return Boolean(it.passed);
  }

  function taskHasRunDiff(taskId) {
    const idxs = state.compareMode ? state.selectedRuns : RUNS.map((_, i) => i);
    const vals = idxs
      .map(i => (RUNS[i].traces[state.tier] || []).find(x => x.task_id === taskId))
      .map(isPassedItem)
      .filter(v => v !== null);
    return new Set(vals).size > 1;
  }

  function getFilteredItems(run) {
    const items = run.traces[state.tier] || [];
    const q = state.search.trim().toLowerCase();
    return items.filter(it => {
      if (state.filter === "diff") {
        if (!taskHasRunDiff(it.task_id)) return false;
      } else if (state.tier === "tier3") {
        if (state.filter === "passed" && !it.solved) return false;
        if (state.filter === "failed" && it.solved) return false;
        if (state.filter === "max_turns" && getEndReason(it) !== "max_turns") return false;
        if (state.filter === "agent_stop" && getEndReason(it) !== "agent_stop") return false;
        if (state.filter === "repaired" && !(it.solved && !it.passed_after_first_edit)) return false;
        if (state.filter === "single" && it.mode !== "single_file") return false;
        if (state.filter === "multi" && it.mode !== "multi_file") return false;
      } else if (state.tier === "tier1") {
        if (state.filter === "exact" && !it.exact_match) return false;
        if (state.filter === "name_only" && !(it.tool_name_match && !it.exact_match)) return false;
        if (state.filter === "bad_json" && it.valid_json) return false;
        if (state.filter === "truncated" && it.stop_reason !== "length") return false;
      } else {
        if (state.filter === "passed" && !it.passed) return false;
        if (state.filter === "failed" && it.passed) return false;
        if (state.filter === "syntax_err" && it.syntax_valid) return false;
        if (state.filter === "truncated" && it.stop_reason !== "length") return false;
      }
      if (!q) return true;
      const hay = JSON.stringify(it).toLowerCase();
      return hay.includes(q);
    });
  }

  function renderFilters() {
    const el = document.getElementById("filterPills");
    el.innerHTML = filterDefsForTier(state.tier).map(([k, lbl]) =>
      `<button class="f-pill ${state.filter === k ? "active" : ""}" data-f="${k}">${lbl}</button>`
    ).join("");
    el.querySelectorAll("button").forEach(btn => {
      btn.onclick = () => {
        state.filter = btn.dataset.f;
        renderListAndMain();
      };
    });
  }

  function statusDot(it) {
    if (state.tier === "tier3") return it.solved ? "dot-pass" : "dot-fail";
    if (state.tier === "tier1") return it.exact_match ? "dot-pass" : (it.tool_name_match ? "dot-partial" : "dot-fail");
    return it.passed ? "dot-pass" : "dot-fail";
  }

  let currentFiltered = [];

  function renderListAndMain() {
    const run = RUNS[state.runIdx];
    currentFiltered = getFilteredItems(run);
    document.getElementById("listCount").textContent = `${currentFiltered.length} / ${(run.traces[state.tier] || []).length} tasks`;

    if (!currentFiltered.some(x => x.task_id === state.selectedTaskId)) {
      state.selectedTaskId = currentFiltered.length ? currentFiltered[0].task_id : null;
    }

    const listEl = document.getElementById("taskList");
    const cmpRuns = state.compareMode ? state.selectedRuns.map(i => RUNS[i]) : null;
    listEl.innerHTML = currentFiltered.map(it => {
      const active = it.task_id === state.selectedTaskId ? "active" : "";
      let meta = "";
      if (state.tier === "tier3") {
        const rep = (it.solved && !it.passed_after_first_edit) ? `<span class="mini-tag repair">self-repaired</span>` : "";
        const er = getEndReason(it);
        const endTag = er === "max_turns" ? `<span class="mini-tag warn">max_turns</span>` : (er === "truncated" ? `<span class="mini-tag warn">len</span>` : "");
        meta = `<span class="mini-tag">${it.mode === "multi_file" ? "multi" : "single"}</span>`
             + `<span class="mini-tag">${esc(it.bug_kind || "")}</span>`
             + `<span class="mini-tag">${it.turns_used}t</span>${endTag}${rep}`;
      } else if (state.tier === "tier1") {
        const lenTag = it.stop_reason === "length" ? `<span class="mini-tag warn">len</span>` : "";
        meta = `<span class="mini-tag">${esc((it.source || "").split("/").pop())}</span>`
             + `<span class="mini-tag">${it.valid_json ? "json ok" : "bad json"}</span>${lenTag}`;
      } else {
        const lenTag = it.stop_reason === "length" ? `<span class="mini-tag warn">len</span>` : "";
        meta = it.entry_point ? `<span class="mini-tag">${esc(it.entry_point)}</span>` : "";
        meta += `<span class="mini-tag">${it.syntax_valid ? "syntax ok" : "syntax err"}</span>${lenTag}`;
      }
      const dotsHtml = cmpRuns
        ? `<span class="dots-group">${cmpRuns.map(r => {
            const m = (r.traces[state.tier] || []).find(x => x.task_id === it.task_id);
            const cls = m ? statusDot(m) : "dot-none";
            return `<span class="dot ${cls}" title="${esc(r.label)}: ${m ? (isPassedItem(m) ? "PASS" : "FAIL") : "missing"}"></span>`;
          }).join("")}</span>`
        : `<span class="dot ${statusDot(it)}"></span>`;
      return `
        <div class="task-item ${active}" data-id="${esc(it.task_id)}">
          <div class="task-top">${dotsHtml}<span class="task-id">${esc(it.task_id)}</span></div>
          <div class="task-meta">${meta}</div>
        </div>`;
    }).join("");

    listEl.querySelectorAll(".task-item").forEach(item => {
      item.onclick = () => {
        state.selectedTaskId = item.dataset.id;
        renderListAndMain();
      };
    });

    renderMain();
  }

  function parseTaggedBlocks(text, tag) {
    const re = new RegExp(`<${tag}>([\\s\\S]*?)<\\/${tag}>`, "g");
    const blocks = [];
    let stripped = text;
    let m;
    while ((m = re.exec(text)) !== null) {
      blocks.push(m[1].trim());
    }
    stripped = text.replace(re, "").trim();
    return { stripped, blocks };
  }

  function renderToolCallCard(rawJson) {
    try {
      const obj = JSON.parse(rawJson);
      const name = obj.name || "unknown";
      const args = obj.arguments || {};
      const cls = name === "run_tests" ? "tool-run" : (name === "read_file" ? "tool-read" : (name === "write_file" ? "tool-write" : "tool-err"));
      if (name === "write_file" && typeof args.content === "string") {
        const lines = args.content.split("\n").map((ln, idx) => `${String(idx + 1).padStart(4, " ")} | ${ln}`).join("\n");
        return `
          <div class="tool-card">
            <div class="tool-card-head"><span class="${cls}">write_file("${esc(args.path || "")}")</span><span class="badge badge-purple">${args.content.split("\n").length} lines</span></div>
            <pre class="code-block">${esc(lines)}</pre>
          </div>`;
      }
      if (name === "read_file") {
        return `
          <div class="tool-card">
            <div class="tool-card-head"><span class="${cls}">read_file("${esc(args.path || "")}")</span><span class="badge badge-info">read</span></div>
          </div>`;
      }
      if (name === "run_tests") {
        return `
          <div class="tool-card">
            <div class="tool-card-head"><span class="${cls}">run_tests()</span><span class="badge badge-warn">pytest</span></div>
          </div>`;
      }
      return `
        <div class="tool-card">
          <div class="tool-card-head"><span class="${cls}">${esc(name)}</span><span class="badge badge-muted">tool_call</span></div>
          <pre class="code-block">${esc(JSON.stringify(args, null, 2))}</pre>
        </div>`;
    } catch {
      return `
        <div class="tool-card">
          <div class="tool-card-head"><span class="tool-err">Malformed &lt;tool_call&gt;</span></div>
          <pre class="wrap-block">${esc(rawJson)}</pre>
        </div>`;
    }
  }

  function renderToolResponseCard(rawJson) {
    try {
      const obj = JSON.parse(rawJson);
      const name = obj.name || "tool";
      const content = obj.content;
      if (name === "run_tests" && content && typeof content === "object") {
        const ok = content.exit_code === 0;
        return `
          <div class="tool-card">
            <div class="tool-card-head">
              <span class="tool-run">run_tests result</span>
              <span class="badge ${ok ? "badge-pass" : "badge-fail"}">exit_code: ${content.exit_code}</span>
            </div>
            <pre class="wrap-block">${esc(content.output || "")}</pre>
          </div>`;
      }
      if (name === "read_file" && content && typeof content === "object" && typeof content.content === "string") {
        return `
          <div class="tool-card">
            <details class="collapsible" open>
              <summary class="tool-card-head"><span class="tool-read">read_file: ${esc(content.path || "")}</span></summary>
              <pre class="code-block">${esc(content.content)}</pre>
            </details>
          </div>`;
      }
      if (name === "write_file" && content && typeof content === "object") {
        const ok = !content.error;
        return `
          <div class="tool-card">
            <div class="tool-card-head">
              <span class="tool-write">write_file: ${esc(content.path || "")}</span>
              <span class="badge ${ok ? "badge-pass" : "badge-fail"}">${esc(content.status || content.error || "ok")}</span>
            </div>
          </div>`;
      }
      return `
        <div class="tool-card">
          <div class="tool-card-head"><span class="tool-err">${esc(name)}</span></div>
          <pre class="wrap-block">${esc(typeof content === "string" ? content : JSON.stringify(content, null, 2))}</pre>
        </div>`;
    } catch {
      return `<div class="tool-card"><pre class="wrap-block">${esc(rawJson)}</pre></div>`;
    }
  }

  function parseToolsFromSystem(content) {
    const matches = [...content.matchAll(/<tools>([\s\S]*?)<\/tools>/g)];
    let bestMatch = null;
    let parsed = [];
    for (const m of matches) {
      const rawBlock = m[1].trim();
      if (!rawBlock) continue;
      let cand = [];
      try {
        const obj = JSON.parse(rawBlock);
        cand = Array.isArray(obj) ? obj : [obj];
      } catch {
        for (const ln of rawBlock.split("\n")) {
          const t = ln.trim();
          if (!t) continue;
          try { cand.push(JSON.parse(t)); } catch {}
        }
      }
      if (cand.length) {
        bestMatch = m;
        parsed = cand;
        break;
      }
    }
    if (!bestMatch) return { tools: [], before: content, after: "" };
    const before = content.slice(0, bestMatch.index).trim();
    const after = content.slice(bestMatch.index + bestMatch[0].length).trim();
    const tools = parsed.map(item => {
      const fn = (item && item.function && typeof item.function === "object") ? item.function : item;
      if (!fn || typeof fn !== "object" || !fn.name) return null;
      const params = (fn.parameters && typeof fn.parameters === "object") ? fn.parameters : {};
      const props = (params.properties && typeof params.properties === "object") ? params.properties : {};
      const required = new Set(Array.isArray(params.required) ? params.required : []);
      return {
        name: String(fn.name),
        description: String(fn.description || ""),
        props,
        required,
      };
    }).filter(Boolean);
    return { tools, before, after };
  }

  function renderToolDefCard(t) {
    const propEntries = Object.entries(t.props || {});
    const sigArgs = propEntries.map(([k]) => t.required.has(k) ? k : `${k}?`).join(", ");
    let paramsHtml = "";
    if (propEntries.length) {
      const rows = propEntries.map(([pname, pspec]) => {
        const spec = (pspec && typeof pspec === "object") ? pspec : {};
        const ptype = spec.type || (Array.isArray(spec.anyOf) ? spec.anyOf.map(x => x.type).filter(Boolean).join(" | ") : "any");
        const isReq = t.required.has(pname);
        const extras = [];
        if (Array.isArray(spec.enum) && spec.enum.length) extras.push(`enum: ${spec.enum.map(x => JSON.stringify(x)).join(", ")}`);
        if (spec.default !== undefined) extras.push(`default: ${JSON.stringify(spec.default)}`);
        const extraHtml = extras.length ? `<div style="margin-top:3px;font-family:var(--mono);font-size:11px;color:var(--text-muted)">${esc(extras.join(" · "))}</div>` : "";
        return `
          <tr>
            <td><span class="param-name">${esc(pname)}</span>${isReq ? '<span class="req-pill">req</span>' : '<span class="opt-pill">opt</span>'}</td>
            <td><span class="param-type">${esc(ptype)}</span></td>
            <td>${esc(spec.description || "")}${extraHtml}</td>
          </tr>`;
      }).join("");
      paramsHtml = `
        <table class="param-table">
          <thead><tr><th>Parameter</th><th>Type</th><th>Description</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>`;
    } else {
      paramsHtml = `<div style="padding:4px 11px 8px;font-size:11.5px;color:var(--text-muted);font-style:italic">No parameters</div>`;
    }
    return `
      <div class="tool-def">
        <div class="tool-def-head">
          <span class="tool-def-name">${esc(t.name)}</span><span class="tool-def-sig">(${esc(sigArgs)})</span>
        </div>
        ${t.description ? `<div class="tool-def-desc">${esc(t.description)}</div>` : ""}
        ${paramsHtml}
      </div>`;
  }

  function renderSystemPromptCard(content) {
    const { tools, before, after } = parseToolsFromSystem(content || "");
    const countBadge = tools.length
      ? `<span class="badge badge-info" style="margin-left:8px;text-transform:none;letter-spacing:0">${tools.length} tool${tools.length === 1 ? "" : "s"}: ${esc(tools.map(t => t.name).slice(0, 4).join(", "))}${tools.length > 4 ? "…" : ""}</span>`
      : "";
    if (!tools.length) {
      return `
        <div class="msg-card">
          <details class="collapsible">
            <summary class="msg-head role-system"><span>System Prompt</span></summary>
            <div class="msg-body"><div class="sys-prose">${esc(content)}</div></div>
          </details>
        </div>`;
    }
    return `
      <div class="msg-card">
        <details class="collapsible">
          <summary class="msg-head role-system"><span>System Prompt &amp; Tools${countBadge}</span></summary>
          <div class="msg-body" style="white-space:normal">
            ${before ? `<div class="sys-prose">${esc(before)}</div>` : ""}
            <div class="tool-def-list">${tools.map(renderToolDefCard).join("")}</div>
            ${after ? `<div class="sys-prose" style="color:var(--text-muted);font-size:12px;margin-top:8px">${esc(after)}</div>` : ""}
            <details class="collapsible raw-toggle">
              <summary><span>Raw System Prompt</span></summary>
              <pre class="wrap-block">${esc(content)}</pre>
            </details>
          </div>
        </details>
      </div>`;
  }

  function renderTier3Trace(it) {
    const endReason = getEndReason(it);
    const endLabel = endReason === "max_turns"
      ? `end: max_turns (${it.max_turns || 6})`
      : (endReason === "truncated" ? "end: truncated (len)" : "end: model finished (no tool call)");
    const endBadgeCls = endReason === "agent_stop" ? "badge-muted" : "badge-warn";
    const badges = [
      `<span class="badge ${it.solved ? "badge-pass" : "badge-fail"}">${it.solved ? "SOLVED" : "FAILED"}</span>`,
      `<span class="badge ${endBadgeCls}">${endLabel}</span>`,
      `<span class="badge badge-info">${esc(it.mode)}</span>`,
      `<span class="badge badge-muted">${esc(it.bug_kind)}</span>`,
      `<span class="badge badge-muted">${it.turns_used} turns</span>`,
    ];
    if (it.passed_after_first_edit) {
      badges.push(`<span class="badge badge-pass">1st-edit pass</span>`);
    } else if (it.solved) {
      badges.push(`<span class="badge badge-purple">self-repaired</span>`);
    }

    let turnNum = 0;
    const msgHtml = (it.messages || []).map(m => {
      if (m.role === "system") {
        return renderSystemPromptCard(m.content);
      }
      if (m.role === "user" && m.content.includes("<tool_response>")) {
        const { stripped, blocks } = parseTaggedBlocks(m.content, "tool_response");
        return `
          <div class="msg-card">
            <div class="msg-head role-tool"><span>Tool Response</span></div>
            <div class="msg-body">
              ${stripped ? `<div>${esc(stripped)}</div>` : ""}
              ${blocks.map(renderToolResponseCard).join("")}
            </div>
          </div>`;
      }
      if (m.role === "user") {
        return `
          <div class="msg-card">
            <div class="msg-head role-user"><span>User Prompt</span></div>
            <div class="msg-body">${esc(m.content)}</div>
          </div>`;
      }
      turnNum += 1;
      const { stripped, blocks } = parseTaggedBlocks(m.content, "tool_call");
      const turnMeta = m.stop_reason
        ? `<span class="badge ${m.stop_reason === "length" ? "badge-warn" : "badge-muted"}" style="text-transform:none;letter-spacing:0">stop: ${esc(m.stop_reason)}${m.generated_tokens != null ? ` · ${m.generated_tokens} tok` : ""}</span>`
        : "";
      return `
        <div class="msg-card">
          <div class="msg-head role-assistant"><span>Assistant · Turn ${turnNum}</span>${turnMeta}</div>
          <div class="msg-body">
            ${stripped ? `<div>${esc(stripped)}</div>` : ""}
            ${blocks.map(renderToolCallCard).join("")}
          </div>
        </div>`;
    }).join("");

    const finalBox = `
      <div class="msg-card">
        <div class="msg-head ${it.solved ? "role-assistant" : "tool-err"}"><span>Final Pytest Verdict</span><span class="badge ${it.solved ? "badge-pass" : "badge-fail"}">${it.solved ? "PASS" : "FAIL"}</span></div>
        <pre class="wrap-block">${esc(it.final_pytest || "(no output)")}</pre>
      </div>`;

    return `
      <div class="trace-header"><span class="trace-title">${esc(it.task_id)}</span>${badges.join("")}</div>
      ${msgHtml}
      ${finalBox}`;
  }

  function renderTier1Trace(it) {
    const badges = [
      `<span class="badge ${it.exact_match ? "badge-pass" : "badge-fail"}">${it.exact_match ? "EXACT MATCH" : "MISMATCH"}</span>`,
      `<span class="badge ${it.tool_name_match ? "badge-pass" : "badge-warn"}">name: ${it.tool_name_match ? "ok" : "wrong"}</span>`,
      `<span class="badge ${it.valid_json ? "badge-pass" : "badge-fail"}">json: ${it.valid_json ? "valid" : "invalid"}</span>`,
      `<span class="badge ${it.stop_reason === "length" ? "badge-warn" : "badge-muted"}">stop: ${esc(it.stop_reason)}</span>`,
      `<span class="badge badge-muted">${it.generated_tokens} tok</span>`,
    ];
    const msgs = (it.prompt_messages || []).map(m => {
      if (m.role === "system") {
        return renderSystemPromptCard(m.content);
      }
      return `<div class="msg-card"><div class="msg-head ${m.role === "user" ? "role-user" : "role-assistant"}"><span>${esc(m.role)}</span></div><div class="msg-body">${esc(m.content)}</div></div>`;
    }).join("");
    const errBox = (it.parse_errors && it.parse_errors.length)
      ? `<div class="msg-card"><div class="msg-head tool-err"><span>Parse Errors</span></div><pre class="wrap-block">${esc(it.parse_errors.join("\n"))}</pre></div>`
      : "";
    return `
      <div class="trace-header"><span class="trace-title">${esc(it.task_id)}</span>${badges.join("")}</div>
      ${msgs}
      <div class="two-col">
        <div class="msg-card"><div class="msg-head role-assistant"><span>Predicted Calls</span></div><pre class="code-block">${esc(JSON.stringify(it.parsed_calls, null, 2))}</pre></div>
        <div class="msg-card"><div class="msg-head role-user"><span>Expected Calls</span></div><pre class="code-block">${esc(JSON.stringify(it.expected_calls, null, 2))}</pre></div>
      </div>
      ${errBox}
      <div class="msg-card"><div class="msg-head role-system"><span>Raw Model Output</span></div><pre class="wrap-block">${esc(it.raw_output)}</pre></div>`;
  }

  function renderTier2Trace(it) {
    const badges = [
      `<span class="badge ${it.passed ? "badge-pass" : "badge-fail"}">${it.passed ? "PASSED" : "FAILED"}</span>`,
      `<span class="badge ${it.syntax_valid ? "badge-pass" : "badge-fail"}">syntax: ${it.syntax_valid ? "valid" : "error"}</span>`,
      `<span class="badge ${it.stop_reason === "length" ? "badge-warn" : "badge-muted"}">stop: ${esc(it.stop_reason)}</span>`,
      `<span class="badge badge-muted">${it.generated_tokens} tok</span>`,
    ];
    if (it.entry_point) badges.splice(1, 0, `<span class="badge badge-info">${esc(it.entry_point)}</span>`);
    const testsBlock = (it.test_list && it.test_list.length)
      ? `<div class="msg-card"><div class="msg-head role-system"><span>Unit Tests</span></div><pre class="code-block">${esc(it.test_list.join("\n"))}</pre></div>`
      : "";
    return `
      <div class="trace-header"><span class="trace-title">${esc(it.task_id)}</span>${badges.join("")}</div>
      <div class="msg-card"><div class="msg-head role-user"><span>Problem Prompt</span></div><pre class="wrap-block">${esc(it.prompt)}</pre></div>
      ${testsBlock}
      <div class="msg-card"><div class="msg-head role-assistant"><span>Extracted Python Code</span></div><pre class="code-block">${esc(it.extracted_code)}</pre></div>
      <div class="msg-card"><div class="msg-head ${it.passed ? "role-assistant" : "tool-err"}"><span>Execution Result</span></div><pre class="wrap-block">${esc(it.exec_output || (it.passed ? "All assertions passed." : "(no stderr)"))}</pre></div>
      <div class="msg-card"><details class="collapsible"><summary class="msg-head role-system"><span>Raw Model Output</span></summary><pre class="wrap-block">${esc(it.raw_output)}</pre></details></div>`;
  }

  function renderTrace(it) {
    if (!it) return `<div class="empty-state"><p>No trace found for this task in this run.</p></div>`;
    if (state.tier === "tier3") return renderTier3Trace(it);
    if (state.tier === "tier1") return renderTier1Trace(it);
    return renderTier2Trace(it);
  }

  function renderMain() {
    const main = document.getElementById("mainPane");
    const activeRun = RUNS[state.runIdx];
    const traces = activeRun.traces[state.tier] || [];
    if (!traces.length) {
      main.innerHTML = `
        <div class="empty-state">
          <h3>No saved traces for this tier in <code>${esc(activeRun.label)}</code></h3>
          <p>This report was generated before per-example trace saving was enabled for this tier, or was run with <code>--no-traces</code>.</p>
          <p>Switch to <strong>MiniDebug-60</strong> above to inspect saved multi-turn trajectories, or re-run <code>eval/run_eval.py</code> (traces are now saved across all benchmarks automatically).</p>
        </div>`;
      return;
    }
    if (!state.selectedTaskId) {
      main.innerHTML = `<div class="empty-state"><h3>No tasks match the current filter</h3><p>Clear your search query or switch filters in the sidebar.</p></div>`;
      return;
    }

    if (state.compareMode && state.selectedRuns.length > 1) {
      const shownRuns = state.selectedRuns.map(i => RUNS[i]);
      const cols = shownRuns.map(r => {
        const match = (r.traces[state.tier] || []).find(x => x.task_id === state.selectedTaskId);
        return `
          <div class="compare-col">
            <div class="compare-hdr"><span>${esc(r.label)}</span><span style="font-weight:400;color:var(--text-muted);font-size:11.5px">${esc(r.model)}</span></div>
            ${renderTrace(match)}
          </div>`;
      }).join("");
      main.innerHTML = `<div class="compare-grid" style="grid-template-columns: repeat(${Math.min(shownRuns.length, 3)}, minmax(0, 1fr))">${cols}</div>`;
    } else {
      const activeIdx = state.compareMode ? state.selectedRuns[0] : state.runIdx;
      const item = (RUNS[activeIdx].traces[state.tier] || []).find(x => x.task_id === state.selectedTaskId);
      main.innerHTML = renderTrace(item);
    }
    main.scrollTop = 0;
  }

  function renderSidebarAndMain() {
    renderTierTabs();
    renderFilters();
    renderListAndMain();
  }

  function renderAll() {
    renderRunPills();
    renderScorebar();
    renderSidebarAndMain();
  }

  document.getElementById("searchInput").addEventListener("input", e => {
    state.search = e.target.value;
    renderListAndMain();
  });

  document.getElementById("compareBtn").onclick = () => {
    state.compareMode = !state.compareMode;
    renderAll();
  };

  document.getElementById("themeBtn").onclick = () => {
    const html = document.documentElement;
    const next = html.dataset.theme === "dark" ? "light" : "dark";
    html.dataset.theme = next;
    document.getElementById("themeBtn").textContent = next === "dark" ? "Light Mode" : "Dark Mode";
  };

  document.addEventListener("keydown", e => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
    if (e.key === "j" || e.key === "ArrowDown") {
      e.preventDefault();
      const idx = currentFiltered.findIndex(x => x.task_id === state.selectedTaskId);
      if (idx >= 0 && idx + 1 < currentFiltered.length) {
        state.selectedTaskId = currentFiltered[idx + 1].task_id;
        renderListAndMain();
      }
    } else if (e.key === "k" || e.key === "ArrowUp") {
      e.preventDefault();
      const idx = currentFiltered.findIndex(x => x.task_id === state.selectedTaskId);
      if (idx > 0) {
        state.selectedTaskId = currentFiltered[idx - 1].task_id;
        renderListAndMain();
      }
    } else if (e.key === "c" && RUNS.length > 1) {
      state.compareMode = !state.compareMode;
      renderAll();
    }
  });

  renderAll();
})();
</script>
</body>
</html>
"""


def write_trace_viewer_html(json_paths: list[Path], out_html: Path) -> Path:
    runs = [_normalize_run(Path(p)) for p in json_paths]
    payload = _safe_json_for_html(runs)
    html = _HTML_TEMPLATE.replace("__EVAL_DATA_JSON__", payload)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return out_html


def main() -> None:
    ap = argparse.ArgumentParser(description="Build interactive HTML Trace Viewer from eval JSON reports")
    ap.add_argument("reports", nargs="+", help="One or more eval JSON report files")
    ap.add_argument("--out", default="eval/trace_viewer.html", help="Output HTML file path")
    ap.add_argument("--serve", type=int, default=0, help="Optional port to serve the generated HTML locally")
    args = ap.parse_args()

    out_path = write_trace_viewer_html([Path(p) for p in args.reports], Path(args.out))
    size_mb = out_path.stat().st_size / 1e6
    print(f"Generated interactive trace viewer -> {out_path.resolve()} ({size_mb:.2f} MB)")

    if args.serve > 0:
        directory = str(out_path.parent.resolve())
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=directory)
        with socketserver.TCPServer(("127.0.0.1", args.serve), handler) as httpd:
            print(f"Serving at http://127.0.0.1:{args.serve}/{out_path.name}  (Ctrl-C to stop)")
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                print("\nStopped.")


if __name__ == "__main__":
    main()
