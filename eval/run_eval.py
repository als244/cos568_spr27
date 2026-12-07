#!/usr/bin/env python3
"""Unified 3-Tier Evaluation Harness for OLMoE Coding-Agent (Assignments 2 & 3).

Tiers:
  Tier 1 (Tool-Calling Validity & Accuracy):
      data/tier1_tool_eval.jsonl (n=200 held-out Hermes + ToolACE tasks)
      Metrics: valid_json_rate, tool_name_acc, exact_match_acc, clean_stop_rate

  Tier 2 (Single-Turn Python Coding):
      data/tier2_humaneval.jsonl (n=164) + data/tier2_mbpp_sanitized.jsonl (n=257)
      Metrics: pass@1, syntax_valid_rate

  Tier 3 (Live Multi-Turn Coding Agent — MiniDebug-60):
      data/tier3_minidebug_60.json (40 single-file + 20 multi-file Python repos)
      Live sandboxed tool loop: read_file / write_file / run_tests (up to 6 turns)
      Metrics: final_pass_rate, first_edit_pass_rate (self-repair delta!),
               single_file_pass, multi_file_pass, valid_tool_call_rate, avg_turns

All tiers also record inference throughput (gen_tok/s, wall_sec, total_gen_tokens)
for Assignment 3 inference engine benchmarking.

Usage:
  # Verify harness on CPU with oracle engine:
  python eval/run_eval.py --engine mock_oracle --tiers 1,2,3

  # Evaluate OLMoE Base or fine-tuned HF checkpoint:
  python eval/run_eval.py --engine hf --model allenai/OLMoE-1B-7B-0924 --tiers 1,2,3 --out eval/results_base.json

  # Evaluate Assignment 3 custom inference engine:
  python eval/run_eval.py --engine custom:my_engine:MyMoEEngine --model ./ckpt --tiers 1,2,3
"""

from __future__ import annotations

import argparse
import ast
from contextlib import ExitStack
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _resolve_eval_data_dir() -> Path:
    for cand in (
        os.environ.get("COS568_EVAL_DIR"),
        os.path.join(os.environ["COS568_ROOT"], "shared", "eval") if os.environ.get("COS568_ROOT") else None,
        "/u/as1669/cos568_data/eval",
        str(PROJECT_ROOT / "data"),
    ):
        if cand and Path(cand).is_dir() and (Path(cand) / "tier3_minidebug_60.json").exists():
            return Path(cand)
    return PROJECT_ROOT / "data"


DATA_DIR = _resolve_eval_data_dir()

from common_format import (
    format_tool_response,
    parse_tool_calls,
)
from display import EvalDisplay, fmt_pct
from engines import InferenceEngine, MockOracleEngine, load_engine
from sandbox import WorkspaceSandbox, extract_python_code, run_python_script


def _norm_value(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _norm_value(val) for k, val in sorted(v.items())}
    if isinstance(v, list):
        return [_norm_value(x) for x in v]
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def _calls_exact_match(pred: list[dict[str, Any]], exp: list[dict[str, Any]]) -> bool:
    if len(pred) != len(exp):
        return False
    for p, e in zip(pred, exp):
        if p.get("name") != e.get("name"):
            return False
        if _norm_value(p.get("arguments", {})) != _norm_value(e.get("arguments", {})):
            return False
    return True


def _calls_name_match(pred: list[dict[str, Any]], exp: list[dict[str, Any]]) -> bool:
    return [c.get("name") for c in pred] == [c.get("name") for c in exp]


# ---------------------------------------------------------------------------
# Tier 1: Tool-Call Validity & Accuracy
# ---------------------------------------------------------------------------

def eval_tier1(
    engine: InferenceEngine,
    limit: int | None = None,
    batch_size: int = 1,
    max_new_tokens: int = 256,
    save_traces: bool = False,
    display: EvalDisplay | None = None,
) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in open(DATA_DIR / "tier1_tool_eval.jsonl")]
    if limit:
        rows = rows[:limit]

    valid_json = 0
    name_ok = 0
    exact_ok = 0
    clean_stop = 0
    total_gen_toks = 0
    total_lat = 0.0
    seen = 0
    traces: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    disp = display or EvalDisplay(quiet=True)
    with disp.track("Tool Calling", len(rows)) as prog:
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            prompts = [engine.formatter.render(r["prompt_messages"], add_generation_prompt=True) for r in chunk]
            if isinstance(engine, MockOracleEngine):
                results = []
                for r, p in zip(chunk, prompts):
                    engine.set_oracle_task({**r, "_oracle_kind": "tier1"})
                    results.append(engine.generate(p, max_new_tokens=max_new_tokens, stop=["</tool_call>"]))
            else:
                results = engine.generate_batch(prompts, max_new_tokens=max_new_tokens, stop=["</tool_call>"])

            for r, res in zip(chunk, results):
                seen += 1
                total_gen_toks += res.generated_tokens
                total_lat += res.latency_sec
                if res.stop_reason != "length":
                    clean_stop += 1
                calls, errs = parse_tool_calls(res.text)
                is_valid = bool(calls and not errs)
                is_name = is_valid and _calls_name_match(calls, r["expected_calls"])
                is_exact = is_valid and _calls_exact_match(calls, r["expected_calls"])
                if is_valid:
                    valid_json += 1
                if is_name:
                    name_ok += 1
                if is_exact:
                    exact_ok += 1
                if save_traces:
                    traces.append({
                        "task_id": r.get("id", f"tier1_{seen}"),
                        "source": r.get("source", ""),
                        "prompt_messages": r["prompt_messages"],
                        "raw_output": res.text,
                        "stop_reason": res.stop_reason,
                        "generated_tokens": res.generated_tokens,
                        "parsed_calls": calls,
                        "parse_errors": errs,
                        "expected_calls": r["expected_calls"],
                        "valid_json": is_valid,
                        "tool_name_match": is_name,
                        "exact_match": is_exact,
                    })

            tps = total_gen_toks / max(1e-6, total_lat)
            prog.advance(
                len(chunk),
                metrics=(
                    f"exact {fmt_pct(exact_ok / seen)} · name {fmt_pct(name_ok / seen)} · "
                    f"json {fmt_pct(valid_json / seen)} · {tps:.0f} tok/s"
                ),
            )

    wall = time.perf_counter() - t0
    n = max(1, len(rows))
    out: dict[str, Any] = {
        "n": len(rows),
        "valid_json_rate": round(valid_json / n, 4),
        "tool_name_acc": round(name_ok / n, 4),
        "exact_match_acc": round(exact_ok / n, 4),
        "clean_stop_rate": round(clean_stop / n, 4),
        "total_gen_tokens": total_gen_toks,
        "gen_tok_per_sec": round(total_gen_toks / max(1e-6, total_lat), 2),
        "wall_sec": round(wall, 2),
    }
    if save_traces:
        out["traces"] = traces
    return out


# ---------------------------------------------------------------------------
# Tier 2: Single-Turn Python Coding (HumanEval + MBPP-Sanitized)
# ---------------------------------------------------------------------------

def _eval_humaneval(
    engine: InferenceEngine,
    limit: int | None = None,
    batch_size: int = 1,
    max_new_tokens: int = 512,
    save_traces: bool = False,
    display: EvalDisplay | None = None,
) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in open(DATA_DIR / "tier2_humaneval.jsonl")]
    if limit:
        rows = rows[:limit]
    sys_msg = "You are an expert Python programmer. Complete the requested function accurately inside a ```python``` code block."

    passed = 0
    syntax_ok = 0
    total_gen_toks = 0
    total_lat = 0.0
    seen = 0
    traces: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    disp = display or EvalDisplay(quiet=True)
    with disp.track("HumanEval", len(rows)) as prog:
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            prompts = [
                engine.formatter.render(
                    [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": f"Complete the following Python function:\n\n```python\n{r['prompt']}\n```"},
                    ],
                    add_generation_prompt=True,
                )
                for r in chunk
            ]
            if isinstance(engine, MockOracleEngine):
                results = []
                for r, p in zip(chunk, prompts):
                    engine.set_oracle_task({**r, "_oracle_kind": "tier2_humaneval"})
                    results.append(engine.generate(p, max_new_tokens=max_new_tokens))
            else:
                results = engine.generate_batch(prompts, max_new_tokens=max_new_tokens)

            for r, res in zip(chunk, results):
                seen += 1
                total_gen_toks += res.generated_tokens
                total_lat += res.latency_sec
                code = extract_python_code(res.text)
                if f"def {r['entry_point']}" in code:
                    candidate = code
                else:
                    candidate = r["prompt"] + "\n" + code
                is_syntax_ok = False
                is_passed = False
                exec_out = ""
                try:
                    ast.parse(candidate)
                    is_syntax_ok = True
                    syntax_ok += 1
                except SyntaxError as e:
                    exec_out = f"SyntaxError: {e}"
                if is_syntax_ok:
                    script = f"{candidate}\n\n{r['test']}\n\ncheck({r['entry_point']})\n"
                    is_passed, exec_out = run_python_script(script, timeout=4.0)
                    if is_passed:
                        passed += 1
                if save_traces:
                    traces.append({
                        "task_id": r.get("task_id", f"HumanEval/{seen - 1}"),
                        "entry_point": r["entry_point"],
                        "prompt": r["prompt"],
                        "raw_output": res.text,
                        "extracted_code": candidate,
                        "syntax_valid": is_syntax_ok,
                        "passed": is_passed,
                        "exec_output": exec_out[:600],
                        "stop_reason": res.stop_reason,
                        "generated_tokens": res.generated_tokens,
                    })

            tps = total_gen_toks / max(1e-6, total_lat)
            prog.advance(
                len(chunk),
                metrics=(
                    f"pass@1 {fmt_pct(passed / seen)} ({passed}/{seen}) · "
                    f"syntax {fmt_pct(syntax_ok / seen)} · {tps:.0f} tok/s"
                ),
            )

    wall = time.perf_counter() - t0
    n = max(1, len(rows))
    out: dict[str, Any] = {
        "n": len(rows),
        "pass_at_1": round(passed / n, 4),
        "syntax_valid_rate": round(syntax_ok / n, 4),
        "passed": passed,
        "total_gen_tokens": total_gen_toks,
        "gen_tok_per_sec": round(total_gen_toks / max(1e-6, total_lat), 2),
        "wall_sec": round(wall, 2),
    }
    if save_traces:
        out["traces"] = traces
    return out


def _eval_mbpp(
    engine: InferenceEngine,
    limit: int | None = None,
    batch_size: int = 1,
    max_new_tokens: int = 512,
    save_traces: bool = False,
    display: EvalDisplay | None = None,
) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in open(DATA_DIR / "tier2_mbpp_sanitized.jsonl")]
    if limit:
        rows = rows[:limit]
    sys_msg = "You are an expert Python programmer. Write clean, correct Python code inside a ```python``` code block."

    passed = 0
    syntax_ok = 0
    total_gen_toks = 0
    total_lat = 0.0
    seen = 0
    traces: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    disp = display or EvalDisplay(quiet=True)
    with disp.track("MBPP-Sanitized", len(rows)) as prog:
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            prompts = []
            for r in chunk:
                sample_test = r["test_list"][0] if r["test_list"] else ""
                u = f"{r['prompt']}\n\nYour code should pass tests such as:\n```python\n{sample_test}\n```"
                prompts.append(
                    engine.formatter.render(
                        [{"role": "system", "content": sys_msg}, {"role": "user", "content": u}],
                        add_generation_prompt=True,
                    )
                )
            if isinstance(engine, MockOracleEngine):
                results = []
                for r, p in zip(chunk, prompts):
                    engine.set_oracle_task({**r, "_oracle_kind": "tier2_mbpp"})
                    results.append(engine.generate(p, max_new_tokens=max_new_tokens))
            else:
                results = engine.generate_batch(prompts, max_new_tokens=max_new_tokens)

            for r, res in zip(chunk, results):
                seen += 1
                total_gen_toks += res.generated_tokens
                total_lat += res.latency_sec
                code = extract_python_code(res.text)
                is_syntax_ok = False
                is_passed = False
                exec_out = ""
                try:
                    ast.parse(code)
                    is_syntax_ok = True
                    syntax_ok += 1
                except SyntaxError as e:
                    exec_out = f"SyntaxError: {e}"
                if is_syntax_ok:
                    imports = "\n".join(r.get("test_imports", []))
                    tests = "\n".join(r.get("test_list", []))
                    script = f"{imports}\n{code}\n\n{tests}\n"
                    is_passed, exec_out = run_python_script(script, timeout=4.0)
                    if is_passed:
                        passed += 1
                if save_traces:
                    traces.append({
                        "task_id": f"MBPP/{r.get('task_id', seen)}",
                        "prompt": r["prompt"],
                        "test_list": r.get("test_list", []),
                        "raw_output": res.text,
                        "extracted_code": code,
                        "syntax_valid": is_syntax_ok,
                        "passed": is_passed,
                        "exec_output": exec_out[:600],
                        "stop_reason": res.stop_reason,
                        "generated_tokens": res.generated_tokens,
                    })

            tps = total_gen_toks / max(1e-6, total_lat)
            prog.advance(
                len(chunk),
                metrics=(
                    f"pass@1 {fmt_pct(passed / seen)} ({passed}/{seen}) · "
                    f"syntax {fmt_pct(syntax_ok / seen)} · {tps:.0f} tok/s"
                ),
            )

    wall = time.perf_counter() - t0
    n = max(1, len(rows))
    out: dict[str, Any] = {
        "n": len(rows),
        "pass_at_1": round(passed / n, 4),
        "syntax_valid_rate": round(syntax_ok / n, 4),
        "passed": passed,
        "total_gen_tokens": total_gen_toks,
        "gen_tok_per_sec": round(total_gen_toks / max(1e-6, total_lat), 2),
        "wall_sec": round(wall, 2),
    }
    if save_traces:
        out["traces"] = traces
    return out


def eval_tier2(
    engine: InferenceEngine,
    limit: int | None = None,
    batch_size: int = 1,
    benchmarks: list[str] | None = None,
    save_traces: bool = False,
    display: EvalDisplay | None = None,
) -> dict[str, Any]:
    benches = benchmarks or ["humaneval", "mbpp"]
    out: dict[str, Any] = {}
    if "humaneval" in benches:
        out["humaneval"] = _eval_humaneval(
            engine, limit=limit, batch_size=batch_size, save_traces=save_traces, display=display
        )
    if "mbpp" in benches:
        out["mbpp_sanitized"] = _eval_mbpp(
            engine, limit=limit, batch_size=batch_size, save_traces=save_traces, display=display
        )
    return out


# ---------------------------------------------------------------------------
# Tier 3: Live Multi-Turn Coding Agent (MiniDebug-60)
# ---------------------------------------------------------------------------

def eval_tier3(
    engine: InferenceEngine,
    limit: int | None = None,
    batch_size: int = 1,
    max_turns: int = 6,
    max_new_tokens: int = 512,
    save_transcripts: bool = False,
    display: EvalDisplay | None = None,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> dict[str, Any]:
    tasks = json.loads(open(DATA_DIR / "tier3_minidebug_60.json").read())
    if limit:
        tasks = tasks[:limit]
    if num_shards > 1:
        tasks = tasks[shard_idx::num_shards]

    final_pass = 0
    first_edit_pass = 0
    single_n = single_pass = 0
    multi_n = multi_pass = 0
    tool_calls_total = 0
    tool_calls_valid = 0
    turns_sum = 0
    total_gen_toks = 0
    total_lat = 0.0
    seen = 0
    transcripts: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    eff_bs = 1 if isinstance(engine, MockOracleEngine) else max(1, batch_size)
    disp = display or EvalDisplay(quiet=True)
    with disp.track("MiniDebug-60", len(tasks)) as prog:
        for start in range(0, len(tasks), eff_bs):
            chunk = tasks[start : start + eff_bs]
            states: list[dict[str, Any]] = []
            with ExitStack() as stack:
                for task in chunk:
                    engine.reset_session(task["task_id"])
                    if isinstance(engine, MockOracleEngine):
                        engine.set_oracle_task({**task, "_oracle_kind": "tier3"})
                    sb = stack.enter_context(WorkspaceSandbox(task["files_init"]))
                    states.append({
                        "task": task,
                        "sb": sb,
                        "messages": [
                            {"role": "system", "content": task["system_prompt"]},
                            {"role": "user", "content": task["user_prompt"]},
                        ],
                        "active": True,
                        "end_reason": "max_turns",
                        "saw_first_edit": False,
                        "passed_after_first_edit": False,
                        "turns_used": 0,
                        "turn_stops": [],
                    })

                for turn in range(max_turns):
                    active_states = [st for st in states if st["active"]]
                    if not active_states:
                        break
                    prompts = [
                        engine.formatter.render(st["messages"], add_generation_prompt=True)
                        for st in active_states
                    ]
                    if len(active_states) == 1:
                        results = [
                            engine.generate(
                                prompts[0],
                                max_new_tokens=max_new_tokens,
                                stop=["</tool_call>"],
                            )
                        ]
                    else:
                        results = engine.generate_batch(
                            prompts,
                            max_new_tokens=max_new_tokens,
                            stop=["</tool_call>"],
                        )

                    for st, res in zip(active_states, results):
                        st["turns_used"] = turn + 1
                        total_gen_toks += res.generated_tokens
                        total_lat += res.latency_sec
                        st["turn_stops"].append(res.stop_reason)
                        st["messages"].append({
                            "role": "assistant",
                            "content": res.text,
                            "stop_reason": res.stop_reason,
                            "generated_tokens": res.generated_tokens,
                        })

                        if "<tool_call>" not in res.text:
                            st["active"] = False
                            st["end_reason"] = (
                                "truncated" if res.stop_reason == "length" else "agent_stop"
                            )
                            continue

                        calls, errs = parse_tool_calls(res.text)
                        if errs or not calls:
                            tool_calls_total += 1
                            err_msg = "; ".join(errs) if errs else "Empty tool call."
                            st["messages"].append({
                                "role": "user",
                                "content": format_tool_response("error", {"error": err_msg}),
                            })
                            continue

                        sb = st["sb"]
                        obs_parts = []
                        for call in calls:
                            tool_calls_total += 1
                            cname = call["name"]
                            cargs = call["arguments"]
                            result = sb.execute_tool(cname, cargs)
                            if "error" not in result:
                                tool_calls_valid += 1
                            obs_parts.append(format_tool_response(cname, result))

                            if cname == "write_file" and "error" not in result and not st["saw_first_edit"]:
                                st["saw_first_edit"] = True
                                chk = sb.run_tests()
                                st["passed_after_first_edit"] = (chk["exit_code"] == 0)

                        st["messages"].append({"role": "user", "content": "\n".join(obs_parts)})

                # Deterministic final grading via pytest for each task in the chunk
                for st in states:
                    task = st["task"]
                    final_chk = st["sb"].run_tests()
                    solved = (final_chk["exit_code"] == 0)

                    seen += 1
                    turns_sum += st["turns_used"]
                    if solved:
                        final_pass += 1
                    if st["passed_after_first_edit"]:
                        first_edit_pass += 1
                    if task["mode"] == "single_file":
                        single_n += 1
                        if solved:
                            single_pass += 1
                    else:
                        multi_n += 1
                        if solved:
                            multi_pass += 1

                    if save_transcripts:
                        transcripts.append({
                            "task_id": task["task_id"],
                            "mode": task["mode"],
                            "bug_kind": task["bug_kind"],
                            "buggy_file": task.get("buggy_file", ""),
                            "solved": solved,
                            "passed_after_first_edit": st["passed_after_first_edit"],
                            "turns_used": st["turns_used"],
                            "max_turns": max_turns,
                            "end_reason": st["end_reason"],
                            "had_truncation": ("length" in st["turn_stops"]),
                            "final_pytest": final_chk["output"][-500:],
                            "messages": st["messages"],
                        })

            tps = total_gen_toks / max(1e-6, total_lat)
            tool_rate = tool_calls_valid / max(1, tool_calls_total)
            prog.advance(
                len(chunk),
                metrics=(
                    f"pass {fmt_pct(final_pass / seen)} ({final_pass}/{seen}) · "
                    f"1st {fmt_pct(first_edit_pass / seen)} · "
                    f"tools {fmt_pct(tool_rate)} · {tps:.0f} tok/s"
                ),
            )

    wall = time.perf_counter() - t0
    n = max(1, len(tasks))
    out: dict[str, Any] = {
        "n": len(tasks),
        "final_pass_rate": round(final_pass / n, 4),
        "first_edit_pass_rate": round(first_edit_pass / n, 4),
        "self_repair_gain": round((final_pass - first_edit_pass) / n, 4),
        "single_file_pass_rate": round(single_pass / max(1, single_n), 4),
        "multi_file_pass_rate": round(multi_pass / max(1, multi_n), 4),
        "valid_tool_call_rate": round(tool_calls_valid / max(1, tool_calls_total), 4),
        "avg_turns": round(turns_sum / n, 2),
        "total_gen_tokens": total_gen_toks,
        "gen_tok_per_sec": round(total_gen_toks / max(1e-6, total_lat), 2),
        "wall_sec": round(wall, 2),
        "_counts": {
            "final_pass": final_pass, "first_edit_pass": first_edit_pass,
            "single_n": single_n, "single_pass": single_pass,
            "multi_n": multi_n, "multi_pass": multi_pass,
            "tool_calls_valid": tool_calls_valid, "tool_calls_total": tool_calls_total,
            "turns_sum": turns_sum, "total_lat": total_lat,
        },
    }
    if save_transcripts:
        out["transcripts"] = transcripts
    return out


def _save_report(report: dict[str, Any], out_path: str | None) -> None:
    if not out_path:
        return
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp_p, "w") as f:
        json.dump(report, f, indent=2)
    tmp_p.replace(out_p)


def main():
    ap = argparse.ArgumentParser(description="Run 3-Tier OLMoE Coding-Agent Evaluation Harness")
    ap.add_argument("--engine", default="hf", help="Engine: 'hf', 'mock_oracle', or 'custom:module:Class'")
    ap.add_argument("--model", default=None, help="HF model ID or local checkpoint directory")
    ap.add_argument("--tokenizer", default=None, help="Optional tokenizer override (defaults to --model)")
    ap.add_argument("--chat-style", default="auto", choices=["auto", "olmoe", "hf_template", "chatml"])
    ap.add_argument("--benchmarks", default=None, help="Comma-separated benchmarks: tool_calling,humaneval,mbpp,minidebug (default: all)")
    ap.add_argument("--tiers", default="1,2,3", help="Legacy alias for --benchmarks (1=tool_calling, 2=humaneval+mbpp, 3=minidebug)")
    ap.add_argument("--limit", type=int, default=None, help="Optional per-tier sample limit for quick smoke tests")
    ap.add_argument("--batch-size", type=int, default=1, help="Batch size for Tiers 1, 2, and 3")
    ap.add_argument("--max-turns", type=int, default=6, help="Max agent turns for Tier 3")
    ap.add_argument("--device", default="cuda", help="Device for HF engine (cuda/cpu)")
    ap.add_argument("--save-transcripts", action="store_true", help="Explicitly enable saving all Tier 1-3 traces (now enabled by default when --out is set)")
    ap.add_argument("--no-traces", action="store_true", help="Disable saving per-example Tier 1-3 traces into the JSON report")
    ap.add_argument("--out", default=None, help="Optional path to save JSON report")
    ap.add_argument("--html-out", default=None, help="Optional path to generate a self-contained HTML trace viewer (defaults to <out>.html when traces are saved)")
    ap.add_argument("--merge", action="store_true", help="Merge new tiers into existing --out JSON if present")
    ap.add_argument("--parallel", action="store_true", help="Run benchmarks in parallel across available GPUs (balances MiniDebug across 2 GPUs when 4 GPUs are available)")
    ap.add_argument("--t3-shard", default=None, help="Internal shard spec idx/num for parallel MiniDebug-60")
    ap.add_argument("--quiet", action="store_true", help="Suppress Rich progress bars and tables")
    args = ap.parse_args()

    save_traces = (not args.no_traces) and (args.save_transcripts or bool(args.out))
    if args.benchmarks:
        benches = [b.strip().lower() for b in args.benchmarks.split(",") if b.strip()]
        if "all" in benches:
            benches = ["tool_calling", "humaneval", "mbpp", "minidebug"]
    else:
        tier_set = {t.strip() for t in args.tiers.split(",") if t.strip()}
        benches = []
        if "1" in tier_set:
            benches.append("tool_calling")
        if "2" in tier_set:
            benches.extend(["humaneval", "mbpp"])
        if "3" in tier_set:
            benches.append("minidebug")
    label_map = {
        "tool_calling": "Tool Calling",
        "humaneval": "HumanEval",
        "mbpp": "MBPP-Sanitized",
        "minidebug": "MiniDebug-60",
    }
    display = EvalDisplay(quiet=args.quiet)
    display.print_header(
        model=args.model,
        engine=args.engine,
        tiers=[label_map.get(b, b) for b in benches],
        batch_size=args.batch_size,
        device=args.device,
        out_path=args.out,
        tokenizer=args.tokenizer,
    )

    if args.parallel and args.engine == "hf" and len(benches) > 1:
        import os as _os, subprocess as _sp, tempfile as _tf
        import torch as _torch
        vis = _os.environ.get("CUDA_VISIBLE_DEVICES", "")
        gpu_ids = [g.strip() for g in vis.split(",") if g.strip()] if vis else [str(i) for i in range(_torch.cuda.device_count())]
        if len(gpu_ids) > 1:
            # Build balanced per-GPU worker jobs (2-way shard MiniDebug-60 across GPUs when possible!)
            tmp_dir = Path(_tf.mkdtemp(prefix="cos568_eval_"))
            worker_specs = []  # list of (label, gpu, benchmarks_csv, t3_shard)
            if set(benches) == {"tool_calling", "humaneval", "mbpp", "minidebug"} and len(gpu_ids) >= 4:
                worker_specs = [
                    ("humaneval", gpu_ids[0], "humaneval", None),
                    ("mbpp", gpu_ids[1], "mbpp", None),
                    ("tool_md0", gpu_ids[2], "tool_calling,minidebug", "0/2"),
                    ("md1", gpu_ids[3], "minidebug", "1/2"),
                ]
            elif "minidebug" in benches and len(benches) == 1 and len(gpu_ids) >= 2:
                ns = min(len(gpu_ids), 4)
                worker_specs = [(f"md{i}", gpu_ids[i], "minidebug", f"{i}/{ns}") for i in range(ns)]
            else:
                for idx, b in enumerate(benches):
                    worker_specs.append((b, gpu_ids[idx % len(gpu_ids)], b, None))
            display.info(f"Running {len(worker_specs)} parallel eval workers across GPUs {[w[1] for w in worker_specs]}...")
            procs = []
            part_paths = []
            for label, gpu, b_csv, t3_sh in worker_specs:
                part_out = tmp_dir / f"{label}.json"
                part_paths.append((label, part_out))
                cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    "--engine", args.engine,
                    "--model", args.model,
                    "--chat-style", args.chat_style,
                    "--benchmarks", b_csv,
                    "--batch-size", str(args.batch_size),
                    "--max-turns", str(args.max_turns),
                    "--device", args.device,
                    "--out", str(part_out),
                ]
                if t3_sh:
                    cmd += ["--t3-shard", t3_sh]
                if args.tokenizer:
                    cmd += ["--tokenizer", args.tokenizer]
                if args.limit is not None:
                    cmd += ["--limit", str(args.limit)]
                if args.no_traces:
                    cmd.append("--no-traces")
                env = _os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = gpu
                procs.append((label, gpu, _sp.Popen(cmd, env=env)))
            failed = []
            for label, gpu, proc in procs:
                rc = proc.wait()
                if rc != 0:
                    failed.append((label, gpu, rc))
            if failed:
                raise RuntimeError(f"Parallel eval workers failed: {failed}")
            report: dict[str, Any] = {}
            if args.merge and args.out and Path(args.out).is_file():
                report = json.loads(Path(args.out).read_text())
            report["engine"] = args.engine
            report["model"] = args.model
            report["benchmarks"] = sorted(set(report.get("benchmarks", [])) | set(benches))
            t3_shards = []
            for label, p_out in part_paths:
                part = json.loads(p_out.read_text())
                if "tier1_tool_calling" in part:
                    report["tier1_tool_calling"] = part["tier1_tool_calling"]
                if "tier2_coding" in part:
                    t2 = report.get("tier2_coding", {})
                    t2.update(part["tier2_coding"])
                    report["tier2_coding"] = t2
                if "tier3_minidebug" in part:
                    t3_shards.append(part["tier3_minidebug"])
            if len(t3_shards) == 1:
                report["tier3_minidebug"] = t3_shards[0]
            elif len(t3_shards) > 1:
                tot_n = sum(sh["n"] for sh in t3_shards)
                c = lambda k: sum(sh.get("_counts", {}).get(k, 0) for sh in t3_shards)
                fp, f1 = c("final_pass"), c("first_edit_pass")
                sn, sp, mn, mp = c("single_n"), c("single_pass"), c("multi_n"), c("multi_pass")
                tv, tt, ts, tl = c("tool_calls_valid"), c("tool_calls_total"), c("turns_sum"), c("total_lat")
                gtok = sum(sh.get("total_gen_tokens", 0) for sh in t3_shards)
                merged_t3 = {
                    "n": tot_n,
                    "final_pass_rate": round(fp / max(1, tot_n), 4),
                    "first_edit_pass_rate": round(f1 / max(1, tot_n), 4),
                    "self_repair_gain": round((fp - f1) / max(1, tot_n), 4),
                    "single_file_pass_rate": round(sp / max(1, sn), 4),
                    "multi_file_pass_rate": round(mp / max(1, mn), 4),
                    "valid_tool_call_rate": round(tv / max(1, tt), 4),
                    "avg_turns": round(ts / max(1, tot_n), 2),
                    "total_gen_tokens": gtok,
                    "gen_tok_per_sec": round(gtok / max(1e-6, tl), 2),
                    "wall_sec": round(max(sh.get("wall_sec", 0.0) for sh in t3_shards), 2),
                }
                all_tr = []
                for sh in t3_shards:
                    all_tr.extend(sh.get("transcripts", []))
                if all_tr:
                    all_tr.sort(key=lambda x: x.get("task_id", ""))
                    merged_t3["transcripts"] = all_tr
                report["tier3_minidebug"] = merged_t3
            _save_report(report, args.out)
            display.print_scorecard(report, out_path=args.out)
            if save_traces and (args.html_out or args.out):
                try:
                    from trace_viewer import write_trace_viewer_html
                    html_p = Path(args.html_out) if args.html_out else Path(args.out).with_suffix(".html")
                    write_trace_viewer_html([Path(args.out)], html_p)
                    display.info(f"Generated interactive HTML trace viewer -> {html_p}")
                except Exception as exc:
                    display.info(f"(Skipping HTML viewer generation: {exc})")
            return

    display.info(f"Loading {args.engine} engine ({args.model or 'oracle'})...")
    kwargs = (
        {"device": args.device, "tokenizer_path": args.tokenizer, "chat_style": args.chat_style}
        if args.engine == "hf"
        else {}
    )
    engine = load_engine(args.engine, model_path=args.model, **kwargs)

    report: dict[str, Any] = {}
    if args.merge and args.out and Path(args.out).is_file():
        report = json.loads(Path(args.out).read_text())
    report["engine"] = args.engine
    report["model"] = args.model
    report["benchmarks"] = sorted(set(report.get("benchmarks", [])) | set(benches))
    if "tool_calling" in benches:
        report["tier1_tool_calling"] = eval_tier1(
            engine, limit=args.limit, batch_size=args.batch_size, save_traces=save_traces, display=display
        )
        _save_report(report, args.out)
    t2_benches = [b for b in ("humaneval", "mbpp") if b in benches]
    if t2_benches:
        existing_t2 = report.get("tier2_coding", {}) if isinstance(report.get("tier2_coding"), dict) else {}
        existing_t2.update(
            eval_tier2(
                engine,
                limit=args.limit,
                batch_size=args.batch_size,
                benchmarks=t2_benches,
                save_traces=save_traces,
                display=display,
            )
        )
        report["tier2_coding"] = existing_t2
        _save_report(report, args.out)
    if "minidebug" in benches:
        s_idx, n_sh = (0, 1)
        if args.t3_shard:
            s_idx, n_sh = (int(x) for x in args.t3_shard.split("/"))
        report["tier3_minidebug"] = eval_tier3(
            engine,
            limit=args.limit,
            batch_size=args.batch_size,
            max_turns=args.max_turns,
            save_transcripts=save_traces,
            display=display,
            shard_idx=s_idx,
            num_shards=n_sh,
        )
        _save_report(report, args.out)

    display.print_scorecard(report, out_path=args.out)
    if save_traces and (args.html_out or args.out):
        try:
            from trace_viewer import write_trace_viewer_html

            html_p = Path(args.html_out) if args.html_out else Path(args.out).with_suffix(".html")
            write_trace_viewer_html([Path(args.out)], html_p)
            display.info(f"Generated interactive HTML trace viewer -> {html_p}")
        except Exception as exc:
            display.info(f"(Skipping HTML viewer generation: {exc})")


if __name__ == "__main__":
    main()
