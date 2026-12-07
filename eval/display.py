#!/usr/bin/env python3
"""Human-friendly Rich progress display & scorecard tables for the 3-tier eval harness.

Can also be invoked directly to compare saved JSON evaluation reports side by side:
  python eval/display.py eval/results_step0_base.json eval/results_step0_instruct.json
"""

from __future__ import annotations

import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

try:
    from rich import box
    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        SpinnerColumn,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )
    from rich.table import Table

    _HAS_RICH = True
except ImportError:
    _HAS_RICH = False


def fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.1f}%"


def fmt_sec(sec: float | None) -> str:
    if sec is None:
        return "—"
    if sec < 60:
        return f"{sec:.1f}s"
    m, s = divmod(int(round(sec)), 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s"


def _pct_styled(val: float | None) -> str:
    if val is None:
        return "[dim]—[/dim]"
    s = f"{val * 100:.1f}%"
    if val >= 0.60:
        return f"[bold green]{s}[/bold green]"
    if val >= 0.25:
        return f"[bold yellow]{s}[/bold yellow]"
    return f"[bold red]{s}[/bold red]"


class ProgressTracker:
    """Handle yielded by EvalDisplay.track() to update progress & live metrics."""

    def __init__(
        self,
        label: str,
        total: int,
        progress: Any = None,
        task_id: Any = None,
        plain: bool = False,
        quiet: bool = False,
    ):
        self.label = label
        self.total = max(1, total)
        self._progress = progress
        self._task_id = task_id
        self._plain = plain
        self._quiet = quiet
        self._done = 0
        self._t0 = time.perf_counter()
        self._last_print = 0.0

    def advance(self, n: int = 1, metrics: str = "") -> None:
        self._done += n
        if self._quiet:
            return
        if self._progress is not None and self._task_id is not None:
            self._progress.update(self._task_id, advance=n, metrics=metrics)
        elif self._plain:
            now = time.perf_counter()
            if self._done >= self.total or (now - self._last_print) >= 2.0:
                self._last_print = now
                pct = 100.0 * self._done / self.total
                el = fmt_sec(now - self._t0)
                print(
                    f"  [{self.label}] {self._done:>3}/{self.total:<3} ({pct:5.1f}%) | {metrics} | {el}",
                    flush=True,
                )


class EvalDisplay:
    """Clean Rich TTY progress bars & scorecard renderer with plain-text fallback."""

    def __init__(self, quiet: bool = False, force_rich: bool = False):
        self.quiet = quiet
        self.use_rich = _HAS_RICH and not quiet and (force_rich or sys.stdout.isatty())
        self.console = Console() if (_HAS_RICH and not quiet) else None

    def print_header(
        self,
        model: str | None,
        engine: str,
        tiers: list[str],
        batch_size: int,
        device: str,
        out_path: str | None = None,
        tokenizer: str | None = None,
    ) -> None:
        if self.quiet:
            return
        model_label = model or "(none)"
        tiers_label = ", ".join(tiers)
        if self.console is not None:
            grid = Table.grid(padding=(0, 2))
            grid.add_column(style="bold cyan", justify="right")
            grid.add_column(style="white")
            grid.add_row("Model:", f"[bold]{model_label}[/bold]")
            if tokenizer and tokenizer != model:
                grid.add_row("Tokenizer:", tokenizer)
            grid.add_row("Engine:", f"{engine}  [dim](device={device}, batch_size={batch_size})[/dim]")
            grid.add_row("Benchmarks:", tiers_label)
            if out_path:
                grid.add_row("Output JSON:", str(out_path))
            self.console.print()
            self.console.print(
                Panel(
                    grid,
                    title="[bold bright_white]OLMoE Coding-Agent Evaluation[/bold bright_white]",
                    border_style="bright_blue",
                    box=box.ROUNDED,
                    expand=False,
                    padding=(0, 2),
                )
            )
        else:
            print(f"\n=== OLMoE Coding-Agent Evaluation: {model_label} ===", flush=True)
            print(f"Engine: {engine} | Device: {device} | Batch: {batch_size} | Tiers: {tiers_label}", flush=True)
            if out_path:
                print(f"Output: {out_path}", flush=True)

    def info(self, message: str) -> None:
        if self.quiet:
            return
        if self.console is not None:
            self.console.print(f"[dim]▸ {message}[/dim]")
        else:
            print(f"[Eval] {message}", flush=True)

    @contextmanager
    def track(self, label: str, total: int) -> Iterator[ProgressTracker]:
        if self.quiet:
            yield ProgressTracker(label, total, quiet=True)
            return
        if self.use_rich and self.console is not None:
            progress = Progress(
                SpinnerColumn(style="cyan"),
                TextColumn("[bold cyan]{task.description:<24}"),
                BarColumn(bar_width=24, complete_style="bright_green", finished_style="green"),
                MofNCompleteColumn(),
                TaskProgressColumn(),
                TextColumn("•"),
                TimeElapsedColumn(),
                TextColumn("[dim]ETA[/dim]"),
                TimeRemainingColumn(),
                TextColumn("• [white]{task.fields[metrics]}[/white]"),
                console=self.console,
                transient=False,
                refresh_per_second=6,
            )
            with progress:
                tid = progress.add_task(label, total=total, metrics="[dim]starting...[/dim]")
                yield ProgressTracker(label, total, progress=progress, task_id=tid)
        else:
            print(f"\n▸ {label} (n={total})", flush=True)
            yield ProgressTracker(label, total, plain=True)

    def print_tier_done(self, label: str, summary: str) -> None:
        if self.quiet:
            return
        if self.console is not None:
            self.console.print(f"  [bold green]✓[/bold green] [bold]{label}[/bold]: {summary}")
        else:
            print(f"  ✓ {label}: {summary}", flush=True)

    def print_scorecard(self, report: dict[str, Any], out_path: str | None = None) -> None:
        if self.quiet:
            return
        model = report.get("model") or report.get("engine")
        if self.console is not None:
            tbl = Table(
                title=f"[bold]Scorecard — {model}[/bold]",
                box=box.ROUNDED,
                header_style="bold bright_white",
                border_style="blue",
                show_lines=False,
                padding=(0, 1),
            )
            tbl.add_column("Benchmark", style="bold cyan", no_wrap=True)
            tbl.add_column("N", justify="right", no_wrap=True)
            tbl.add_column("Primary Metric", justify="right", no_wrap=True)
            tbl.add_column("Details", style="white")
            tbl.add_column("Throughput", justify="right", style="magenta", no_wrap=True)
            tbl.add_column("Wall Time", justify="right", style="dim", no_wrap=True)

            total_wall = 0.0
            if "tier1_tool_calling" in report:
                t1 = report["tier1_tool_calling"]
                total_wall += float(t1.get("wall_sec", 0))
                tbl.add_row(
                    "Tool Calling",
                    str(t1["n"]),
                    f"exact {_pct_styled(t1['exact_match_acc'])}",
                    (
                        f"name {fmt_pct(t1['tool_name_acc'])} · "
                        f"json {fmt_pct(t1['valid_json_rate'])} · "
                        f"stop {fmt_pct(t1['clean_stop_rate'])}"
                    ),
                    f"{t1['gen_tok_per_sec']:.1f} tok/s",
                    fmt_sec(t1["wall_sec"]),
                )

            if "tier2_coding" in report:
                t2 = report["tier2_coding"]
                if "humaneval" in t2:
                    he = t2["humaneval"]
                    total_wall += float(he.get("wall_sec", 0))
                    tbl.add_row(
                        "HumanEval",
                        str(he["n"]),
                        f"pass@1 {_pct_styled(he['pass_at_1'])}",
                        f"{he['passed']}/{he['n']} passed · syntax {fmt_pct(he['syntax_valid_rate'])}",
                        f"{he['gen_tok_per_sec']:.1f} tok/s",
                        fmt_sec(he["wall_sec"]),
                    )
                if "mbpp_sanitized" in t2:
                    mb = t2["mbpp_sanitized"]
                    total_wall += float(mb.get("wall_sec", 0))
                    tbl.add_row(
                        "MBPP-Sanitized",
                        str(mb["n"]),
                        f"pass@1 {_pct_styled(mb['pass_at_1'])}",
                        f"{mb['passed']}/{mb['n']} passed · syntax {fmt_pct(mb['syntax_valid_rate'])}",
                        f"{mb['gen_tok_per_sec']:.1f} tok/s",
                        fmt_sec(mb["wall_sec"]),
                    )

            if "tier3_minidebug" in report:
                t3 = report["tier3_minidebug"]
                total_wall += float(t3.get("wall_sec", 0))
                gain = t3["self_repair_gain"]
                gain_str = f"+{gain * 100:.1f}%" if gain >= 0 else f"{gain * 100:.1f}%"
                tbl.add_row(
                    "MiniDebug-60",
                    str(t3["n"]),
                    f"pass {_pct_styled(t3['final_pass_rate'])}",
                    (
                        f"1st-edit {fmt_pct(t3['first_edit_pass_rate'])} (repair {gain_str}) · "
                        f"1f {fmt_pct(t3['single_file_pass_rate'])} / mf {fmt_pct(t3['multi_file_pass_rate'])} · "
                        f"tools {fmt_pct(t3['valid_tool_call_rate'])} · {t3['avg_turns']:.1f}t"
                    ),
                    f"{t3['gen_tok_per_sec']:.1f} tok/s",
                    fmt_sec(t3["wall_sec"]),
                )

            self.console.print()
            self.console.print(tbl)
            footer = f"[dim]Total eval time: {fmt_sec(total_wall)}[/dim]"
            if out_path:
                footer += f"  •  [green]Saved report -> {out_path}[/green]"
            self.console.print(footer)
            self.console.print()
        else:
            print(f"\n=== Scorecard — {model} ===", flush=True)
            def _strip(obj):
                if isinstance(obj, dict):
                    return {kk: _strip(vv) for kk, vv in obj.items() if kk not in ("transcripts", "traces")}
                return obj
            for k in ("tier1_tool_calling", "tier2_coding", "tier3_minidebug"):
                if k in report:
                    print(f"  {k}: {json.dumps(_strip(report[k]))}", flush=True)
            if out_path:
                print(f"Saved report -> {out_path}\n", flush=True)


def print_comparison(paths: list[str]) -> None:
    """Render a side-by-side comparison table across multiple eval JSON reports."""
    reports: list[tuple[str, dict[str, Any]]] = []
    for p in paths:
        data = json.loads(Path(p).read_text())
        label = Path(p).stem.replace("results_", "")
        reports.append((label, data))

    metrics = [
        ("Tool Calling · Valid JSON", lambda r: r.get("tier1_tool_calling", {}).get("valid_json_rate")),
        ("Tool Calling · Tool Name", lambda r: r.get("tier1_tool_calling", {}).get("tool_name_acc")),
        ("Tool Calling · Exact Match", lambda r: r.get("tier1_tool_calling", {}).get("exact_match_acc")),
        ("Tool Calling · Clean Stop", lambda r: r.get("tier1_tool_calling", {}).get("clean_stop_rate")),
        ("HumanEval · pass@1", lambda r: r.get("tier2_coding", {}).get("humaneval", {}).get("pass_at_1")),
        ("MBPP · pass@1", lambda r: r.get("tier2_coding", {}).get("mbpp_sanitized", {}).get("pass_at_1")),
        ("MiniDebug-60 · Final Pass", lambda r: r.get("tier3_minidebug", {}).get("final_pass_rate")),
        ("MiniDebug-60 · 1st-Edit", lambda r: r.get("tier3_minidebug", {}).get("first_edit_pass_rate")),
        ("MiniDebug-60 · Self-Repair", lambda r: r.get("tier3_minidebug", {}).get("self_repair_gain")),
        ("MiniDebug-60 · Single-File", lambda r: r.get("tier3_minidebug", {}).get("single_file_pass_rate")),
        ("MiniDebug-60 · Multi-File", lambda r: r.get("tier3_minidebug", {}).get("multi_file_pass_rate")),
        ("MiniDebug-60 · Valid Tools", lambda r: r.get("tier3_minidebug", {}).get("valid_tool_call_rate")),
    ]

    if _HAS_RICH:
        console = Console()
        tbl = Table(title="[bold]Evaluation Comparison[/bold]", box=box.ROUNDED, border_style="blue")
        tbl.add_column("Metric", style="bold cyan")
        for label, _ in reports:
            tbl.add_column(label, justify="right")
        for mname, fn in metrics:
            tbl.add_row(mname, *[fmt_pct(fn(r)) for _, r in reports])
        console.print(tbl)
    else:
        hdr = f"{'Metric':<24}" + "".join(f"{l:>16}" for l, _ in reports)
        print(hdr)
        print("-" * len(hdr))
        for mname, fn in metrics:
            print(f"{mname:<24}" + "".join(f"{fmt_pct(fn(r)):>16}" for _, r in reports))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python eval/display.py <report1.json> [report2.json ...]")
        sys.exit(1)
    print_comparison(sys.argv[1:])
