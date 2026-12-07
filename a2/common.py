"""Shared helpers for Assignment 2 scripts."""
import csv
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "a1"))

RESULTS = ROOT / "results" / "a2"
REPORTS = ROOT / "reports" / "a2"


def default_eval_dir() -> Path:
    candidates = [
        os.environ.get("COS568_EVAL_DIR"),
        os.path.join(os.environ["COS568_ROOT"], "shared", "eval")
        if os.environ.get("COS568_ROOT") else None,
        "/u/as1669/cos568_data/eval",
    ]
    for c in candidates:
        if c and Path(c).is_dir() and (Path(c) / "tier3_minidebug_60.json").exists():
            return Path(c)
    raise FileNotFoundError(
        "COS568 eval benchmarks not found; set COS568_EVAL_DIR or check $COS568_ROOT/shared/eval"
    )


def write_csv(name: str, rows: list[dict], append: bool = False) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    exists = path.exists() and path.stat().st_size > 0
    mode = "a" if (append and exists) else "w"
    with path.open(mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if mode == "w":
            w.writeheader()
        w.writerows(rows)
    return path


def save_plot(fig, name: str) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")
    return path
