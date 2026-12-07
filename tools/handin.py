"""`make handin`, `make submit-speed`, and `make leaderboard-status`.

You may hand in as often as you like. The staff grade your last hand-in
before the deadline, by running the public and hidden tests on it.

Optional A2 Live Step-Speed Leaderboard:
  make submit-speed [NAME="my-run"] [HANDLE="nick"] [PRIVATE=1]
      package code + a2/challenge_speed.sh into your leaderboard queue;
      set PRIVATE=1 (or HIDDEN=1) to have staff run and return your verified
      metrics without displaying the submission on the public leaderboard.
  make leaderboard-status
      show whether your latest submission is queued or verified, its log, and
      a compact summary of your previous named runs.
"""
import getpass
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Per assignment: the files the staff grade, and the generated files that must come along.
GRADED = {
    "1": ["core/prof.py", "models/olmoe/model.py", "core/train.py", "a1/roofline.py", "a1/answers.md"],
    "2": ["core/data.py", "core/train.py", "models/olmoe/model.py", "core/offload.py", "core/dist.py", "core/ep.py", "a2/answers.md"],
}
REQUIRED = {
    "1": [f"results/a1/{f}" for f in (
              "gemm.csv", "roofline.png", "gemm_sustained.csv", "ops.csv", "ops.png", "regimes.csv",
              "fwd_small_ranges.csv", "fwd_large_ranges.csv", "fwd_small_naive_ranges.csv",
              "stages.csv", "train_ranges.csv", "train_naive_ranges.csv",
              "routing.csv", "routing.png")]
         + [f"reports/a1/{f}" for f in (
              "fwd_small.nsys-rep", "fwd_large.nsys-rep", "fwd_small_naive.nsys-rep",
              "train.nsys-rep", "train_naive.nsys-rep", "train.pickle")],
    "2": [f"results/a2/{f}" for f in (
              "packing.csv", "recompute.csv", "offload.csv", "ddp_vs_zero1.csv",
              "moe_dp_vs_ep.csv", "moe_dp_vs_ep.png", "scaling.csv", "ep_imbalance.csv", "scaling.png",
              "finetune_summary.json", "eval_sft.json")]
         + [f"reports/a2/{f}" for f in ("offload.nsys-rep", "dp_zero1.nsys-rep", "ep4.nsys-rep")],
}
EXTRA = {
    "1": ["results/a1/*.csv", "results/a1/*.png", "reports/a1/*.nsys-rep", "reports/a1/*.pickle"],
    "2": ["results/a2/*.csv", "results/a2/*.png", "results/a2/*.json", "results/a2/*.jsonl", "reports/a2/*.nsys-rep", "a2/challenge_speed.sh", "a2/challenge.sh", "a2/challenge/**/*"],
}
SPEED_EXTRA = ["core/**/*.py", "models/**/*.py", "a2/**/*.py", "a2/**/*.sh", "a2/challenge/**/*", "a2/answers.md", "setup/**/*"]
MAX_MB = 500


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def _course_home() -> Path:
    home = Path(os.environ.get("COS568_HOME", ""))
    if not home.is_dir():
        sys.exit(f"Your course directory {home} does not exist. Tell the course staff.")
    return home


def _read_handle() -> str:
    env_h = os.environ.get("HANDLE", "").strip()
    if env_h:
        return env_h[:32]
    ans_p = ROOT / "a2" / "answers.md"
    if ans_p.is_file():
        m = re.search(r"^[ \t]*Leaderboard Handle[^:\r\n]*:[ \t]*([^\r\n]+)$", ans_p.read_text(errors="ignore"), re.M | re.I)
        if m:
            raw = m.group(1).strip()
            if raw and not raw.startswith("_("):
                return raw[:32]
    return ""


def _is_truthy(val: str) -> bool:
    return val.strip().lower() in ("1", "true", "yes", "y", "on")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def problems(a: str) -> list[str]:
    """What is still missing from assignment `a`: files, and unanswered questions."""
    found = [f"missing {f}" for f in GRADED[a] + REQUIRED[a] if not (ROOT / f).exists()]
    answers = ROOT / f"a{a}" / "answers.md"
    if answers.exists():
        blank = answers.read_text().count("_(your answer)_")
        if blank:
            found.append(f"a{a}/answers.md: {blank} answer(s) still say _(your answer)_")
    return found


def handin(a: str):
    found = problems(a)
    if found:
        print("Not complete yet:\n  " + "\n  ".join(found))
        if os.environ.get("FORCE") != "1" and input("Hand in anyway? [y/N] ").strip().lower() != "y":
            sys.exit(1)

    files = {Path(f) for f in _git("ls-files").split() if (ROOT / f).is_file()}
    for pattern in EXTRA[a]:
        files |= {p.relative_to(ROOT) for p in ROOT.glob(pattern) if p.is_file()}
    files |= {Path(f) for f in GRADED[a] if (ROOT / f).exists()}

    home = _course_home()
    dest = home / "handin" / f"a{a}"
    dest.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = dest / f"{stamp}.tar.gz"
    info = ROOT / "HANDIN_INFO"
    info.write_text(f"user: {getpass.getuser()}\ntime: {stamp}\ncommit: {_git('rev-parse', 'HEAD') or 'none'}\n"
                    f"uncommitted changes: {'yes' if _git('status', '--porcelain', '--untracked-files=no') else 'no'}\n")
    try:
        with tarfile.open(out, "w:gz") as tar:
            tar.add(info, arcname=info.name)
            for f in sorted(files):
                tar.add(ROOT / f, arcname=str(f))
    finally:
        info.unlink()
    latest = dest / "latest"
    latest.unlink(missing_ok=True)
    latest.symlink_to(out.name)

    mb = out.stat().st_size / 2**20
    print(f"Handed in {len(files)} files ({mb:.1f} MB) as {out}")
    if mb > MAX_MB:
        print(f"That is large (over {MAX_MB} MB). Record shorter profiles (--steps 1) and hand in again.")
    print("You can hand in again at any time; the last hand-in before the deadline is graded.")


def submit_speed():
    """Submit a named (and optionally private/hidden) bundle to the A2 Live Step-Speed Leaderboard."""
    script = ROOT / "a2" / "challenge_speed.sh"
    if not script.is_file():
        sys.exit("Missing a2/challenge_speed.sh.")

    # Package code only (no large results/ or reports/) so the queue tarball stays tiny.
    files = {Path(f) for f in _git("ls-files").split()
             if (ROOT / f).is_file() and not f.startswith(("results/", "reports/"))}
    for pattern in SPEED_EXTRA:
        files |= {p.relative_to(ROOT) for p in ROOT.glob(pattern)
                  if p.is_file() and "__pycache__" not in p.parts}

    home = _course_home()
    dest = home / "leaderboard" / "a2" / "speed"
    dest.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    handle = _read_handle()
    raw_name = os.environ.get("NAME", "").strip()
    sub_name = re.sub(r"[^A-Za-z0-9._ -]+", "", raw_name)[:40].strip() or f"run-{stamp}"
    hidden = _is_truthy(os.environ.get("PRIVATE", "")) or _is_truthy(os.environ.get("HIDDEN", ""))
    if handle.lower() in ("opt-out", "optout", "hidden", "private"):
        hidden = True

    slug = re.sub(r"[^a-z0-9]+", "-", sub_name.lower()).strip("-")[:24] or "sub"
    out = dest / f"{stamp}_{slug}.tar.gz"
    info = ROOT / "SUBMIT_INFO"
    info.write_text(
        f"user: {getpass.getuser()}\n"
        f"time: {stamp}\n"
        f"name: {sub_name}\n"
        f"handle: {handle or '(anonymous)'}\n"
        f"hidden: {'true' if hidden else 'false'}\n"
        f"commit: {_git('rev-parse', 'HEAD') or 'none'}\n"
    )
    try:
        with tarfile.open(out, "w:gz") as tar:
            tar.add(info, arcname=info.name)
            for f in sorted(files):
                tar.add(ROOT / f, arcname=str(f))
    finally:
        info.unlink()

    sha = _sha256(out)
    latest = dest / "latest"
    latest.unlink(missing_ok=True)
    latest.symlink_to(out.name)
    meta = {
        "user": getpass.getuser(),
        "time": stamp,
        "name": sub_name,
        "handle": handle,
        "hidden": hidden,
        "archive": out.name,
        "sha256": sha,
    }
    (dest / "latest_submitted.json").write_text(json.dumps(meta, indent=2) + "\n")

    kb = out.stat().st_size / 1024
    vis = "HIDDEN (staff runs & returns results to you only; not shown on public leaderboard)" if hidden else "PUBLIC (shown on live leaderboard)"
    print(f"Submitted {len(files)} files ({kb:.1f} KB) to A2 Live Step-Speed Leaderboard:")
    print(f"  Submission : {sub_name}")
    print(f"  Visibility : {vis}")
    print(f"  Handle     : {handle or '(anonymous — set HANDLE=... or Leaderboard Handle in a2/answers.md)'}")
    print(f"  Archive    : {out}")
    print(f"  SHA-256    : {sha[:12]}")
    print("Course staff's automated 4x L40 runner will pick up your entry on its next sweep")
    print("and write your verified result + log back to your course directory.")
    print("Check status anytime with:  make leaderboard-status")


def leaderboard_status():
    """Show the student's current A2 leaderboard queue status, verified result, and run history."""
    home = _course_home()
    sdir = home / "leaderboard" / "a2" / "speed"
    sub_p = sdir / "latest_submitted.json"
    res_json_p = sdir / "latest_result.json"
    res_txt_p = sdir / "latest_result.txt"
    hist_p = sdir / "history.jsonl"

    print("=== A2 Optional Track 1: Live Step-Speed Leaderboard ===")
    if not sub_p.is_file() and not res_txt_p.is_file():
        print("No submission found yet.")
        print('Submit with:  make submit-speed NAME="my-run"           (public)')
        print('          or: make submit-speed NAME="my-run" PRIVATE=1 (hidden from public board)')
    else:
        sub = json.loads(sub_p.read_text()) if sub_p.is_file() else {}
        res = json.loads(res_json_p.read_text()) if res_json_p.is_file() else {}
        if sub and sub.get("sha256") != res.get("sub_sha256"):
            vis = "HIDDEN" if sub.get("hidden") else "PUBLIC"
            print(f"Status     : QUEUED ({vis}, submitted {sub.get('time')}, sha={sub.get('sha256', '')[:12]})")
            print(f"Submission : {sub.get('name', '(unnamed)')}")
            print("             Waiting for the next staff 4x L40 runner sweep.")
            if res_txt_p.is_file():
                print("\n--- Previous Verified Result ---")
                print(res_txt_p.read_text().rstrip())
        elif res_txt_p.is_file():
            print(res_txt_p.read_text().rstrip())
        else:
            print("Status     : QUEUED (waiting for staff runner).")

    if hist_p.is_file():
        rows = [json.loads(line) for line in hist_p.read_text().splitlines() if line.strip()]
        if len(rows) > 1:
            print("\n--- Your Recent Submissions ---")
            print(f"{'Time':18s} {'Name':20s} {'Vis':7s} {'Status':8s} {'tok/s':>10s} {'TF/s/g':>7s} {'Step':>6s} {'GPU':>7s} {'Host':>7s}")
            for r in rows[-10:]:
                vis = "hidden" if r.get("hidden") else "public"
                tps = f"{r['tok_per_s']:,.0f}" if r.get("tok_per_s") else "—"
                tf = f"{r['tflops_per_gpu']:.1f}" if r.get("tflops_per_gpu") else "—"
                st = f"{r['step_s']:.2f}s" if r.get("step_s") else "—"
                vr = f"{r['peak_gib']:.1f}G" if r.get("peak_gib") else "—"
                hr = f"{r['peak_host_gib']:.1f}G" if r.get("peak_host_gib") else "—"
                print(f"{str(r.get('verified_at', ''))[:18]:18s} {str(r.get('sub_name', ''))[:20]:20s} {vis:7s} {str(r.get('status', ''))[:8]:8s} {tps:>10s} {tf:>7s} {st:>6s} {vr:>7s} {hr:>7s}")

    chk_dir = home / "leaderboard" / "a2" / "challenge_check"
    chk_sub_p = chk_dir / "latest_submitted.json"
    chk_res_j = chk_dir / "latest_result.json"
    chk_res_t = chk_dir / "latest_result.txt"
    if chk_sub_p.is_file() or chk_res_t.is_file():
        print("\n=== A2 Optional Track 2: Pre-Deadline Admission Check ===")
        chk_sub = json.loads(chk_sub_p.read_text()) if chk_sub_p.is_file() else {}
        chk_res = json.loads(chk_res_j.read_text()) if chk_res_j.is_file() else {}
        if chk_sub and chk_sub.get("sha256") != chk_res.get("sub_sha256"):
            print(f"Status  : QUEUED (submitted {chk_sub.get('time')}, sha={chk_sub.get('sha256', '')[:12]})")
            print("          Waiting for the next staff 4x L40 runner sweep.")
            if chk_res_t.is_file():
                print("\n--- Previous Admission Check Result ---")
                print(chk_res_t.read_text().rstrip())
        elif chk_res_t.is_file():
            print(chk_res_t.read_text().rstrip())

    c_txt = home / "leaderboard" / "a2" / "challenge" / "latest_result.txt"
    if c_txt.is_file():
        print("\n=== A2 Optional Track 2: 20-Minute Coding-Agent Challenge (Final) ===")
        print(c_txt.read_text().rstrip())


def check_challenge():
    """Submit a lightweight bundle to the Track 2 pre-deadline admission check queue.

    Staff runs `CHALLENGE_SMOKE=1 bash a2/challenge.sh <tmp_ckpt_dir>` on a clean
    4x L40 node, verifies the exported HF checkpoint loads & generates in transformers,
    and writes PASS/FAIL + log back to your course directory (`make leaderboard-status`).
    """
    script = ROOT / "a2" / "challenge.sh"
    if not script.is_file():
        sys.exit("Missing a2/challenge.sh.")

    files = {Path(f) for f in _git("ls-files").split()
             if (ROOT / f).is_file() and not f.startswith(("results/", "reports/"))}
    for pattern in SPEED_EXTRA:
        files |= {p.relative_to(ROOT) for p in ROOT.glob(pattern)
                  if p.is_file() and "__pycache__" not in p.parts}

    home = _course_home()
    dest = home / "leaderboard" / "a2" / "challenge_check"
    dest.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = dest / f"{stamp}_admission.tar.gz"
    info = ROOT / "SUBMIT_INFO"
    info.write_text(
        f"user: {getpass.getuser()}\n"
        f"time: {stamp}\n"
        f"name: admission-check\n"
        f"commit: {_git('rev-parse', 'HEAD') or 'none'}\n"
    )
    try:
        with tarfile.open(out, "w:gz") as tar:
            tar.add(info, arcname=info.name)
            for f in sorted(files):
                tar.add(ROOT / f, arcname=str(f))
    finally:
        info.unlink()

    sha = _sha256(out)
    latest = dest / "latest"
    latest.unlink(missing_ok=True)
    latest.symlink_to(out.name)
    meta = {"user": getpass.getuser(), "time": stamp, "archive": out.name, "sha256": sha}
    (dest / "latest_submitted.json").write_text(json.dumps(meta, indent=2) + "\n")

    kb = out.stat().st_size / 1024
    print(f"Submitted {len(files)} files ({kb:.1f} KB) for Track 2 Pre-Deadline Admission Check:")
    print(f"  Archive : {out}")
    print(f"  SHA-256 : {sha[:12]}")
    print("Course staff's automated 4x L40 runner will execute `CHALLENGE_SMOKE=1 bash a2/challenge.sh`,")
    print("verify your exported HuggingFace checkpoint loads & generates, and write PASS/FAIL back.")
    print("Check status anytime with:  make leaderboard-status")


def main(cmd: str):
    if cmd == "submit-speed":
        submit_speed()
    elif cmd == "check-challenge":
        check_challenge()
    elif cmd == "leaderboard-status":
        leaderboard_status()
    else:
        handin(cmd)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "1")
