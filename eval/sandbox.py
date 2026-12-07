"""Isolated temporary workspace sandbox for Tier 2 & Tier 3 evaluations.

Implements the exact 3 coding-agent tools:
  - read_file(path)
  - write_file(path, content)
  - run_tests()
plus safe subprocess Python execution for HumanEval / MBPP.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

PYTHON_BIN = sys.executable


class WorkspaceSandbox:
    """Temporary directory sandbox restricting all file reads/writes inside root."""

    def __init__(self, files_init: dict[str, str], pytest_timeout: float = 10.0):
        self._files_init = dict(files_init)
        self._pytest_timeout = pytest_timeout
        self._tmpdir_obj: tempfile.TemporaryDirectory | None = None
        self.root: Path | None = None

    def __enter__(self) -> "WorkspaceSandbox":
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="coding_agent_eval_")
        self.root = Path(self._tmpdir_obj.name).resolve()
        for rel, content in self._files_init.items():
            p = self._safe_path(rel)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._tmpdir_obj is not None:
            self._tmpdir_obj.cleanup()
            self._tmpdir_obj = None
            self.root = None

    def _safe_path(self, rel_path: str) -> Path:
        assert self.root is not None, "Sandbox not entered"
        rel_clean = rel_path.lstrip("/")
        candidate = (self.root / rel_clean).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise ValueError(f"Path escapes sandbox: {rel_path!r}")
        return candidate

    def read_file(self, path: str) -> dict[str, Any]:
        try:
            p = self._safe_path(path)
            if not p.is_file():
                files = sorted(str(x.relative_to(self.root)) for x in self.root.rglob("*.py"))
                return {"error": f"File not found: {path}. Available files: {files}"}
            lines = p.read_text(encoding="utf-8").splitlines()
            numbered = "\n".join(f"{i+1:4d} | {ln}" for i, ln in enumerate(lines))
            if len(numbered) > 6000:
                numbered = numbered[:6000] + "\n... (file truncated)"
            return {"path": path, "content": numbered}
        except Exception as e:
            return {"error": str(e)}

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        try:
            p = self._safe_path(path)
            # Prevent agent from cheating by overwriting the test file!
            if p.name.startswith("test_") or p.name.endswith("_test.py"):
                return {"error": f"Refused to modify test file {path!r}. Fix the implementation file instead."}
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return {"path": path, "status": "ok"}
        except Exception as e:
            return {"error": str(e)}

    def run_tests(self) -> dict[str, Any]:
        assert self.root is not None
        try:
            proc = subprocess.run(
                [
                    PYTHON_BIN, "-B", "-m", "pytest", "-q", "--tb=short", "--no-header",
                    "-p", "no:cacheprovider", "-p", "no:warnings",
                ],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=self._pytest_timeout,
            )
            out = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
            lines = out.splitlines()
            if len(lines) > 32:
                out = "\n".join(lines[:24] + ["... (output truncated) ..."] + lines[-6:])
            if len(out) > 2200:
                out = out[:2200] + "\n... (output truncated)"
            return {"exit_code": int(proc.returncode), "output": out}
        except subprocess.TimeoutExpired:
            return {"exit_code": 124, "output": f"ERROR: pytest timed out after {self._pytest_timeout}s."}
        except Exception as e:
            return {"exit_code": 1, "output": f"ERROR: {e}"}

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "read_file":
            if "path" not in arguments or not isinstance(arguments["path"], str):
                return {"error": "read_file requires string argument 'path'."}
            return self.read_file(arguments["path"])
        elif name == "write_file":
            if "path" not in arguments or "content" not in arguments:
                return {"error": "write_file requires string arguments 'path' and 'content'."}
            return self.write_file(str(arguments["path"]), str(arguments["content"]))
        elif name == "run_tests":
            return self.run_tests()
        else:
            return {"error": f"Unknown tool {name!r}. Available tools: read_file, write_file, run_tests."}


# ---------------------------------------------------------------------------
# Tier 2 Code Extraction & Sandboxed Python Test Execution
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(response: str) -> str:
    """Extract Python code from markdown fences or fall back to raw response."""
    blocks = _FENCE_RE.findall(response)
    if blocks:
        return blocks[0].strip()
    return response.strip()


def run_python_script(script: str, timeout: float = 4.0) -> tuple[bool, str]:
    """Run a self-contained Python test script in a clean temp directory."""
    with tempfile.TemporaryDirectory(prefix="py_eval_") as tmpdir:
        p = Path(tmpdir) / "eval_run.py"
        p.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [PYTHON_BIN, "-I", str(p)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            ok = proc.returncode == 0
            msg = (proc.stdout + proc.stderr).strip()[:600]
            return ok, msg
        except subprocess.TimeoutExpired:
            return False, f"TimeoutError (>{timeout}s)"
        except Exception as e:
            return False, f"ExecError: {e}"
