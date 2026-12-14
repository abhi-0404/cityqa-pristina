"""Helpers for the throwaway stress repro scripts (not collected by pytest)."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe") if os.name == "nt" else str(ROOT / ".venv" / "bin" / "python")
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "src"))


def env() -> dict:
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT / "src")
    e["HF_HUB_OFFLINE"] = "1"
    e["CITYQA_NO_DENSE"] = "1"
    e["PYTHONIOENCODING"] = "utf-8"
    return e


def scratch(name: str) -> Path:
    base = Path(os.environ.get("STRESS_TMP", tempfile.gettempdir())) / "cityqa_stress" / name
    if base.exists():
        shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True)
    return base


def make_mini(dst: Path) -> Path:
    import make_fixture
    make_fixture.main(dst)
    return dst


def run_cli(cwd: Path, *args: str, timeout: int = 300, extra_env: dict | None = None):
    """Run `python -m cityqa.run ...` with cwd=cwd (so logs/ lands there). Returns (rc, out, secs)."""
    e = env()
    e.update(extra_env or {})
    t = time.time()
    try:
        p = subprocess.run([PY, "-m", "cityqa.run", *args], cwd=cwd, env=e, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
        return p.returncode, (p.stdout + p.stderr), time.time() - t
    except subprocess.TimeoutExpired as exc:
        return "TIMEOUT", (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else str(exc.stdout), time.time() - t


def tail(s: str, n: int = 8) -> str:
    return "\n".join(s.strip().splitlines()[-n:])
