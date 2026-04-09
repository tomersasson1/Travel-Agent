"""
Run the FastAPI server from the repo root (fixes ModuleNotFoundError: No module named 'app').

Usage (activate backend/.venv first):
  python run_api.py

If you run with a global ``python`` and see missing packages (e.g. ``rapidfuzz``), create the venv
and install deps: ``pip install -r backend/requirements.txt`` inside ``backend/.venv``.
This script automatically re-invokes ``backend/.venv``'s Python when that venv exists.

Or from backend/:
  cd backend
  python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent / "backend"

# Avoid infinite re-exec when we intentionally launched the venv interpreter.
_VENV_OK = "TRAVEL_AGENT_VENV_REEXEC"


def _maybe_reexec_with_project_venv() -> None:
    """
    On Windows/macOS/Linux, if ``backend/.venv`` exists and the current interpreter is not that
    venv, re-run this file with the venv Python so ``pip install -r backend/requirements.txt``
    is actually used (fixes ``ModuleNotFoundError: rapidfuzz`` when using system Python).
    """
    if os.environ.get(_VENV_OK):
        return
    if sys.platform == "win32":
        venv_python = (BACKEND / ".venv" / "Scripts" / "python.exe").resolve()
    else:
        venv_python = (BACKEND / ".venv" / "bin" / "python").resolve()
    if not venv_python.is_file():
        return
    try:
        if Path(sys.executable).resolve() == venv_python:
            return
    except OSError:
        return
    env = os.environ.copy()
    env[_VENV_OK] = "1"
    script = Path(__file__).resolve()
    raise SystemExit(
        subprocess.call([str(venv_python), str(script), *sys.argv[1:]], env=env)
    )


def main() -> None:
    os.chdir(BACKEND)
    backend_str = str(BACKEND)
    if backend_str not in sys.path:
        sys.path.insert(0, backend_str)
    # Uvicorn --reload spawns a child process; ensure it can import `app` on Windows.
    prev = os.environ.get("PYTHONPATH", "")
    if backend_str not in prev.split(os.pathsep):
        os.environ["PYTHONPATH"] = (
            backend_str if not prev else f"{backend_str}{os.pathsep}{prev}"
        )

    import uvicorn

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        reload_dirs=[str(BACKEND)],
    )


if __name__ == "__main__":
    _maybe_reexec_with_project_venv()
    main()
