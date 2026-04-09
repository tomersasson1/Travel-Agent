"""
Load Wikivoyage pages into Qdrant. Safe to run from the repo root (fixes ModuleNotFoundError).

Usage (activate backend/.venv first; run from repo root):

  python ingest_wikivoyage.py --wipe-collection --preset central-south
  python ingest_wikivoyage.py --cities Barcelona Madrid Seville Granada

If ``backend/.venv`` exists, this script re-runs itself with that interpreter (same as
:file:`run_api.py`) so you do not accidentally use a global Python missing ``rapidfuzz``
or other backend deps.

Do NOT run ``python -m ingestion.wikivoyage_ingest`` from the repo root — that only works
inside ``backend/`` where the ``ingestion`` package lives. From ``backend/``:

  cd backend
  python -m ingestion.wikivoyage_ingest --wipe-collection --preset central-south
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent / "backend"
_VENV_OK = "TRAVEL_AGENT_VENV_REEXEC"


def _maybe_reexec_with_project_venv() -> None:
    if os.environ.get(_VENV_OK):
        return
    if sys.platform == "win32":
        venv_python = (_BACKEND / ".venv" / "Scripts" / "python.exe").resolve()
    else:
        venv_python = (_BACKEND / ".venv" / "bin" / "python").resolve()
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


if __name__ == "__main__":
    _maybe_reexec_with_project_venv()
    if str(_BACKEND) not in sys.path:
        sys.path.insert(0, str(_BACKEND))
    from ingestion.wikivoyage_ingest import main  # noqa: E402

    main()
