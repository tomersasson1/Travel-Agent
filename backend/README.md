# Backend (FastAPI)

Use a **Python virtual environment** (`.venv` in this folder) so `requirements.txt` installs into an isolated env, not your system Python.

## One-time setup

### Windows (PowerShell)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If activation is blocked by execution policy:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### macOS / Linux

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Every new terminal:** activate again (`Activate.ps1` or `source .venv/bin/activate`) before running Python commands.

## Commands (with venv activated)

| Task | Command |
|------|---------|
| Ingest Wikivoyage → Qdrant | From **repo root** (venv active): `python ingest_wikivoyage.py --cities Barcelona Madrid Seville Granada` — or from **backend/**: `python -m ingestion.wikivoyage_ingest --cities ...` |
| API server | From **repo root**: `python run_api.py` — or from **backend/**: `python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000` |
| Tests | `python -m pytest` |

Environment variables: copy `../.env.example` to `../.env` (repo root) or `backend/.env` — see main [README](../README.md).
