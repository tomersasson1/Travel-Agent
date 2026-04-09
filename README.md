# AI Travel Agent

**RAG-powered, agentic trip planner for Spain** — a portfolio project where I combined **vector search**, **LangGraph orchestration**, and a **Next.js** UI so users get day-by-day itineraries with **Wikivoyage-grounded citations**, optional **schedule optimization**, and **transparent sources**.

---

## What I built

I designed and shipped an end-to-end system that:

- **Ingests** travel guides from Wikivoyage, chunks and embeds them, and stores vectors in **Qdrant** with strict `city` + `country` metadata for retrieval filters.
- **Orchestrates** planning with **LangGraph**: structured extraction from natural language → per-city RAG retrieval → JSON itinerary draft → verification against chunk metadata → critic loop → weather/distance tooling → OR-Tools day ordering.
- **Serves** a **FastAPI** backend and a **Next.js 14** frontend with a timeline view, sources panel, and dev-friendly API docs.

I also iterated on **grounding quality** (citation verification, city-name normalization for English/Spanish labels, trip-length enforcement from user text) so the planner stays aligned with retrieved content instead of drifting into generic suggestions.

---

## How I approached it (by stage)

| Stage | What I did |
|--------|------------|
| **1 — Data & retrieval** | Built a Wikivoyage ingest pipeline (MediaWiki API → clean text → token chunks → OpenAI embeddings → Qdrant upsert). Added city disambiguation helpers and presets (e.g. central/southern Spain). |
| **2 — Agent graph** | Modeled the trip as a **state machine**: extract constraints → retrieve chunks per itinerary city → draft structured `TripPlan` JSON → verify citations → optional critic retry → tool traces (weather, driving distances between consecutive cities) → optimize activity order within days. |
| **3 — API & UI** | Exposed `/plan` and supporting routes via FastAPI; built the Next.js app with API rewrites for same-origin calls in production and direct API URL in dev for long-running requests. |
| **4 — Quality & ops** | Added normalization for city aliases (e.g. Seville/Sevilla), fuzzy citation checks, trip-day caps inferred from user prompts, Dockerized services, GitHub Actions CI, and documentation for Qdrant Cloud vs local Docker. |

---

## Architecture (high level)

```mermaid
flowchart TB
    subgraph client["Browser"]
        UI["Next.js UI\n(timeline + sources)"]
    end
    subgraph api["Backend"]
        FA["FastAPI"]
        LG["LangGraph agent\nextract → retrieve → draft → verify → critic → tools → optimize"]
        RAG["Qdrant RAG\nscoped by city + country"]
        TOOLS["Tools\nweather, haversine / drive time,\noptional Places"]
    end
    subgraph external["External services"]
        OAI["OpenAI\nchat + embeddings"]
        QD[(Qdrant)]
        WV["Wikivoyage\n(via ingest)"]
    end
    UI --> FA
    FA --> LG
    LG --> RAG
    RAG --> QD
    LG --> OAI
    LG --> TOOLS
    WV -.->|ingestion pipeline| QD
```

**Planning pipeline** (what runs on each `/plan` request):

```mermaid
flowchart LR
    A[Extract trip spec\nfrom prompt] --> B[Retrieve chunks\nper city + themes]
    B --> C[Draft JSON itinerary\nwith source_ids]
    C --> D[Verify citations\nvs chunk metadata]
    D --> E{Critic OK?}
    E -->|retry| C
    E -->|yes| F[Weather + distances\nalong city order]
    F --> G[Optimize order\nwithin each day]
    G --> H[Return TripPlan]
```

---

## Tech stack

| Layer | Choices |
|--------|---------|
| **Frontend** | Next.js 14 (App Router), TypeScript |
| **Backend** | FastAPI, Pydantic |
| **Agent** | LangGraph, LangChain OpenAI |
| **Vector DB** | Qdrant (`qdrant-client`) |
| **Embeddings / LLM** | OpenAI API |
| **Optimization** | OR-Tools (TSP-style day ordering when coordinates exist) |
| **Ops** | Docker Compose, GitHub Actions |

---

## Vertical slice (v1)

- **Region:** Spain  
- **Duration:** Configurable (I enforce user-stated lengths where parsed from the prompt; API caps via `max_days`)  
- **Themes:** Food, art, culture (extensible via extracted `themes`)  
- **Example cities:** Barcelona, Madrid, Seville, Granada, and expanded presets (e.g. central/south Spain via ingest)

---

## Success criteria (what I optimized for)

1. **Grounding:** Activities tied to retrieved guide chunks where possible; `source_ids` reference chunk IDs; verification strips mismatched citations.  
2. **Structure:** Valid `TripPlan` JSON — days, activities, time windows, rationale.  
3. **Geography:** Days follow extracted `city_segments`; tools log drive distances **between each consecutive city** in the route.  
4. **Observability:** Optional LangSmith traces when env vars are set; OpenAPI docs at `/docs`.

See [eval/README.md](eval/README.md) for evaluation prompts and rubric.

---

## Quick start

### Prerequisites

- **Docker Desktop** (for local Qdrant) *or* [Qdrant Cloud](https://cloud.qdrant.io/) URL in `.env`  
- **Python 3.11+** — use **`backend/.venv`** (I rely on `run_api.py` to re-invoke the venv interpreter on Windows when present)  
- **Node.js 20+**  
- **`OPENAI_API_KEY`** in `.env`

### Local stack (abbreviated)

```bash
cp .env.example .env
# Set OPENAI_API_KEY; set QDRANT_URL if using Qdrant Cloud

docker compose up -d qdrant
cd backend
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
cd ..
python ingest_wikivoyage.py --cities Barcelona Madrid Seville Granada
cd frontend && npm install && npm run build
```

**Run API** (from repo root — fixes `PYTHONPATH` for reload on Windows):

```bash
python run_api.py
```

**Run UI** (second terminal):

```bash
cd frontend && npm run dev
```

| What | URL |
|------|-----|
| **App** | http://127.0.0.1:3000 |
| **Swagger** | http://127.0.0.1:8000/docs |

Full step-by-step copy-paste paths: **[backend/README.md](backend/README.md)**.

**Ingest note:** From repo root use `python ingest_wikivoyage.py`. The `python -m ingestion.wikivoyage_ingest` form only works from **`backend/`** on `PYTHONPATH`.

**Larger Spain preset:**

```bash
python ingest_wikivoyage.py --preset central-south
# Full reset + ingest:
python ingest_wikivoyage.py --wipe-collection --preset central-south
```

**Diagnostics I added:** `python scripts/list_qdrant_cities.py` lists distinct `payload.city` values; `python scripts/diagnose_city_qdrant.py Granada` samples rows for one city.

---

## Deployment & cost (summary)

- **Docker:** `backend/Dockerfile`, `frontend/Dockerfile`; `docker compose up --build` for full stack.  
- **Cloud:** API container + Qdrant (managed or self-hosted); frontend build arg `NEXT_PUBLIC_API_URL` for production API URL.  
- **CI:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) — pytest + Next build.  
- **Cost:** OpenAI usage scales with trip length and retrieval; Qdrant Cloud has a free tier; local Qdrant is free.

Set `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY` for LangSmith when you want traces.

---

## Troubleshooting (detailed)

### `openai.RateLimitError` / `insufficient_quota` (429)

Add billing/credits on your OpenAI account, or for pipeline-only tests set `DEV_FAKE_EMBEDDINGS=true` (search quality suffers; chat still needs quota).

### Qdrant version / API

The client uses `query_points` (not legacy `search`). If Qdrant is unreachable, start it with `docker compose up -d qdrant` or set `QDRANT_URL` for Qdrant Cloud. Check `GET http://127.0.0.1:8000/health` for `"qdrant": {"reachable": true}`.

### `ModuleNotFoundError: No module named 'app'`

Run **`python run_api.py`** from the repo root, or `cd backend` then `python -m uvicorn app.main:app ...`. The root script sets `PYTHONPATH` so reload works on Windows.

### `ModuleNotFoundError: rapidfuzz` (or other deps)

Use the project venv: `backend/.venv\Scripts\python.exe` on Windows, or run `python run_api.py` / `python ingest_wikivoyage.py` from root — they re-invoke the venv Python when `backend/.venv` exists.

### Browser / UI

- **Nothing on port 3000:** Start the Next dev server: `cd frontend && npm run dev`.  
- **“Failed to fetch” / network error:** Keep FastAPI on **8000** and Next on **3000**; include both `http://127.0.0.1:3000` and `http://localhost:3000` in `CORS_ORIGINS` if you change it.  
- **Long `/plan` timeouts:** Planning can take 30–90s; restart API and frontend after config changes.

### `POST /plan` returns 500

Check the API terminal for tracebacks. Typical causes: missing `OPENAI_API_KEY`, Qdrant unreachable, or LLM JSON issues.

### Next.js proxy / `ECONNRESET`

Heavy `/plan` calls can hit proxy limits; the backend batches embeddings where possible. Restart both processes after updates.

---

## License

MIT. Wikivoyage content is [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); attribution is stored per chunk and surfaced in the UI.
