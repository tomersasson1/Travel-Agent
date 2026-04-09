import logging
import os

from fastapi import FastAPI

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s %(message)s",
)
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings

if settings.langchain_tracing_v2 and settings.langchain_api_key:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key
    os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project

from app.api.routes import router as api_router  # noqa: E402
from app.rag import qdrant_store  # noqa: E402

app = FastAPI(title="AI Travel Agent", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="")


@app.get("/health")
def health():
    """Liveness + Qdrant connectivity (planning needs Qdrant for RAG)."""
    qdrant_status: dict = {"reachable": True}
    try:
        qdrant_store.get_client().get_collections()
    except Exception as e:
        qdrant_status = {
            "reachable": False,
            "error": f"{type(e).__name__}: {str(e)[:200]}",
            "hint": "Run: docker compose up -d qdrant (from project root), or fix QDRANT_URL in .env",
        }
    return {"status": "ok", "qdrant": qdrant_status}
