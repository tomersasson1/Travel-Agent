from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_BACKEND = Path(__file__).resolve().parents[1]
_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(_BACKEND / ".env", _ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""
    # Chat completions for extract / draft / critic (e.g. gpt-4o, gpt-4o-mini).
    openai_chat_model: str = "gpt-4o"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection_name: str = "wikivoyage_chunks"
    # When true, log every Qdrant query filter to stderr + logger (retrieval debugging).
    qdrant_debug_filter: bool = False
    # If strict city+country RAG returns no hits, retry with looser filters (diagnostic / recovery).
    retrieve_fallback_loose_filter: bool = True
    google_places_api_key: str = ""
    # Optional: Programmable Search (JSON API) for live sports/event lookups
    google_custom_search_api_key: str = ""
    google_custom_search_engine_id: str = ""
    # Allow both hostnames; browsers treat localhost vs 127.0.0.1 as different origins.
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "travel-agent"
    redis_url: str = ""
    # If true, use deterministic fake vectors (1536-d) so ingestion works without OpenAI quota.
    # Retrieval quality is poor; only for pipeline testing. Set DEV_FAKE_EMBEDDINGS=true in .env
    dev_fake_embeddings: bool = False
    # Unsplash "Access Key" (same value as Client ID in dashboard). Env: UNSPLASH_ACCESS_KEY or UNSPLASH_CLIENT_ID.
    unsplash_access_key: str = Field(
        default="",
        validation_alias=AliasChoices("UNSPLASH_ACCESS_KEY", "UNSPLASH_CLIENT_ID"),
    )
    # Geocoding: nominatim (default) or google (Places text search when GOOGLE_PLACES_API_KEY set).
    geocoding_provider: str = "nominatim"
    nominatim_user_agent: str = "TravelAgent/1.0 (https://github.com/example/travel-agent)"
    # Required format for MediaWiki API: https://meta.wikimedia.org/wiki/User-Agent_policy
    wikivoyage_user_agent: str = (
        "TravelAgentIngest/1.0 (travel planning; +https://github.com/example/travel-agent) "
        "python-httpx"
    )

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
