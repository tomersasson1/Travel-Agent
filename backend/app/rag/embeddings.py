import hashlib

import numpy as np
from openai import OpenAI

from app.config import settings

VECTOR_DIM = 1536


def get_embedding_client() -> OpenAI:
    return OpenAI(api_key=settings.openai_api_key or None)


def _deterministic_fake_embedding(text: str, dim: int = VECTOR_DIM) -> list[float]:
    """L2-normalized pseudo-random vector from text hash. Not semantic; dev/testing only."""
    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    rng = np.random.RandomState(seed % 2**32)
    v = rng.randn(dim).astype(np.float32)
    n = float(np.linalg.norm(v)) + 1e-12
    v /= n
    return v.tolist()


def embed_texts(texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
    if settings.dev_fake_embeddings:
        return [_deterministic_fake_embedding(t) for t in texts]
    if not settings.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is empty. Set it in .env, or set DEV_FAKE_EMBEDDINGS=true "
            "only for local pipeline testing (retrieval will not be meaningful)."
        )
    client = get_embedding_client()
    try:
        resp = client.embeddings.create(model=model, input=texts)
    except Exception as e:
        err = str(e).lower()
        if "insufficient_quota" in err or "429" in err or "quota" in err:
            raise RuntimeError(
                "OpenAI returned quota/billing error (429). Add billing or credits at "
                "https://platform.openai.com/account/billing — or set DEV_FAKE_EMBEDDINGS=true "
                "in .env for local testing only (search quality will be poor)."
            ) from e
        raise
    return [d.embedding for d in resp.data]


def embed_texts_batched(
    texts: list[str],
    *,
    batch_size: int = 96,
    model: str = "text-embedding-3-small",
) -> list[list[float]]:
    """Embed in batches to limit memory and payload size on large ingests."""
    if not texts:
        return []
    out: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        out.extend(embed_texts(texts[i : i + batch_size], model=model))
    return out


def embed_query(text: str, model: str = "text-embedding-3-small") -> list[float]:
    return embed_texts([text], model=model)[0]
