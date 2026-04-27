import chromadb
from chromadb.config import Settings as ChromaSettings
from functools import lru_cache

from app.core.config import get_settings


@lru_cache
def get_chroma_client() -> chromadb.PersistentClient:
    settings = get_settings()
    client = chromadb.PersistentClient(
        path=settings.chroma_persist_dir,
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    return client


def get_collection():
    settings = get_settings()
    client = get_chroma_client()
    collection = client.get_or_create_collection(
        name=settings.chroma_collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    return collection