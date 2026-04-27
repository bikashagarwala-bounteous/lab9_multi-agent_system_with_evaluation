from dataclasses import dataclass
from langsmith import traceable

from app.db.chroma import get_collection
from app.services.embeddings import embed_query


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    session_id: str
    topic: str
    score: float


@traceable(name="rag_retrieval", tags=["retrieval"])
def retrieve(query: str, top_k: int = 5) -> list[RetrievedChunk]:
    collection = get_collection()
    query_vector = embed_query(query)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, collection.count() or 1),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    if not results["documents"] or not results["documents"][0]:
        return chunks

    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append(
            RetrievedChunk(
                chunk_id=meta.get("chunk_id", ""),
                text=doc,
                session_id=meta.get("session_id", ""),
                topic=meta.get("topic", ""),
                score=1 - dist,  # cosine distance to similarity
            )
        )

    return chunks