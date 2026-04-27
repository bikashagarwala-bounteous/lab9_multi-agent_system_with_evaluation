"""
Ingest chat logs from JSON into ChromaDB.
Run from the backend/ directory:
    python -m scripts.ingest
"""

import json
import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.config import get_settings
from app.db.chroma import get_collection
from app.services.embeddings import embed_texts

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

BATCH_SIZE = 50


def build_chunks(sessions: list[dict]) -> list[dict]:
    chunks = []
    for session in sessions:
        session_id = session["session_id"]
        topic = session.get("topic", "unknown")
        sentiment = session.get("sentiment", "neutral")

        full_conversation = " | ".join(
            f"{turn['role'].upper()}: {turn['message']}"
            for turn in session["conversations"]
        )
        chunks.append(
            {
                "chunk_id": f"{session_id}_full",
                "text": f"[Topic: {topic}] [Sentiment: {sentiment}] {full_conversation}",
                "session_id": session_id,
                "topic": topic,
                "sentiment": sentiment,
                "chunk_type": "full_session",
            }
        )

        for i, turn in enumerate(session["conversations"]):
            if turn["role"] == "user":
                chunks.append(
                    {
                        "chunk_id": f"{session_id}_turn_{i}",
                        "text": f"[Topic: {topic}] [User message] {turn['message']}",
                        "session_id": session_id,
                        "topic": topic,
                        "sentiment": sentiment,
                        "chunk_type": "user_turn",
                    }
                )

    return chunks


def ingest_from_path(data_path: str) -> dict:
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"{data_path} not found")

    with open(path) as f:
        data = json.load(f)

    sessions = data.get("sessions", [])
    chunks = build_chunks(sessions)

    collection = get_collection()

    existing_ids = set(collection.get()["ids"])
    new_chunks = [c for c in chunks if c["chunk_id"] not in existing_ids]

    if not new_chunks:
        logger.info("All chunks already indexed, nothing to do.")
        return {
            "chunks_indexed": 0,
            "sessions_processed": len(sessions),
            "message": "Already up to date.",
        }

    indexed = 0
    for i in range(0, len(new_chunks), BATCH_SIZE):
        batch = new_chunks[i : i + BATCH_SIZE]
        texts = [c["text"] for c in batch]
        ids = [c["chunk_id"] for c in batch]
        metadatas = [
            {
                "chunk_id": c["chunk_id"],
                "session_id": c["session_id"],
                "topic": c["topic"],
                "sentiment": c["sentiment"],
                "chunk_type": c["chunk_type"],
            }
            for c in batch
        ]

        vectors = embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

        collection.add(
            ids=ids,
            documents=texts,
            embeddings=vectors,
            metadatas=metadatas,
        )
        indexed += len(batch)
        logger.info(f"Indexed {indexed}/{len(new_chunks)} chunks")

    return {
        "chunks_indexed": indexed,
        "sessions_processed": len(sessions),
        "message": f"Successfully indexed {indexed} chunks from {len(sessions)} sessions.",
    }


if __name__ == "__main__":
    settings = get_settings()
    settings.apply_to_env()

    data_path = sys.argv[1] if len(sys.argv) > 1 else "data/chat_logs.json"
    result = ingest_from_path(data_path)
    logger.info(result["message"])