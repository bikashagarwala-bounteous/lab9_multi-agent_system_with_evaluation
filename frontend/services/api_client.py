import httpx
from dataclasses import dataclass
from typing import Optional

from config import API_BASE_URL

TIMEOUT = 120.0


@dataclass
class PipelineResult:
    run_id: str
    query: str
    analyst_notes: str
    draft_report: str
    final_report: str
    moderation_passed: bool
    retrieved_chunks: int
    created_at: str
    error: Optional[str] = None


@dataclass
class IngestResult:
    chunks_indexed: int
    sessions_processed: int
    message: str
    error: Optional[str] = None


@dataclass
class EvalResult:
    run_id: str
    context_precision: Optional[float]
    faithfulness: Optional[float]
    response_relevancy: Optional[float]
    error: Optional[str] = None


def run_pipeline(query: str, top_k: int = 5) -> PipelineResult:
    try:
        with httpx.Client(timeout=TIMEOUT) as client:
            r = client.post(
                f"{API_BASE_URL}/api/pipeline/run",
                json={"query": query, "top_k": top_k},
            )
            if r.status_code == 422:
                detail = r.json().get("detail", "Moderation blocked the report.")
                return PipelineResult(
                    run_id="",
                    query=query,
                    analyst_notes="",
                    draft_report="",
                    final_report="",
                    moderation_passed=False,
                    retrieved_chunks=0,
                    created_at="",
                    error=detail,
                )
            r.raise_for_status()
            data = r.json()
            return PipelineResult(
                run_id=data["run_id"],
                query=data["query"],
                analyst_notes=data["analyst_notes"],
                draft_report=data["draft_report"],
                final_report=data["final_report"],
                moderation_passed=data["moderation_passed"],
                retrieved_chunks=data["retrieved_chunks"],
                created_at=data.get("created_at", ""),
                error=None,
            )
    except httpx.ConnectError:
        return PipelineResult(
            run_id="", query=query, analyst_notes="", draft_report="",
            final_report="", moderation_passed=False, retrieved_chunks=0,
            created_at="", error="Cannot connect to backend. Is the API server running?",
        )
    except Exception as e:
        return PipelineResult(
            run_id="", query=query, analyst_notes="", draft_report="",
            final_report="", moderation_passed=False, retrieved_chunks=0,
            created_at="", error=str(e),
        )


def trigger_ingest(data_path: str = "data/chat_logs.json") -> IngestResult:
    try:
        with httpx.Client(timeout=60.0) as client:
            r = client.post(
                f"{API_BASE_URL}/api/pipeline/ingest",
                json={"data_path": data_path},
            )
            r.raise_for_status()
            data = r.json()
            return IngestResult(**data)
    except httpx.ConnectError:
        return IngestResult(0, 0, "", error="Cannot connect to backend.")
    except Exception as e:
        return IngestResult(0, 0, "", error=str(e))


def run_evaluation(
    query: str,
    contexts: list[str],
    response: str,
    reference: str = "",
) -> EvalResult:
    try:
        with httpx.Client(timeout=TIMEOUT) as client:
            r = client.post(
                f"{API_BASE_URL}/api/evaluation/run",
                json={
                    "query": query,
                    "contexts": contexts,
                    "response": response,
                    "reference": reference or None,
                },
            )
            r.raise_for_status()
            data = r.json()
            return EvalResult(**data)
    except httpx.ConnectError:
        return EvalResult("", None, None, None, error="Cannot connect to backend.")
    except Exception as e:
        return EvalResult("", None, None, None, error=str(e))


def health_check() -> bool:
    try:
        with httpx.Client(timeout=5.0) as client:
            r = client.get(f"{API_BASE_URL}/health")
            return r.status_code == 200
    except Exception:
        return False