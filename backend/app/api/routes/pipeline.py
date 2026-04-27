from datetime import datetime
from fastapi import APIRouter, HTTPException, BackgroundTasks
import logging

from app.models.schemas import PipelineRequest, PipelineResponse, IngestRequest, IngestResponse
from app.services.pipeline.graph import run_pipeline

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/pipeline", tags=["pipeline"])


@router.post("/run", response_model=PipelineResponse)
def run_insights_pipeline(request: PipelineRequest):
    try:
        state = run_pipeline(query=request.query, top_k=request.top_k)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    if not state.get("moderation_passed") and not state.get("error"):
        raise HTTPException(
            status_code=422,
            detail=f"Report blocked by moderation: {state.get('moderation_reason')}",
        )

    return PipelineResponse(
        run_id=state["run_id"],
        query=request.query,
        analyst_notes=state["analyst_notes"],
        draft_report=state["draft_report"],
        final_report=state["final_report"],
        moderation_passed=state["moderation_passed"],
        retrieved_chunks=len(state["retrieved_context"]),
        created_at=datetime.utcnow(),
    )


@router.post("/ingest", response_model=IngestResponse)
def ingest_chat_logs(request: IngestRequest):
    from scripts.ingest import ingest_from_path

    try:
        result = ingest_from_path(request.data_path)
        return IngestResponse(**result)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"File not found: {request.data_path}")
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))