from fastapi import APIRouter, HTTPException
import logging

from app.models.schemas import EvaluationRequest, EvaluationResponse
from app.services.evaluation import run_ragas_evaluation

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/evaluation", tags=["evaluation"])


@router.post("/run", response_model=EvaluationResponse)
def evaluate_retrieval(request: EvaluationRequest):
    if not request.contexts:
        raise HTTPException(status_code=400, detail="At least one context is required.")

    try:
        result = run_ragas_evaluation(
            query=request.query,
            contexts=request.contexts,
            response=request.response,
            reference=request.reference,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Evaluation failed")
        raise HTTPException(status_code=500, detail=str(e))

    return EvaluationResponse(**result)
