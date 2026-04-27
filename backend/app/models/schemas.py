from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class PipelineRequest(BaseModel):
    query: str = Field(..., description="The analytical question to answer from chat logs")
    session_filter: Optional[list[str]] = Field(
        None, description="Limit analysis to specific session IDs"
    )
    top_k: int = Field(5, ge=1, le=20, description="Number of chunks to retrieve")


class PipelineResponse(BaseModel):
    run_id: str
    query: str
    analyst_notes: str
    draft_report: str
    final_report: str
    moderation_passed: bool
    retrieved_chunks: int
    langsmith_url: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class IngestRequest(BaseModel):
    data_path: str = Field("data/chat_logs.json", description="Path to chat logs JSON")


class IngestResponse(BaseModel):
    chunks_indexed: int
    sessions_processed: int
    message: str


class EvaluationRequest(BaseModel):
    query: str
    contexts: list[str]
    response: str
    reference: Optional[str] = None


class EvaluationResponse(BaseModel):
    context_precision: Optional[float] = None
    faithfulness: Optional[float] = None
    response_relevancy: Optional[float] = None
    run_id: str