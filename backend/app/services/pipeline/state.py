from typing import TypedDict, Optional


class ReportState(TypedDict):
    query: str
    top_k: int
    retrieved_context: list[str]
    retrieval_scores: list[float]
    session_topics: list[str]
    analyst_notes: str
    draft_report: str
    final_report: str
    moderation_passed: bool
    moderation_reason: str
    error: Optional[str]