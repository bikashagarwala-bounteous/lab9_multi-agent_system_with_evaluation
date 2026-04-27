from google.genai import types

from app.services.embeddings import get_genai_client
from app.services.retrieval import retrieve
from app.services.moderation import moderate_content
from app.services.pipeline.state import ReportState
from app.core.config import get_settings


def _call_gemini(prompt: str, temperature: float = 0.3, max_tokens: int = 2048) -> str:
    settings = get_settings()
    client = get_genai_client()
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=[prompt],
        config=types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        ),
    )
    return response.text.strip()


ANALYST_PROMPT = """You are a data analyst reviewing customer support chat logs.

User query: {query}

Retrieved chat log excerpts:
{context}

Your job:
1. Identify the main themes and patterns
2. Note recurring issues and their frequency
3. Highlight sentiment trends (positive, negative, neutral)
4. Call out any critical issues that need immediate attention

Write concise analytical notes (bullet points preferred). Be factual and specific.
Reference specific examples from the provided excerpts."""


WRITER_PROMPT = """You are a business report writer.

Original query: {query}

Analyst notes:
{analyst_notes}

Supporting context:
{context}

Write a structured insights report with the following sections:
1. Executive Summary (2-3 sentences)
2. Key Findings (top 3-5 findings with supporting evidence)
3. Issue Breakdown (categorize issues by type and impact)
4. Sentiment Analysis (overall customer sentiment and drivers)
5. Recommendations (3-5 actionable recommendations)

Keep it professional, concise, and evidence-based."""


EDITOR_PROMPT = """You are a senior editor and fact-checker reviewing a business report.

Original query: {query}

Draft report:
{draft}

Source context used to generate this report:
{context}

Your tasks:
1. Verify all claims are supported by the provided context
2. Remove or flag any unsupported statements
3. Improve clarity and flow
4. Ensure recommendations are actionable and specific
5. Fix any logical inconsistencies

Return the final polished report. Do not add information not present in the context."""


def analyst_node(state: ReportState) -> dict:
    chunks = retrieve(state["query"], top_k=state.get("top_k", 5))

    if not chunks:
        return {
            "retrieved_context": [],
            "retrieval_scores": [],
            "session_topics": [],
            "analyst_notes": "No relevant chat logs found for this query.",
            "error": "No documents retrieved from the knowledge base.",
        }

    context_texts = [c.text for c in chunks]
    scores = [c.score for c in chunks]
    topics = list({c.topic for c in chunks if c.topic})

    context_block = "\n\n---\n\n".join(
        f"[Session: {c.session_id} | Topic: {c.topic} | Relevance: {c.score:.2f}]\n{c.text}"
        for c in chunks
    )

    notes = _call_gemini(
        ANALYST_PROMPT.format(query=state["query"], context=context_block),
        temperature=0.2,
        max_tokens=1024,
    )

    return {
        "retrieved_context": context_texts,
        "retrieval_scores": scores,
        "session_topics": topics,
        "analyst_notes": notes,
        "error": None,
    }


def writer_node(state: ReportState) -> dict:
    if state.get("error"):
        return {"draft_report": f"Report generation failed: {state['error']}"}

    context_block = "\n\n---\n\n".join(state["retrieved_context"])

    draft = _call_gemini(
        WRITER_PROMPT.format(
            query=state["query"],
            analyst_notes=state["analyst_notes"],
            context=context_block,
        ),
        temperature=0.4,
        max_tokens=2048,
    )

    return {"draft_report": draft}


def editor_node(state: ReportState) -> dict:
    if state.get("error"):
        return {"final_report": state.get("draft_report", "")}

    context_block = "\n\n---\n\n".join(state["retrieved_context"])

    final = _call_gemini(
        EDITOR_PROMPT.format(
            query=state["query"],
            draft=state["draft_report"],
            context=context_block,
        ),
        temperature=0.1,
        max_tokens=2048,
    )

    return {"final_report": final}


def moderation_node(state: ReportState) -> dict:
    if state.get("error"):
        return {"moderation_passed": False, "moderation_reason": state["error"]}

    result = moderate_content(state["final_report"])

    return {
        "moderation_passed": result.passed,
        "moderation_reason": result.reason,
    }