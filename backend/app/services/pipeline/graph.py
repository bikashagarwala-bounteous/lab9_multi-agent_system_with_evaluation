import uuid
from functools import lru_cache

from langgraph.graph import StateGraph, START, END

from app.services.pipeline.state import ReportState
from app.services.pipeline.nodes import analyst_node, writer_node, editor_node, moderation_node


def _route_after_moderation(state: ReportState) -> str:
    if state.get("error"):
        return END
    if not state.get("moderation_passed", True):
        return END
    return END


@lru_cache
def build_graph():
    graph = StateGraph(ReportState)

    graph.add_node("analyst", analyst_node)
    graph.add_node("writer", writer_node)
    graph.add_node("editor", editor_node)
    graph.add_node("moderation", moderation_node)

    graph.add_edge(START, "analyst")
    graph.add_edge("analyst", "writer")
    graph.add_edge("writer", "editor")
    graph.add_edge("editor", "moderation")
    graph.add_edge("moderation", END)

    return graph.compile()


def run_pipeline(query: str, top_k: int = 5) -> dict:
    pipeline = build_graph()
    run_id = str(uuid.uuid4())

    initial_state: ReportState = {
        "query": query,
        "top_k": top_k,
        "retrieved_context": [],
        "retrieval_scores": [],
        "session_topics": [],
        "analyst_notes": "",
        "draft_report": "",
        "final_report": "",
        "moderation_passed": False,
        "moderation_reason": "",
        "error": None,
    }

    config = {
        "run_name": f"insights-pipeline-{run_id[:8]}",
        "metadata": {"run_id": run_id, "query": query},
        "tags": ["production", "insights-pipeline"],
    }

    final_state = pipeline.invoke(initial_state, config=config)
    final_state["run_id"] = run_id

    return final_state