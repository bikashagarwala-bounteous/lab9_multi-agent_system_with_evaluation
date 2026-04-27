import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st

from services.api_client import run_evaluation, health_check
from components.ui import render_eval_scores, render_backend_offline
from config import LANGSMITH_PROJECT_URL

st.set_page_config(page_title="Evaluation | ChatLog Insights", layout="wide")

with st.sidebar:
    backend_ok = health_check()
    st.markdown(f"[LangSmith traces]({LANGSMITH_PROJECT_URL})")
    st.divider()
    st.markdown("**Ragas metrics**")
    st.caption("**Context Precision** — are retrieved chunks relevant to the query?")
    st.caption("**Faithfulness** — is the answer grounded in the context?")
    st.caption("**Response Relevancy** — does the answer address the query?")

st.title("Ragas Evaluation")
st.caption("Score retrieval quality — results are sent as traces to LangSmith")

if not backend_ok:
    render_backend_offline()
    st.stop()

st.info(
    "Tip: Run the pipeline first, then paste the query, retrieved context, "
    "and final report here to evaluate the quality of that run.",
    icon="ℹ",
)

st.markdown("### Inputs")

query = st.text_input(
    "Query",
    placeholder="What are the most common issues users reported?",
)

contexts_raw = st.text_area(
    "Retrieved contexts",
    placeholder="Paste each retrieved chunk on a new line. These are the documents the RAG system found.",
    height=180,
)

response = st.text_area(
    "Response (the generated report or answer)",
    placeholder="Paste the final report or answer to evaluate...",
    height=180,
)

reference = st.text_area(
    "Reference answer (optional)",
    placeholder="If you have a ground-truth answer, paste it here. Leave blank to skip.",
    height=80,
)

contexts = [c.strip() for c in contexts_raw.strip().splitlines() if c.strip()]
can_run = bool(query.strip() and contexts and response.strip())

if not can_run and (query or contexts_raw or response):
    st.warning("Query, at least one context line, and a response are all required.")

run_btn = st.button("Run evaluation", type="primary", disabled=not can_run)

if "eval_result" not in st.session_state:
    st.session_state.eval_result = None

if run_btn and can_run:
    st.session_state.eval_result = None
    with st.spinner("Running Ragas evaluation — this may take 30-60 seconds..."):
        result = run_evaluation(
            query=query.strip(),
            contexts=contexts,
            response=response.strip(),
            reference=reference.strip(),
        )
        st.session_state.eval_result = result

result = st.session_state.eval_result

if result is None:
    st.stop()

st.divider()
st.markdown("### Scores")

if result.error:
    st.error(f"Evaluation failed: {result.error}")
    st.stop()

render_eval_scores(result.context_precision, result.faithfulness, result.response_relevancy)

st.divider()

col1, col2 = st.columns([1, 3])
with col1:
    st.markdown("**Eval Run ID**")
    st.code(result.run_id[:16] + "...", language=None)
with col2:
    st.markdown("**LangSmith**")
    st.markdown(
        f"This evaluation is traced under your project. "
        f"[Open LangSmith]({LANGSMITH_PROJECT_URL}) and look for `ragas_evaluation`."
    )

st.divider()
st.markdown("### Interpreting the scores")
st.markdown(
    "| Score | Meaning |\n"
    "|---|---|\n"
    "| ≥ 0.75 | Good — the pipeline is working well for this query |\n"
    "| 0.50–0.74 | Fair — consider tuning `top_k` or your chunk strategy |\n"
    "| < 0.50 | Low — the retrieved context may not match the query well |"
)