import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st

from services.api_client import run_pipeline, health_check
from components.ui import (
    render_pipeline_steps,
    render_run_meta,
    render_status_badge,
    render_backend_offline,
)
from config import PRESET_QUERIES, LANGSMITH_PROJECT_URL

st.set_page_config(page_title="Pipeline | ChatLog Insights", layout="wide")

with st.sidebar:
    backend_ok = health_check()
    st.markdown(f"[LangSmith traces]({LANGSMITH_PROJECT_URL})")

st.title("Run Insights Pipeline")
st.caption("Analyst → Writer → Editor → Moderation — fully traced in LangSmith")

if not backend_ok:
    render_backend_offline()
    st.stop()

# Query input
st.markdown("### Query")

use_preset = st.toggle("Use a preset query", value=False)

if use_preset:
    query = st.selectbox("Choose a preset", PRESET_QUERIES, label_visibility="collapsed")
else:
    query = st.text_area(
        "Ask a question about your chat logs",
        placeholder="e.g. What are the most common issues users reported this week?",
        height=100,
        label_visibility="collapsed",
    )

col_k, col_spacer = st.columns([1, 3])
with col_k:
    top_k = st.slider("Chunks to retrieve (top_k)", min_value=1, max_value=15, value=5)

run_btn = st.button("Run pipeline", type="primary", disabled=not bool(query and query.strip()))

# Session state for last result
if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None

if run_btn and query.strip():
    st.session_state.pipeline_result = None

    with st.status("Running pipeline...", expanded=True) as status:
        st.write("Retrieving relevant chunks from ChromaDB...")
        st.write("Analyst agent extracting patterns...")
        st.write("Writer agent drafting the report...")
        st.write("Editor agent fact-checking...")
        st.write("Moderation guardrail checking output...")

        result = run_pipeline(query=query.strip(), top_k=top_k)
        st.session_state.pipeline_result = result

        if result.error:
            status.update(label="Pipeline failed", state="error")
        else:
            status.update(label="Done", state="complete")

result = st.session_state.pipeline_result

if result is None:
    st.stop()

st.divider()

if result.error:
    st.error(f"Pipeline error: {result.error}")
    st.stop()

# Run metadata row
st.markdown("### Run Summary")
render_run_meta(result.run_id, result.retrieved_chunks, LANGSMITH_PROJECT_URL)
render_status_badge(result.moderation_passed)

st.divider()

# Pipeline stages in tabs
st.markdown("### Pipeline Stages")
render_pipeline_steps(result.analyst_notes, result.draft_report, result.final_report)

st.divider()

# Download final report
st.markdown("### Export")
st.download_button(
    label="Download final report (.md)",
    data=result.final_report,
    file_name=f"insights_{result.run_id[:8]}.md",
    mime="text/markdown",
)