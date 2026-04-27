import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st

from services.api_client import trigger_ingest, health_check
from components.ui import render_backend_offline
from config import LANGSMITH_PROJECT_URL

st.set_page_config(page_title="Ingest | ChatLog Insights", layout="wide")

with st.sidebar:
    backend_ok = health_check()
    st.markdown(f"[LangSmith traces]({LANGSMITH_PROJECT_URL})")

st.title("Data Ingest")
st.caption("Load chat logs into ChromaDB so the pipeline can retrieve them")

if not backend_ok:
    render_backend_offline()
    st.stop()

st.markdown("### How ingestion works")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("**1. Parse**")
    st.caption("Reads `chat_logs.json` and builds two chunk types per session: full conversation and individual user turns.")
with col2:
    st.markdown("**2. Embed**")
    st.caption("Each chunk is embedded using Gemini `gemini-embedding-001`. Batched in groups of 50.")
with col3:
    st.markdown("**3. Store**")
    st.caption("Vectors and metadata stored in ChromaDB. Already-indexed chunks are skipped (idempotent).")

st.divider()

st.markdown("### Run ingest")

data_path = st.text_input(
    "Path to chat logs JSON (relative to backend directory)",
    value="data/chat_logs.json",
)

st.info(
    "Ingestion is idempotent — running it multiple times will skip chunks that are already indexed.",
    icon="ℹ",
)

ingest_btn = st.button("Start ingestion", type="primary")

if "ingest_result" not in st.session_state:
    st.session_state.ingest_result = None

if ingest_btn:
    st.session_state.ingest_result = None
    with st.spinner("Embedding and indexing chunks — this takes a moment on first run..."):
        result = trigger_ingest(data_path)
        st.session_state.ingest_result = result

result = st.session_state.ingest_result

if result is None:
    st.stop()

st.divider()
st.markdown("### Result")

if result.error:
    st.error(f"Ingest failed: {result.error}")
    st.stop()

col1, col2 = st.columns(2)
with col1:
    st.metric("Chunks indexed", result.chunks_indexed)
with col2:
    st.metric("Sessions processed", result.sessions_processed)

st.success(result.message)

if result.chunks_indexed > 0:
    st.markdown("You can now go to the **Pipeline** page and run your first query.")
    st.page_link("pages/1_pipeline.py", label="Go to pipeline", icon="▶")