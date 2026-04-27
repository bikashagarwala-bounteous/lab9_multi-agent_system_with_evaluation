import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st

from services.api_client import health_check
from components.ui import render_backend_offline
from config import LANGSMITH_PROJECT_URL

st.set_page_config(
    page_title="ChatLog Insights",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Sidebar
with st.sidebar:
    st.markdown("## ChatLog Insights")
    st.caption("Agentic report generation from customer support logs")
    st.divider()

    backend_ok = health_check()
    if backend_ok:
        st.success("Backend online")
    else:
        st.error("Backend offline")

    st.divider()
    st.markdown("**LangSmith**")
    st.markdown(f"[Open project traces]({LANGSMITH_PROJECT_URL})")
    st.caption("All pipeline runs are traced automatically.")


# Main content
st.title("ChatLog Insights")
st.markdown("Turn customer support chat logs into structured insights reports using an agentic pipeline.")

if not backend_ok:
    render_backend_offline()
    st.stop()

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### Pipeline")
    st.markdown(
        "Run the full **Analyst → Writer → Editor** pipeline against your chat logs. "
        "Ask any analytical question and get a structured report."
    )
    st.page_link("pages/1_pipeline.py", label="Run pipeline", icon="▶")

with col2:
    st.markdown("### Evaluation")
    st.markdown(
        "Score retrieval quality using **Ragas**. Measures context precision, "
        "faithfulness, and response relevancy. Results are traced to LangSmith."
    )
    st.page_link("pages/2_evaluation.py", label="Run evaluation", icon="📐")

with col3:
    st.markdown("### Data Ingest")
    st.markdown(
        "Load or refresh chat logs into **ChromaDB**. Run this once before "
        "using the pipeline, or after updating your source data."
    )
    st.page_link("pages/3_ingest.py", label="Ingest data", icon="⬆")

st.divider()

st.markdown("### How it works")

cols = st.columns(5)
steps = [
    ("1. Query", "You ask an analytical question about the chat logs."),
    ("2. Analyst", "RAG retrieves relevant chunks from ChromaDB. Gemini identifies patterns."),
    ("3. Writer", "Gemini drafts a structured insights report from the analyst notes."),
    ("4. Editor", "Gemini fact-checks the draft against source context and refines it."),
    ("5. Moderation", "Gemini safety check. Blocks PII or harmful content before returning."),
]
for col, (title, desc) in zip(cols, steps):
    with col:
        st.markdown(f"**{title}**")
        st.caption(desc)