import streamlit as st


def render_score_card(label: str, value: float | None, help_text: str = ""):
    if value is None:
        st.metric(label=label, value="N/A", help=help_text)
        return

    score_pct = f"{value:.0%}"
    if value >= 0.75:
        delta_color = "normal"
        delta = "Good"
    elif value >= 0.5:
        delta_color = "off"
        delta = "Fair"
    else:
        delta_color = "inverse"
        delta = "Low"

    st.metric(label=label, value=score_pct, delta=delta, delta_color=delta_color, help=help_text)


def render_pipeline_steps(analyst_notes: str, draft_report: str, final_report: str):
    tab1, tab2, tab3 = st.tabs(["Analyst Notes", "Draft Report", "Final Report"])

    with tab1:
        st.markdown("**Analyst findings before writing:**")
        st.markdown(analyst_notes)

    with tab2:
        st.markdown("**First draft from the Writer agent:**")
        st.markdown(draft_report)

    with tab3:
        st.markdown("**Fact-checked and refined by the Editor agent:**")
        st.markdown(final_report)


def render_status_badge(passed: bool, label: str = "Moderation"):
    if passed:
        st.success(f"{label} passed")
    else:
        st.error(f"{label} failed")


def render_run_meta(run_id: str, retrieved_chunks: int, langsmith_url: str):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Run ID**")
        st.code(run_id[:16] + "...", language=None)
    with col2:
        st.markdown("**Chunks Retrieved**")
        st.markdown(f"`{retrieved_chunks}`")
    with col3:
        st.markdown("**LangSmith Trace**")
        if langsmith_url:
            st.markdown(f"[Open trace]({langsmith_url})")
        else:
            st.markdown(f"[Open project]({langsmith_url})")


def render_eval_scores(context_precision, faithfulness, response_relevancy):
    col1, col2, col3 = st.columns(3)
    with col1:
        render_score_card(
            "Context Precision",
            context_precision,
            "How relevant are the retrieved chunks to the query?",
        )
    with col2:
        render_score_card(
            "Faithfulness",
            faithfulness,
            "Is the response grounded in the retrieved context?",
        )
    with col3:
        render_score_card(
            "Response Relevancy",
            response_relevancy,
            "Does the response actually answer the query?",
        )


def render_backend_offline():
    st.error(
        "Backend is not reachable. Start the API server with:\n\n"
        "```bash\nuvicorn app.main:app --reload --port 8000\n```",
    )