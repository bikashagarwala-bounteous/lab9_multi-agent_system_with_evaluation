import uuid
import logging
from contextlib import contextmanager
from langsmith import traceable

from app.core.config import get_settings

logger = logging.getLogger(__name__)


def _build_gemini_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI
    settings = get_settings()
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        temperature=0.0,
    )


def _build_gemini_embeddings():
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    settings = get_settings()
    return GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=settings.google_api_key,
    )


def _extract_scores(result) -> dict:
    """
    Extract scores from ragas EvaluationResult.
    ragas 0.4.x: EvaluationResult supports result["metric_name"] -> list of floats.
    """
    metric_keys = [
        "context_precision",
        "context_utilization",
        "faithfulness",
        "answer_relevancy",
        "response_relevancy",
    ]

    try:
        scores = {}
        for key in metric_keys:
            try:
                val = result[key]
            except KeyError:
                continue
            scores[key] = _first_value(val)
        if scores:
            logger.info(f"Extracted scores via result[key]: {scores}")
            return scores
    except Exception as e:
        logger.warning(f"Subscript extraction failed: {e}")

    try:
        df = result.to_pandas()
        if not df.empty:
            skip = {"user_input", "retrieved_contexts", "response", "reference"}
            scores = {k: v for k, v in df.iloc[0].to_dict().items() if k not in skip}
            logger.info(f"Extracted scores via to_pandas: {scores}")
            return scores
    except Exception as e:
        logger.warning(f"to_pandas extraction failed: {e}")

    try:
        scores = {k: (v[0] if isinstance(v, list) else v) for k, v in result}
        if scores:
            logger.info(f"Extracted scores via iteration: {scores}")
            return scores
    except Exception as e:
        logger.warning(f"Iteration extraction failed: {e}")

    logger.error("Could not extract scores from ragas result")
    return {}


def _first_value(val):
    if isinstance(val, list):
        return val[0] if val else None
    return val


@contextmanager
def _ragas_empty_trace_guard():
    """
    Ragas 0.4.3 can raise IndexError while building EvaluationResult when
    scores exist but callback traces are empty. Keep scores and skip traces.
    """
    import ragas.callbacks as ragas_callbacks
    import ragas.dataset_schema as ragas_dataset_schema

    original_callbacks_parse = ragas_callbacks.parse_run_traces
    original_dataset_parse = ragas_dataset_schema.parse_run_traces

    def safe_parse_run_traces(traces, parent_run_id=None):
        try:
            return original_callbacks_parse(traces, parent_run_id)
        except IndexError:
            logger.warning("Ragas returned scores without callback traces; skipping trace parsing.")
            return []

    try:
        ragas_callbacks.parse_run_traces = safe_parse_run_traces
        ragas_dataset_schema.parse_run_traces = safe_parse_run_traces
        yield
    finally:
        ragas_callbacks.parse_run_traces = original_callbacks_parse
        ragas_dataset_schema.parse_run_traces = original_dataset_parse


@traceable(name="ragas_evaluation", tags=["evaluation", "ragas"])
def run_ragas_evaluation(
    query: str,
    contexts: list[str],
    response: str,
    reference: str | None = None,
) -> dict:
    run_id = str(uuid.uuid4())

    try:
        from ragas import evaluate
        from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.metrics import (
            ContextPrecision,
            ContextUtilization,
            Faithfulness,
            ResponseRelevancy,
        )
        from ragas.run_config import RunConfig
    except ImportError as e:
        raise RuntimeError(
            f"ragas import failed: {e}\n"
            "Run: pip install ragas"
        ) from e

    ragas_llm = LangchainLLMWrapper(_build_gemini_llm())
    ragas_embeddings = LangchainEmbeddingsWrapper(_build_gemini_embeddings())

    cleaned_contexts = [
        context.strip()
        for context in contexts
        if isinstance(context, str) and context.strip()
    ]
    if not cleaned_contexts:
        raise ValueError("At least one non-empty context is required.")

    cleaned_reference = reference.strip() if isinstance(reference, str) else None

    sample = SingleTurnSample(
        user_input=query,
        retrieved_contexts=cleaned_contexts,
        response=response,
        reference=cleaned_reference,
    )

    dataset = EvaluationDataset(samples=[sample])

    metrics = [
        (
            ContextPrecision(llm=ragas_llm)
            if cleaned_reference
            else ContextUtilization(llm=ragas_llm)
        ),
        Faithfulness(llm=ragas_llm),
        ResponseRelevancy(llm=ragas_llm, embeddings=ragas_embeddings),
    ]

    run_config = RunConfig(
        max_workers=1,
        max_retries=2,
        timeout=60,
    )

    with _ragas_empty_trace_guard():
        result = evaluate(
            dataset=dataset,
            metrics=metrics,
            run_config=run_config,
            show_progress=False,
        )
    scores = _extract_scores(result)

    return {
        "run_id": run_id,
        "context_precision": _safe_float(
            scores.get("context_precision")
            or scores.get("context_utilization")
            or scores.get("LLMContextPrecision")
        ),
        "faithfulness": _safe_float(scores.get("faithfulness")),
        "response_relevancy": _safe_float(
            scores.get("response_relevancy")
            or scores.get("answer_relevancy")
            or scores.get("ResponseRelevancy")
        ),
    }


def _safe_float(val) -> float | None:
    try:
        return float(val) if val is not None else None
    except (TypeError, ValueError):
        return None
