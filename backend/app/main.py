import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.api.routes.pipeline import router as pipeline_router
from app.api.routes.evaluation import router as evaluation_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.apply_to_env()
    logger.info(f"Starting app in {settings.app_env} mode")
    logger.info(f"LangSmith tracing: {settings.langchain_tracing_v2}")
    logger.info(f"LangSmith project: {settings.langchain_project}")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="ChatLog Insights API",
    description="Agentic pipeline to generate insights reports from chat logs using LangGraph + Gemini",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(pipeline_router, prefix="/api")
app.include_router(evaluation_router, prefix="/api")


@app.get("/health")
def health():
    return {"status": "ok"}