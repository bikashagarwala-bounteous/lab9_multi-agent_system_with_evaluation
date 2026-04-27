import os
from pydantic_settings import BaseSettings
from functools import lru_cache
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseSettings):
    google_api_key: str = ""
    langchain_api_key: str = ""
    langchain_tracing_v2: str = "false"
    langchain_project: str = "chatlog-insights"

    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "chat_logs"

    app_env: str = "development"
    log_level: str = "INFO"

    gemini_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"

    class Config:
        env_file = ".env"
        extra = "ignore"

    def apply_to_env(self):
        """Push LangSmith vars into os.environ so LangGraph picks them up."""
        os.environ["LANGCHAIN_API_KEY"] = self.langchain_api_key
        os.environ["LANGCHAIN_TRACING_V2"] = self.langchain_tracing_v2
        os.environ["LANGCHAIN_PROJECT"] = self.langchain_project
        os.environ["GOOGLE_API_KEY"] = self.google_api_key


@lru_cache
def get_settings() -> Settings:
    return Settings()