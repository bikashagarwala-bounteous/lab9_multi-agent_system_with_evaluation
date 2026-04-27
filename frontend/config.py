import os
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
LANGSMITH_PROJECT_URL = os.getenv("LANGSMITH_PROJECT_URL", "https://smith.langchain.com")

PRESET_QUERIES = [
    "What are the most common issues users reported this week?",
    "Summarize the billing-related complaints and their resolution status.",
    "Which product areas have the most negative sentiment?",
    "What feature requests or improvements did users ask for?",
    "How are API integration issues being handled by support?",
]