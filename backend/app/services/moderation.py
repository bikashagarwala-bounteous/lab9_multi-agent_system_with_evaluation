from dataclasses import dataclass
from google.genai import types
from langsmith import traceable

from app.services.embeddings import get_genai_client
from app.core.config import get_settings


@dataclass
class ModerationResult:
    passed: bool
    reason: str


MODERATION_PROMPT = """You are a content moderation system for a business analytics platform.

Review the following generated report and determine if it is appropriate for business use.

Flag as FAILED only if the content:
- Contains sensitive personal data (names, emails, phone numbers of real individuals)
- Includes harmful, offensive, or discriminatory language
- Makes legally problematic claims

Report to review:
{content}

Respond in this exact format:
RESULT: PASSED or FAILED
REASON: one sentence explaining your decision"""


@traceable(name="gemini_moderation", tags=["moderation", "guardrail"])
def moderate_content(content: str) -> ModerationResult:
    settings = get_settings()
    client = get_genai_client()

    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=[MODERATION_PROMPT.format(content=content)],
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=1024,
        ),
    )

    text = response.text.strip()
    lines = text.split("\n")

    passed = True
    reason = "Content is appropriate for business use."

    for line in lines:
        if line.startswith("RESULT:"):
            passed = "PASSED" in line.upper()
        elif line.startswith("REASON:"):
            reason = line.replace("REASON:", "").strip()

    return ModerationResult(passed=passed, reason=reason)