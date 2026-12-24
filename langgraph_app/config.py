"""Configuration and model initialization for Second Life AI."""

import os
from pathlib import Path
from typing import Any
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
TEST_CASES_DIR = BASE_DIR / "test_cases"

# Ensure outputs directory exists
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Model configuration from environment
MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "google_genai")
PRIMARY_MODEL_NAME = os.getenv("PRIMARY_MODEL_NAME", os.getenv("MODEL_NAME", "gemini-3.5-flash-lite"))
FOLLOWUP_MODEL_1 = os.getenv("FOLLOWUP_MODEL_1", "gemini-3.6-flash")
FOLLOWUP_MODEL_2 = os.getenv("FOLLOWUP_MODEL_2", "gemini-3.5-flash")
MODEL_NAME = PRIMARY_MODEL_NAME


def get_models(role: str = "primary") -> list[Any]:
    """Initialize and return the ordered list of vision-capable chat models with temperature 0.

    - 'primary': [gemini-3.5-flash-lite, gemini-3.6-flash, gemini-3.5-flash]
    - 'followup': [gemini-3.6-flash, gemini-3.5-flash, gemini-3.5-flash-lite]

    Uses langchain.chat_models.init_chat_model for seamless multi-provider support.
    If no valid API key is present in environment, returns an empty list so nodes use safe fallbacks.
    """
    has_key = bool(
        os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("ANTHROPIC_API_KEY")
    )
    if not has_key:
        return []

    from langchain.chat_models import init_chat_model

    if role == "primary":
        model_names = [PRIMARY_MODEL_NAME, FOLLOWUP_MODEL_1, FOLLOWUP_MODEL_2]
    else:
        model_names = [FOLLOWUP_MODEL_1, FOLLOWUP_MODEL_2, PRIMARY_MODEL_NAME]

    instances = []
    for name in model_names:
        try:
            inst = init_chat_model(
                model=name,
                model_provider=MODEL_PROVIDER,
                temperature=0,
            )
            instances.append(inst)
        except Exception:
            pass

    return instances


def get_model(role: str = "primary"):
    """Get the primary or followup chat model instance, or None if offline."""
    models = get_models(role)
    return models[0] if models else None
