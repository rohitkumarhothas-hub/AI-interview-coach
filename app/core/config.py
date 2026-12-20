import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve the backend project root independently
# of the terminal's current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

ENV_FILE = PROJECT_ROOT / ".env"

# Load the exact backend .env file.
load_dotenv(
    dotenv_path=ENV_FILE,
    override=False
)

# Gemini configuration
GEMINI_API_KEY = (
    os.getenv("GEMINI_API_KEY") or ""
).strip()

GEMINI_MODEL = (
    os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"
).strip()


def validate_gemini_config():
    """Validate Gemini configuration without exposing credentials."""

    if not ENV_FILE.exists():
        raise ValueError(
            f"Backend .env file not found: {ENV_FILE}"
        )

    if (
        not GEMINI_API_KEY
        or GEMINI_API_KEY == "PASTE_YOUR_GEMINI_API_KEY_HERE"
    ):
        raise ValueError(
            "Gemini API key is missing or invalid. "
            "Check GEMINI_API_KEY in the backend .env file."
        )

    if not GEMINI_MODEL:
        raise ValueError(
            "Gemini model configuration is missing."
        )
