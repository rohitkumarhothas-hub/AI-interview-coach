import os
from dotenv import load_dotenv

# Load environment variables from the .env file
load_dotenv()

# Gemini API configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)


def validate_gemini_config():
    """
    Check whether the Gemini API key is configured.
    """
    if not GEMINI_API_KEY or GEMINI_API_KEY == "PASTE_YOUR_GEMINI_API_KEY_HERE":
        raise ValueError(
            "Gemini API key is missing. Please configure it in the .env file."
        )