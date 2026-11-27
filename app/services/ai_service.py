from google import genai

from app.core.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    validate_gemini_config
)


class GeminiAIService:

    def __init__(self):
        validate_gemini_config()

        self.client = genai.Client(
            api_key=GEMINI_API_KEY
        )

        self.model = GEMINI_MODEL

    def generate_content(self, prompt: str) -> str:
        """
        Send a prompt to Gemini and return its response.
        """

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt
            )

            if not response.text:
                raise ValueError(
                    "Gemini returned an empty response."
                )

            return response.text.strip()

        except Exception as error:
            raise RuntimeError(
                f"Gemini AI generation failed: {error}"
            ) from error


# Create a reusable service instance
gemini_service = GeminiAIService()