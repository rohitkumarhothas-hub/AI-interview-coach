import os
import time
import random

from google import genai
from google.genai import types

from app.core.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    validate_gemini_config,
)


class GeminiAIService:

    # Two attempts per model, then automatically switch models.
    MAX_RETRIES_PER_MODEL = 2

    INITIAL_RETRY_DELAY = 1.5
    MAX_RETRY_DELAY = 4

    TEMPORARY_ERROR_CODES = (
        "503",
        "UNAVAILABLE",
        "429",
        "RESOURCE_EXHAUSTED",
        "500",
        "INTERNAL",
        "502",
        "504",
        "DEADLINE_EXCEEDED",
        "408",
        "TIMEOUT",
    )

    MODEL_NOT_FOUND_CODES = (
        "404",
        "NOT_FOUND",
        "MODEL_NOT_FOUND",
    )

    def __init__(self):

        validate_gemini_config()

        self.client = genai.Client(
            api_key=GEMINI_API_KEY
        )

        self.model = GEMINI_MODEL

        fallback_models = os.getenv(
            "GEMINI_FALLBACK_MODELS",
            "gemini-3.8-flash,gemini-3.5-flash",
        )

        configured_fallbacks = [
            model.strip()
            for model in fallback_models.split(",")
            if model.strip()
        ]

        # Preserve order and remove duplicate model names.
        self.models = list(
            dict.fromkeys(
                [self.model] + configured_fallbacks
            )
        )

        print("\nGemini AI service initialized.")
        print(f"Primary model: {self.model}")
        print(f"Fallback models: {configured_fallbacks}")

    def _is_temporary_error(self, message: str) -> bool:

        return any(
            code in message
            for code in self.TEMPORARY_ERROR_CODES
        )

    def _is_model_not_found(self, message: str) -> bool:

        return any(
            code in message
            for code in self.MODEL_NOT_FOUND_CODES
        )

    def generate_content(self, prompt: str) -> str:

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                "Gemini prompt cannot be empty."
            )

        errors = []

        for model_index, model_name in enumerate(self.models):

            print(
                f"\nTrying Gemini model "
                f"{model_index + 1}/{len(self.models)}: "
                f"{model_name}"
            )

            for attempt in range(
                1,
                self.MAX_RETRIES_PER_MODEL + 1
            ):

                try:

                    print(
                        f"Gemini request attempt "
                        f"{attempt}/"
                        f"{self.MAX_RETRIES_PER_MODEL}"
                    )

                    response = self.client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            temperature=0.3,
                        ),
                    )

                    if not response.text or not response.text.strip():

                        raise ValueError(
                            f"Gemini model {model_name} "
                            "returned an empty response."
                        )

                    # Remember the model that successfully responded.
                    self.model = model_name

                    print(
                        f"SUCCESS: Gemini response generated "
                        f"using {model_name}."
                    )

                    return response.text.strip()

                except Exception as error:

                    error_message = str(error)
                    normalized_error = error_message.upper()

                    errors.append(
                        f"{model_name}, attempt {attempt}: "
                        f"{error_message}"
                    )

                    temporary = self._is_temporary_error(
                        normalized_error
                    )

                    model_missing = self._is_model_not_found(
                        normalized_error
                    )

                    if not temporary and not model_missing:

                        raise RuntimeError(
                            f"Gemini request failed using "
                            f"{model_name}: {error_message}"
                        ) from error

                    if model_missing:

                        print(
                            f"Model {model_name} is unavailable "
                            "or not accessible. Switching model."
                        )
                        break

                    if attempt < self.MAX_RETRIES_PER_MODEL:

                        delay = min(
                            self.INITIAL_RETRY_DELAY
                            * (2 ** (attempt - 1)),
                            self.MAX_RETRY_DELAY,
                        )

                        delay += random.uniform(0, 0.5)

                        print(
                            f"Temporary Gemini error on "
                            f"{model_name}: {error_message}"
                        )

                        print(
                            f"Retrying this model in "
                            f"{delay:.2f} seconds..."
                        )

                        time.sleep(delay)

                    else:

                        print(
                            f"Model {model_name} failed after "
                            f"{self.MAX_RETRIES_PER_MODEL} attempts."
                        )

            # If a model failed, continue with the next model.
            if model_index < len(self.models) - 1:

                print(
                    f"Switching from {model_name} "
                    f"to {self.models[model_index + 1]}..."
                )

        error_summary = "\n".join(errors[-6:])

        raise RuntimeError(
            "All configured Gemini models failed. "
            "This may be a temporary Google API availability, "
            "quota, model-access, or service issue.\n"
            f"Models attempted: {', '.join(self.models)}\n"
            f"Recent errors:\n{error_summary}"
        )


gemini_service = GeminiAIService()
