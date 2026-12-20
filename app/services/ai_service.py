import os
import time

from google import genai
from google.genai import types

from app.core.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    validate_gemini_config,
)


class GeminiAIService:

    # Two total attempts per model.
    MAX_RETRIES_PER_MODEL = 2

    # HTTP timeout in milliseconds.
    REQUEST_TIMEOUT_MS = 45000

    RETRY_DELAY_SECONDS = 2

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
        "529",
    )

    MODEL_NOT_FOUND_CODES = (
        "404",
        "NOT_FOUND",
        "MODEL_NOT_FOUND",
    )

    def __init__(self):

        validate_gemini_config()

        self.client = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=types.HttpOptions(
                timeout=self.REQUEST_TIMEOUT_MS,
                retry_options=types.HttpRetryOptions(
                    attempts=1,
                ),
            ),
        )

        self.model = GEMINI_MODEL

        fallback_models = os.getenv(
            "GEMINI_FALLBACK_MODELS",
            "gemini-3.8-flash,gemini-3.5-flash,gemini-3.1-flash-lite",
        )

        configured_fallbacks = [
            model.strip()
            for model in fallback_models.split(",")
            if model.strip()
        ]

        self.models = list(
            dict.fromkeys(
                [self.model] + configured_fallbacks
            )
        )

        print("\nGemini AI service initialized.")
        print("Primary model:", self.model)
        print("Fallback models:", configured_fallbacks)
        print(
            "HTTP timeout:",
            self.REQUEST_TIMEOUT_MS / 1000,
            "seconds",
        )
        print(
            "SDK automatic retries: Disabled"
        )
        print(
            "Application attempts per model:",
            self.MAX_RETRIES_PER_MODEL,
        )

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
                self.MAX_RETRIES_PER_MODEL + 1,
            ):

                try:

                    print(
                        f"Request attempt "
                        f"{attempt}/{self.MAX_RETRIES_PER_MODEL}"
                    )

                    request_started = time.perf_counter()

                    try:
                        response = self.client.models.generate_content(
                            model=model_name,
                            contents=prompt,
                            config=types.GenerateContentConfig(
                                response_mime_type="application/json",
                                temperature=0.3,
                            ),
                        )
                    finally:
                        elapsed = (
                            time.perf_counter() - request_started
                        )

                        print(
                            f"GEMINI_REQUEST_TIMING: "
                            f"{model_name}, "
                            f"attempt {attempt}: "
                            f"{elapsed:.2f}s"
                        )

                    if not response.text or not response.text.strip():
                        raise ValueError(
                            f"Gemini model {model_name} "
                            "returned an empty response."
                        )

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

                    print(
                        f"Gemini error on {model_name}: "
                        f"{error_message}"
                    )

                    if model_missing:
                        print(
                            f"Model {model_name} unavailable. "
                            "Moving to next model."
                        )
                        break

                    if not temporary:
                        raise RuntimeError(
                            f"Gemini request failed using "
                            f"{model_name}: {error_message}"
                        ) from error

                    if attempt < self.MAX_RETRIES_PER_MODEL:

                        print(
                            f"Retrying {model_name} in "
                            f"{self.RETRY_DELAY_SECONDS} seconds..."
                        )

                        time.sleep(self.RETRY_DELAY_SECONDS)

                    else:
                        print(
                            f"{model_name} failed after "
                            f"{self.MAX_RETRIES_PER_MODEL} attempts."
                        )

            if model_index < len(self.models) - 1:
                print(
                    "Switching to next model:",
                    self.models[model_index + 1],
                )

        error_summary = "\n".join(errors[-10:])

        raise RuntimeError(
            "All configured Gemini models failed.\n"
            "Check Google API availability, quota, "
            "model access, and billing.\n"
            f"Models attempted: {', '.join(self.models)}\n"
            f"Errors:\n{error_summary}"
        )


gemini_service = GeminiAIService()
