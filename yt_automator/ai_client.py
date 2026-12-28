
"""Gemini client with schema-validated JSON, retries and a model cascade."""

from __future__ import annotations

import logging
import random
import time
from typing import TypeVar

import httpx2
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from yt_automator.errors import AIError

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

_TRANSIENT_CODES = {408, 429, 500, 502, 503, 504}
_AUTH_CODES = {401, 403}
_TIMEOUT_MS = 120_000
_COOLDOWN_SECONDS = 600


def _is_daily_quota_error(exc: errors.APIError) -> bool:
    """Detect daily quota exhaustion, including errors returned as HTTP 503."""

    message_parts = [
        str(exc),
        str(getattr(exc, "message", "") or ""),
        str(getattr(exc, "details", "") or ""),
    ]

    message = " ".join(message_parts).lower()

    # Explicit daily quota indicators used by Gemini.
    daily_indicators = (
        "perday",
        "per_day",
        "per-day",
        "per day",
        "daily quota",
        "daily limit",
        "quota per day",
        "requests per day",
        "requests_per_day",
        "generate_requests_per_model_per_day",
        "daily request limit",
        "day quota",
    )

    if any(indicator in message for indicator in daily_indicators):
        return True

    # Also recognize messages combining quota exhaustion and daily wording.
    if "quota" in message and (
        "day" in message or "daily" in message
    ):
        return True

    return False


class AIClient:
    def __init__(
        self,
        api_key: str,
        models: tuple[str, ...],
        writer_models: tuple[str, ...] = (),
        *,
        attempts: int = 3,
        client: genai.Client | None = None,
    ):
        self.models = models
        self.writer_models = writer_models
        self.attempts = attempts

        # Models unavailable during this run.
        self.unavailable: dict[str, str] = {}

        # Temporarily overloaded models.
        self._busy_until: dict[str, float] = {}

        self._client = client or genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=_TIMEOUT_MS),
        )

    def generate(
        self,
        prompt: str,
        schema: type[T],
        *,
        temperature: float = 1.0,
        writer: bool = False,
    ) -> T:
        """Return a validated schema instance using the model cascade."""

        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            temperature=temperature,
            automatic_function_calling=(
                types.AutomaticFunctionCallingConfig(disable=True)
            ),
        )

        last_error: Exception | None = None

        wanted = dict.fromkeys(
            (self.writer_models if writer else ()) + self.models
        )

        now = time.monotonic()

        # Prefer available models over temporarily overloaded models.
        ordered_models = sorted(
            wanted,
            key=lambda m: self._busy_until.get(m, 0) > now,
        )

        for model in ordered_models:

            # Never retry a model whose daily quota is exhausted.
            if model in self.unavailable:
                logger.info(
                    "Skipping unavailable model %s: %s",
                    model,
                    self.unavailable[model],
                )
                continue

            for attempt in range(1, self.attempts + 1):

                try:
                    response = self._client.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=config,
                    )

                    return schema.model_validate_json(
                        response.text or ""
                    )

                except errors.APIError as exc:

                    last_error = exc

                    # Authentication errors must stop the process.
                    if (
                        exc.code in _AUTH_CODES
                        or "API key not valid" in str(exc)
                    ):
                        raise AIError(
                            f"Gemini rejected the API key or project: {exc}"
                        ) from exc

                    # Retired or unavailable models.
                    if exc.code == 404:
                        self.unavailable[model] = (
                            "model not found or retired; update the model list"
                        )

                        logger.warning(
                            "Model %s not found. Skipping permanently.",
                            model,
                        )
                        break

                    # IMPORTANT:
                    # Detect daily quota exhaustion on BOTH HTTP 429 and 503.
                    if (
                        exc.code in {429, 503}
                        and _is_daily_quota_error(exc)
                    ):
                        self.unavailable[model] = (
                            "Gemini daily quota exhausted"
                        )

                        logger.warning(
                            "Model %s: daily Gemini quota exhausted "
                            "(HTTP %s). Switching to the next model.",
                            model,
                            exc.code,
                        )

                        # Do not waste attempts on this model.
                        break

                    # Other non-transient API errors.
                    if exc.code not in _TRANSIENT_CODES:
                        logger.warning(
                            "Model %s failed (%s); trying the next model",
                            model,
                            exc.code,
                        )
                        break

                    reason = f"HTTP {exc.code}"

                except (httpx2.HTTPError, ValidationError) as exc:

                    last_error = exc
                    reason = type(exc).__name__

                logger.warning(
                    "Model %s attempt %d/%d failed: %s",
                    model,
                    attempt,
                    self.attempts,
                    reason,
                )

                # Stop retrying models that repeatedly hang.
                hung = (
                    reason == "HTTP 504"
                    or isinstance(
                        last_error,
                        httpx2.TimeoutException,
                    )
                )

                if attempt == self.attempts or hung:

                    self._busy_until[model] = (
                        time.monotonic() + _COOLDOWN_SECONDS
                    )

                    break

                # Retry temporary errors with exponential backoff.
                # Daily quota errors never reach this section.
                pause = (
                    20 * attempt
                    if reason == "HTTP 429"
                    else 2 ** attempt
                )

                time.sleep(
                    pause + random.uniform(0, 2)
                )  # noqa: S311

        raise AIError(
            f"All Gemini models failed. Last error: {last_error}"
        ) from last_error

    def missing_models(self) -> list[str]:
        """Configured models that the API key cannot use."""

        available = {
            (m.name or "").removeprefix("models/")
            for m in self._client.models.list()
        }

        return [
            m
            for m in dict.fromkeys(
                self.models + self.writer_models
            )
            if m not in available
        ]
