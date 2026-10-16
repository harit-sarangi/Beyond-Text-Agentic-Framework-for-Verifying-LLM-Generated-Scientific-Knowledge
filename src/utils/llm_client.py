import os
import logging
from openai import OpenAI
from config import config, LLMConfig

logger = logging.getLogger(__name__)

class FatalAPIError(RuntimeError):
    """The API refuses all calls (invalid key, spending limit, no credits): continuing would only
    produce judge errors and a misleading report (finding F60), so runs stop."""


_FATAL_MARKERS = ("key limit exceeded", "insufficient credits", "insufficient_quota", "invalid api key",
                  "no auth credentials", "user not found")


def raise_if_fatal(e: Exception) -> None:
    """Re-raises `e` as FatalAPIError when it means that no further API call can succeed."""
    if isinstance(e, FatalAPIError):
        raise e
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    text = str(e).lower()
    if status in (401, 402, 403) or any(m in text for m in _FATAL_MARKERS):
        raise FatalAPIError(f"API refused the call ({status}): {str(e)[:300]}") from e


class LLMClientFactory:
    """Centralized factory for creating configured OpenAI/OpenRouter API clients."""

    @staticmethod
    def create(llm_config: LLMConfig = None, timeout: float = None) -> OpenAI:
        cfg = llm_config or config.llm
        api_key = cfg.api_key
        base_url = cfg.base_url

        if not api_key:
            raise ValueError(
                "API Key is missing in environment! Please set OPENROUTER_API_KEY or OPENAI_API_KEY."
            )

        client_timeout = timeout if timeout is not None else cfg.reasoning_timeout

        kwargs = {
            "api_key": api_key,
            "base_url": base_url,
            "timeout": client_timeout,
            "default_headers": {
                "HTTP-Referer": "https://github.com/academic-research",
                "X-Title": "MultiModal-Thesis-Framework"
            }
        }

        return OpenAI(**kwargs)

