import os
import logging
from openai import OpenAI
from config import config, LLMConfig

logger = logging.getLogger(__name__)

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

