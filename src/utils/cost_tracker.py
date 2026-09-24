import logging
from typing import Dict, Any

log = logging.getLogger("doc_agent.cost_tracker")

# OpenRouter rates per 1M tokens (Prompt / Completion) in USD
OPENROUTER_PRICING = {
    "openai/gpt-4o-mini": {"prompt": 0.15 / 1e6, "completion": 0.60 / 1e6},
    "deepseek/deepseek-v4-flash": {"prompt": 0.07 / 1e6, "completion": 0.17 / 1e6},
    "google/gemini-2.5-flash": {"prompt": 0.30 / 1e6, "completion": 2.50 / 1e6},
    "deepseek/deepseek-chat": {"prompt": 0.26 / 1e6, "completion": 1.03 / 1e6},
    "qwen/qwen-2.5-72b-instruct": {"prompt": 0.12 / 1e6, "completion": 0.36 / 1e6},
    "nvidia/nemotron-3.5-lightning:free": {"prompt": 0.0 / 1e6, "completion": 0.0 / 1e6},
    "z-ai/glm-5.3-flash": {"prompt": 0.075 / 1e6, "completion": 0.25 / 1e6},
    "google/gemini-3.8-flash": {"prompt": 0.75 / 1e6, "completion": 3.75 / 1e6},
    "google/gemini-2.0-flash-001": {"prompt": 0.10 / 1e6, "completion": 0.40 / 1e6},
    "qwen/qwen-3.8-flash": {"prompt": 0.16 / 1e6, "completion": 0.47 / 1e6},
}

class CostTracker:
    """Tracks LLM API calls, token counts, and USD costs per execution run."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.api_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.total_cost_usd = 0.0
        self.call_history = []

    def log_call(self, model: str, usage: Any, stage_name: str = "Unknown"):
        self.api_calls += 1
        
        p_tokens, c_tokens, t_tokens = 0, 0, 0
        
        if usage is not None:
            if isinstance(usage, dict):
                p_tokens = usage.get("prompt_tokens", 0)
                c_tokens = usage.get("completion_tokens", 0)
                t_tokens = usage.get("total_tokens", p_tokens + c_tokens)
            else:
                p_tokens = getattr(usage, "prompt_tokens", 0)
                c_tokens = getattr(usage, "completion_tokens", 0)
                t_tokens = getattr(usage, "total_tokens", p_tokens + c_tokens)

        if model not in OPENROUTER_PRICING:
            log.warning(
                "Model '%s' not found in OPENROUTER_PRICING. Falling back to default gpt-4o-mini pricing.",
                model
            )
            pricing = OPENROUTER_PRICING["openai/gpt-4o-mini"]
        else:
            pricing = OPENROUTER_PRICING[model]
        cost = (p_tokens * pricing["prompt"]) + (c_tokens * pricing["completion"])

        self.prompt_tokens += p_tokens
        self.completion_tokens += c_tokens
        self.total_tokens += t_tokens
        self.total_cost_usd += cost

        record = {
            "stage": stage_name,
            "model": model,
            "prompt_tokens": p_tokens,
            "completion_tokens": c_tokens,
            "total_tokens": t_tokens,
            "cost_usd": cost,
        }
        self.call_history.append(record)

        log.info(
            "[%s] API Call #%d (%s) | Tokens: %d (P: %d, C: %d) | Cost: $%.6f",
            stage_name,
            self.api_calls,
            model,
            t_tokens,
            p_tokens,
            c_tokens,
            cost,
        )

    def get_summary(self) -> Dict[str, Any]:
        return {
            "total_api_calls": self.api_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "breakdown": self.call_history,
        }

# Global singleton tracker instance
tracker = CostTracker()