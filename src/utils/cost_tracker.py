import logging
import threading
from typing import Dict, Any, List

log = logging.getLogger("doc_agent.cost_tracker")

# OpenRouter rates per 1M tokens (Prompt / Completion) in USD
OPENROUTER_PRICING = {
    "openai/gpt-4o-mini": {"prompt": 0.15 / 1e6, "completion": 0.60 / 1e6},
    "deepseek/deepseek-v4-flash": {"prompt": 0.07 / 1e6, "completion": 0.17 / 1e6},
    "google/gemini-2.5-flash": {"prompt": 0.30 / 1e6, "completion": 2.50 / 1e6},
    "deepseek/deepseek-chat": {"prompt": 0.26 / 1e6, "completion": 1.03 / 1e6},
    "qwen/qwen-2.5-72b-instruct": {"prompt": 0.12 / 1e6, "completion": 0.36 / 1e6},
    "nvidia/nemotron-3.5-lightning:free": {"prompt": 0.0 / 1e6, "completion": 0.0 / 1e6},
    # Only a fallback: the billed cost OpenRouter returns with each response overrides this table.
    "z-ai/glm-5.3-flash": {"prompt": 0.023 / 1e6, "completion": 1.20 / 1e6},  # OpenRouter list 2026-10-12 (was 0.15/0.50 on 10-06)
    "google/gemini-3.8-flash": {"prompt": 0.75 / 1e6, "completion": 3.75 / 1e6},
    # OpenRouter list prices checked 2026-10-06
    "google/gemini-3.5-flash": {"prompt": 1.50 / 1e6, "completion": 9.00 / 1e6},
    "google/gemini-3.5-flash-lite": {"prompt": 0.30 / 1e6, "completion": 2.50 / 1e6},
    "qwen/qwen3.8-flash": {"prompt": 0.15 / 1e6, "completion": 0.47 / 1e6},
    # Candidates checked 2026-10-12/13 (OpenRouter list)
    "qwen/qwen3.7-flash": {"prompt": 0.03 / 1e6, "completion": 0.13 / 1e6},
    "openai/gpt-6-luna": {"prompt": 0.10 / 1e6, "completion": 0.50 / 1e6},
    "anthropic/claude-haiku-5.5": {"prompt": 0.10 / 1e6, "completion": 0.50 / 1e6},
    "openai/gpt-4o": {"prompt": 2.50 / 1e6, "completion": 10.00 / 1e6},
    # Evaluation-judge candidates checked 2026-10-16 (OpenRouter list)
    "qwen/qwen3.8-omni-flash": {"prompt": 0.15 / 1e6, "completion": 0.47 / 1e6},
    "openai/gpt-6-luna-pro": {"prompt": 0.10 / 1e6, "completion": 0.50 / 1e6},
    "openai/gpt-6.1-sol": {"prompt": 2.00 / 1e6, "completion": 10.00 / 1e6},
    "anthropic/claude-sonnet-5.5": {"prompt": 2.00 / 1e6, "completion": 10.00 / 1e6},
    "mistralai/mistral-large-4-0": {"prompt": 0.68 / 1e6, "completion": 2.09 / 1e6},
    # Common aliases mapped to prevent KeyErrors
    "qwen/qwen-3.8-flash": {"prompt": 0.15 / 1e6, "completion": 0.47 / 1e6},
    "google/gemini-2.0-flash-001": {"prompt": 0.10 / 1e6, "completion": 0.40 / 1e6},
}

# Models offered in the UI dropdowns: the defaults and the candidates tested in the thesis (Oct 2026).
# Any other OpenRouter model ID can be typed in the UI or passed on the CLI / MCP.
AVAILABLE_MODELS: List[str] = [
    "z-ai/glm-5.3-flash",            # answering (default)
    "google/gemini-3.8-flash",       # judge, CMCI (default)
    "openai/gpt-6-luna",             # figure descriptions (default)
    "qwen/qwen3.8-omni-flash",       # correctness judge, image check (default)
    "google/gemini-3.5-flash-lite",
    "anthropic/claude-haiku-5.5",
    "anthropic/claude-sonnet-5.5",
    "openai/gpt-6.1-sol",
    "openai/gpt-6-luna-pro",
    "qwen/qwen3.8-flash",
    "mistralai/mistral-large-4-0",
    "openai/gpt-4o",
]

MODEL_ALIASES = {
    "qwen/qwen-3.8-flash": "qwen/qwen3.8-flash",
    "qwen-3.8-flash": "qwen/qwen3.8-flash",
    "qwen3.8-flash": "qwen/qwen3.8-flash",
    "glm-5.3-flash": "z-ai/glm-5.3-flash",
    "gemini-3.8-flash": "google/gemini-3.8-flash",
}

_PRICE_CACHE = "data/.cache/openrouter_prices.json"
_live_prices = None


def _openrouter_price(model: str):
    """List price of any OpenRouter model ({"prompt", "completion"} per token), from OpenRouter's public
    model list, cached on disk for 7 days; None if unavailable. Used for models missing from the table,
    so a model chosen by the user is priced correctly (some providers do not report the billed cost)."""
    global _live_prices
    if _live_prices is None:
        import json
        import os
        import time
        _live_prices = {}
        try:
            if os.path.exists(_PRICE_CACHE) and time.time() - os.path.getmtime(_PRICE_CACHE) < 7 * 86400:
                _live_prices = json.load(open(_PRICE_CACHE, encoding="utf-8"))
            else:
                import urllib.request
                data = json.loads(urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=20).read())["data"]
                _live_prices = {m["id"]: {"prompt": float((m.get("pricing") or {}).get("prompt") or 0),
                                          "completion": float((m.get("pricing") or {}).get("completion") or 0)} for m in data}
                os.makedirs(os.path.dirname(_PRICE_CACHE), exist_ok=True)
                json.dump(_live_prices, open(_PRICE_CACHE, "w", encoding="utf-8"))
        except Exception as e:
            log.warning("OpenRouter price list unavailable (%s)", e)
    return _live_prices.get(model)


def normalize_model_name(model_name: str) -> str:
    """Normalizes model names, correcting typos, hyphens, and aliases."""
    if not model_name:
        return "z-ai/glm-5.3-flash"
    clean = model_name.strip()
    return MODEL_ALIASES.get(clean, clean)


class CostTracker:
    """Tracks LLM API calls, token counts, and USD costs per execution run."""

    def __init__(self):
        # Calls may be logged from several threads (concurrent figure descriptions)
        self._lock = threading.RLock()
        self.reset()

    def reset(self):
        self.api_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.total_cost_usd = 0.0      # nominal: cost of every call the method makes (incl. cache hits)
        self.billed_cost_usd = 0.0     # only calls actually sent to the API in this run
        self.cached_calls = 0
        self.call_history = []

    def log_call(self, model: str, usage: Any, stage_name: str = "Unknown", query_ids: list = None,
                 query_id: str = None, cached: bool = False):
        """Thread-safe entry point; see _log_call."""
        with self._lock:
            return self._log_call(model, usage, stage_name=stage_name, query_ids=query_ids,
                                  query_id=query_id, cached=cached)

    def _log_call(self, model: str, usage: Any, stage_name: str = "Unknown", query_ids: list = None,
                  query_id: str = None, cached: bool = False):
        """Records one LLM call. Cache hits (cached=True) count towards the nominal cost of the
        method but not towards the billed cost of this run."""
        self.api_calls += 1
        if cached:
            self.cached_calls += 1
        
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

        norm_model = normalize_model_name(model)
        pricing = OPENROUTER_PRICING.get(norm_model) or _openrouter_price(norm_model)
        if pricing is None:
            log.warning("No price known for model '%s'; using gpt-4o-mini prices as an estimate.", norm_model)
            pricing = OPENROUTER_PRICING["openai/gpt-4o-mini"]
        cost = (p_tokens * pricing["prompt"]) + (c_tokens * pricing["completion"])
        # OpenRouter returns the billed cost with each response; it is exact (incl. reasoning
        # tokens and price changes), so it overrides the static price table when present
        reported = usage.get("cost") if isinstance(usage, dict) else getattr(usage, "cost", None)
        if isinstance(reported, (int, float)) and reported > 0:
            cost = float(reported)

        self.prompt_tokens += p_tokens
        self.completion_tokens += c_tokens
        self.total_tokens += t_tokens
        self.total_cost_usd += cost
        if not cached:
            self.billed_cost_usd += cost

        # Extract attributed query IDs
        q_targets = []
        if query_id:
            q_targets = [str(query_id)]
        elif query_ids:
            q_targets = [str(q) for q in query_ids if q]

        record = {
            "stage": stage_name,
            "model": norm_model,
            "prompt_tokens": p_tokens,
            "completion_tokens": c_tokens,
            "total_tokens": t_tokens,
            "cost_usd": cost,
            "cached": cached,
            "query_ids": q_targets,
        }
        self.call_history.append(record)

        log.info(
            "[%s] %s #%d (%s) | Tokens: %d (P: %d, C: %d) | Cost: $%.6f | Queries: %s",
            stage_name,
            "Cache hit (not billed)" if cached else "API Call",
            self.api_calls,
            norm_model,
            t_tokens,
            p_tokens,
            c_tokens,
            cost,
            q_targets if q_targets else "all"
        )

    def get_detailed_breakdown(self) -> Dict[str, Any]:
        """Aggregate call_history into per-stage, per-model, and per-query summaries."""
        by_stage: Dict[str, Dict[str, Any]] = {}
        by_model: Dict[str, Dict[str, Any]] = {}
        by_query: Dict[str, Dict[str, Any]] = {}

        for record in self.call_history:
            stage = record.get("stage", "Unknown")
            model = record.get("model", "Unknown")
            cost = record.get("cost_usd", 0.0)
            p_tok = record.get("prompt_tokens", 0)
            c_tok = record.get("completion_tokens", 0)
            t_tok = record.get("total_tokens", 0)
            q_targets = record.get("query_ids") or []

            # Per-stage
            if stage not in by_stage:
                by_stage[stage] = {
                    "cost_usd": 0.0,
                    "api_calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                }
            by_stage[stage]["cost_usd"] += cost
            by_stage[stage]["api_calls"] += 1
            by_stage[stage]["prompt_tokens"] += p_tok
            by_stage[stage]["completion_tokens"] += c_tok
            by_stage[stage]["total_tokens"] += t_tok

            # Per-model
            if model not in by_model:
                by_model[model] = {
                    "cost_usd": 0.0,
                    "api_calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                }
            by_model[model]["cost_usd"] += cost
            by_model[model]["api_calls"] += 1
            by_model[model]["prompt_tokens"] += p_tok
            by_model[model]["completion_tokens"] += c_tok
            by_model[model]["total_tokens"] += t_tok

            # Per-query attribution (split proportionally among queries in the call)
            if q_targets:
                n_q = len(q_targets)
                q_cost = cost / n_q
                q_t_tok = t_tok / n_q
                q_p_tok = p_tok / n_q
                q_c_tok = c_tok / n_q
                for qid in q_targets:
                    if qid not in by_query:
                        by_query[qid] = {
                            "cost_usd": 0.0,
                            "api_calls": 0,
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0,
                        }
                    by_query[qid]["cost_usd"] += q_cost
                    by_query[qid]["api_calls"] += 1
                    by_query[qid]["prompt_tokens"] += int(q_p_tok)
                    by_query[qid]["completion_tokens"] += int(q_c_tok)
                    by_query[qid]["total_tokens"] += int(q_t_tok)

        for s in by_stage.values():
            s["cost_usd"] = round(s["cost_usd"], 6)
        for m in by_model.values():
            m["cost_usd"] = round(m["cost_usd"], 6)
        for q in by_query.values():
            q["cost_usd"] = round(q["cost_usd"], 6)

        return {
            "by_stage": by_stage,
            "by_model": by_model,
            "by_query": by_query,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "total_api_calls": self.api_calls,
            "total_cost_usd": round(self.total_cost_usd, 6),
        }

    def get_summary(self) -> Dict[str, Any]:
        detailed = self.get_detailed_breakdown()
        return {
            "total_api_calls": self.api_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "billed_cost_usd": round(self.billed_cost_usd, 6),
            "cached_api_calls": self.cached_calls,
            "breakdown": self.call_history,
            "by_stage": detailed["by_stage"],
            "by_model": detailed["by_model"],
            "by_query": detailed["by_query"],
        }

# Global singleton tracker instance
tracker = CostTracker()