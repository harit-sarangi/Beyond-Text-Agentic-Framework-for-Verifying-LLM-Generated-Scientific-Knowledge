"""
Shows the remaining budget of the OpenRouter API key in .env (the key itself is never printed).

The key asks OpenRouter about itself (GET https://openrouter.ai/api/v1/key), so no login to the
OpenRouter website is needed. Usage:
    python check_api_budget.py
"""
import json
import os
import sys
import urllib.request

from dotenv import load_dotenv


def key_status() -> dict:
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        raise SystemExit("No OPENROUTER_API_KEY / OPENAI_API_KEY in .env")
    req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"})
    return json.load(urllib.request.urlopen(req, timeout=20)).get("data", {})


def next_reset(kind: str):
    """OpenRouter resets key limits at midnight UTC; weeks run Monday to Sunday (API docs)."""
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if kind == "daily":
        return midnight + timedelta(days=1)
    if kind == "weekly":
        return midnight + timedelta(days=7 - now.weekday())
    if kind == "monthly":
        return (midnight.replace(day=1) + timedelta(days=32)).replace(day=1)
    return None


def main():
    try:
        d = key_status()
    except Exception as e:
        print(f"Could not read the key status: {str(e)[:200]}")
        sys.exit(1)
    limit, left = d.get("limit"), d.get("limit_remaining")
    print(f"Limit:            {'none' if limit is None else f'${limit:.2f}'} ({d.get('limit_reset') or 'no reset'})")
    print(f"Remaining:        {'unlimited' if left is None else f'${left:.2f}'}")
    print(f"Spent today:      ${d.get('usage_daily', 0):.2f}")
    print(f"Spent this week:  ${d.get('usage_weekly', 0):.2f}")
    print(f"Spent this month: ${d.get('usage_monthly', 0):.2f}")
    reset = next_reset(d.get("limit_reset") or "")
    if reset:
        local = reset.astimezone()
        print(f"Next reset:       {reset:%a %Y-%m-%d %H:%M} UTC  (= {local:%a %Y-%m-%d %H:%M} local time)")
    if left is not None and left <= 0:
        print("\nThe limit is used up: API calls fail until the next reset or until the key owner raises it.")


if __name__ == "__main__":
    main()
