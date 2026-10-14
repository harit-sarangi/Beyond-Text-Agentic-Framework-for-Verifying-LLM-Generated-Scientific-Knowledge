import os
import sqlite3
import hashlib
import json
import time
from typing import Optional

_WRITE_FAILURES = 0   # process-wide count of cache writes that failed after all retries


def run_seed() -> int:
    """Repeat number of the current run (env RUN_SEED, CLI --repeat; 0 = the normal run).

    Cached answers are deterministic, so re-running a configuration would only replay the cache.
    For repeated runs (E7) the pipeline's own calls (answering, judging, the agents' looks) use a
    cache namespace per repeat, so each repeat asks the models again; extraction, figure
    descriptions and evaluation stay shared, so every repeat is scored the same way."""
    try:
        return int(os.getenv("RUN_SEED", "0") or 0)
    except ValueError:
        return 0


class LLMCache:
    """SQLite-backed persistent cache for LLM queries.

    Many threads (and parallel processes, run_parallel.py) read and write it at once: busy errors
    are retried with a long timeout (WAL mode is not used: the repo is also run from WSL on /mnt/d,
    where SQLite's shared-memory WAL is unreliable). A write that still fails is reported, never
    silently skipped: a missing entry makes a re-run ask the model again, and the
    new answer can differ (seen on 2026-10-12: 15 of 364 calls missing, 3 of 77 answers changed).
    """

    def __init__(self, db_path: str = "data/.cache/llm_cache.db", per_repeat: bool = False):
        """per_repeat: keys depend on the repeat number (run_seed) — for the pipeline's own calls.
        Repeat 0 uses the plain keys, so normal runs and all earlier cache entries are unchanged."""
        self.db_path = db_path
        self.per_repeat = per_repeat
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path, timeout=30.0) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    timestamp REAL
                )
                """
            )
            conn.commit()

    def _hash_req(self, serialized_req: str) -> str:
        seed = run_seed() if self.per_repeat else 0
        if seed:
            serialized_req = f"repeat={seed}|" + serialized_req
        return hashlib.sha256(serialized_req.encode("utf-8")).hexdigest()

    def get(self, serialized_req: str) -> Optional[str]:
        key = self._hash_req(serialized_req)
        if os.getenv("LLM_CACHE_DEBUG"):   # diagnostics: record every request (F61)
            with open(os.getenv("LLM_CACHE_DEBUG"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "req": serialized_req}) + "\n")
        for attempt in range(5):
            try:
                with sqlite3.connect(self.db_path, timeout=30.0) as conn:
                    row = conn.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
                    return row[0] if row else None
            except sqlite3.OperationalError:
                time.sleep(0.2 * (attempt + 1))
        return None

    def set(self, serialized_req: str, value: str):
        global _WRITE_FAILURES
        key = self._hash_req(serialized_req)
        for attempt in range(5):
            try:
                with sqlite3.connect(self.db_path, timeout=30.0) as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO cache (key, value, timestamp) VALUES (?, ?, ?)",
                        (key, value, time.time()),
                    )
                    conn.commit()
                return
            except sqlite3.OperationalError as e:
                last = e
                time.sleep(0.2 * (attempt + 1))
        _WRITE_FAILURES += 1
        print(f"  [cache] WARNING: could not save an LLM response ({last}); a re-run will call the model again")