import os
import sqlite3
import hashlib
import json
import time
from typing import Optional

class LLMCache:
    """SQLite-backed persistent cache for LLM queries."""

    def __init__(self, db_path: str = "data/.cache/llm_cache.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path, timeout=10.0) as conn:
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
        return hashlib.sha256(serialized_req.encode("utf-8")).hexdigest()

    def get(self, serialized_req: str) -> Optional[str]:
        key = self._hash_req(serialized_req)
        try:
            with sqlite3.connect(self.db_path, timeout=10.0) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT value FROM cache WHERE key = ?", (key,))
                row = cursor.fetchone()
                if row:
                    return row[0]
        except Exception:
            pass
        return None

    def set(self, serialized_req: str, value: str):
        key = self._hash_req(serialized_req)
        try:
            with sqlite3.connect(self.db_path, timeout=10.0) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO cache (key, value, timestamp) VALUES (?, ?, ?)",
                    (key, value, time.time()),
                )
                conn.commit()
        except Exception:
            pass