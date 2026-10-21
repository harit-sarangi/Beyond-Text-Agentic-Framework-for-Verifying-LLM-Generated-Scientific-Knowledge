import os

# Tests must never call paid LLM APIs: CMCI uses NLI-only (v2) unless a test injects a fake judge.
os.environ.setdefault("CMCI_ADJUDICATION", "0")
os.environ.setdefault("VISUAL_SUPPORT", "0")

# Tests never write to the real logs/pipeline.log or the app's run status file (logs/pipeline_status.json)
import tempfile
os.environ["PIPELINE_LOG_DIR"] = tempfile.mkdtemp(prefix="thesis_test_logs_")

# Tests never open the real stored-answers cache (data/.cache/llm_cache.db): components built in tests
# get a throwaway database. Opening the real one from Windows while a run in WSL wrote to it broke
# final_A on Oct 19 (SQLite cannot coordinate a file shared between Windows and WSL).
from src.utils import llm_cache as _llm_cache
_TEST_CACHE = os.path.join(tempfile.mkdtemp(prefix="thesis_test_cache_"), "llm_cache.db")
_llm_cache.LLMCache.__init__.__defaults__ = (_TEST_CACHE, False)
