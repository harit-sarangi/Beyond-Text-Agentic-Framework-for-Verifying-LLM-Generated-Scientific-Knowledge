import os

# Tests must never call paid LLM APIs: CMCI uses NLI-only (v2) unless a test injects a fake judge.
os.environ.setdefault("CMCI_ADJUDICATION", "0")
os.environ.setdefault("VISUAL_SUPPORT", "0")

# Tests never write to the real logs/pipeline.log or the app's run status file (logs/pipeline_status.json)
import tempfile
os.environ["PIPELINE_LOG_DIR"] = tempfile.mkdtemp(prefix="thesis_test_logs_")
