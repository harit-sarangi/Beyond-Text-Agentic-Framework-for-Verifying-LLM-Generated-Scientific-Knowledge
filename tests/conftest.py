import os

# Tests must never call paid LLM APIs: CMCI uses NLI-only (v2) unless a test injects a fake judge.
os.environ.setdefault("CMCI_ADJUDICATION", "0")
os.environ.setdefault("VISUAL_SUPPORT", "0")
