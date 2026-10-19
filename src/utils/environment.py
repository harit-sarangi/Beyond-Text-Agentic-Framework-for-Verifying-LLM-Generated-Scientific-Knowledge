"""The environment a run was produced in, recorded in every run_config.json (reproducibility).

Package versions come from installed metadata (cheap, nothing is imported); the GPU is read only when
torch is already loaded, so recording never slows a run down."""
import os
import platform
import subprocess
import sys
from importlib import metadata

# packages whose versions change answers or scores (see requirements.txt, "(metrics)")
KEY_PACKAGES = ("torch", "transformers", "sentence-transformers", "bert-score", "pymupdf", "numpy",
                "scikit-learn", "openai", "json-repair", "python-docx", "streamlit")


def _git(*args):
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, timeout=10,
                             cwd=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def _is_wsl() -> bool:
    try:
        with open("/proc/version", encoding="utf-8") as f:
            return "microsoft" in f.read().lower()
    except OSError:
        return False


def environment_info() -> dict:
    info = {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "os": platform.platform(),
        "wsl": _is_wsl(),
        "packages": {},
        "code_commit": _git("rev-parse", "HEAD"),
        "code_uncommitted_changes": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "code_tag": _git("describe", "--tags", "--exact-match"),
    }
    for name in KEY_PACKAGES:
        try:
            info["packages"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            info["cuda_available"] = bool(torch.cuda.is_available())
            info["cuda_version"] = torch.version.cuda
            if info["cuda_available"]:
                info["gpu"] = torch.cuda.get_device_name(0)
        except Exception:
            pass
    return info
