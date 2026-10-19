import os
import sys
import logging
from pathlib import Path
from config import config

def setup_logging(level: str = "INFO", log_dir: str = None) -> logging.Logger:
    """
    Configures structured logging for the Agentic Multimodal Evaluation Framework.
    Logs to both standard output and a persistent log file.
    """
    # PIPELINE_LOG_DIR (set by the tests) keeps test logs out of the real logs/pipeline.log
    target_dir = Path(log_dir or os.getenv("PIPELINE_LOG_DIR") or config.paths.logs_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    log_file = target_dir / "pipeline.log"
    log_format = "[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

    # Root logger configuration
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Clear existing handlers to avoid duplicates
    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    # Console Handler (clean standard output)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter(log_format, date_format))
    root_logger.addHandler(console_handler)

    # File Handler (persistent UTF-8 logging)
    file_handler = logging.FileHandler(str(log_file), mode="a", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(log_format, date_format))
    root_logger.addHandler(file_handler)

    logger = logging.getLogger("agentic_framework")
    logger.info("Structured logging initialized. Log file: %s", log_file.resolve())
    return logger

