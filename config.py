import os
from pathlib import Path
from dataclasses import dataclass, field

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

@dataclass
class ExtractionConfig:
    text_block_limit: int = 120
    min_image_width: int = 150
    min_image_height: int = 120
    image_dpi: int = 200
    table_y_tolerance: float = 3.5
    table_x_tolerance: float = 18.0
    reference_section_start_ratio: float = 0.4
    docx_min_image_size: int = 120

@dataclass
class LLMConfig:
    reasoning_model: str = field(
        default_factory=lambda: os.getenv("REASONING_LLM_MODEL", "z-ai/glm-5.3-flash")
    )
    auditor_model: str = field(
        default_factory=lambda: os.getenv("AUDITOR_LLM_MODEL", "google/gemini-3.8-flash")
    )
    vision_model: str = field(
        default_factory=lambda: os.getenv("VISION_LLM_MODEL", "google/gemini-2.0-flash-001")
    )
    api_key: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    )
    base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    )
    reasoning_timeout: float = 90.0
    auditor_timeout: float = 120.0
    max_retries: int = 3

@dataclass
class PathConfig:
    project_root: Path = Path(__file__).resolve().parent
    raw_inputs: Path = Path("data/raw_inputs")
    extracted_modalities: Path = Path("data/extracted_modalities")
    cache_dir: Path = Path("data/.cache")
    reports_dir: Path = Path("reports")
    stage2_reports: Path = Path("reports/Stage_2_Reports")
    master_reports: Path = Path("reports/Master_Reports")
    benchmark_queries: Path = Path("data/benchmark_queries.json")
    logs_dir: Path = Path("logs")

@dataclass
class EvaluationConfig:
    faithfulness_threshold: float = 35.0
    semantic_f1_threshold: float = 0.20
    max_benchmark_retries: int = 2

@dataclass
class FrameworkConfig:
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

# Default global instance
config = FrameworkConfig()

