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
        # figure descriptions: gpt-6-luna won the blind human check (70% vs 57% correct, Oct 16)
        default_factory=lambda: os.getenv("VISION_LLM_MODEL", "openai/gpt-6-luna")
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
    # CMCI v2.1: LLM adjudication of NLI conflict candidates. Must be a different model
    # from the reasoner. Set CMCI_ADJUDICATION=0 to fall back to NLI-only CMCI v2.
    cmci_adjudication: bool = field(
        default_factory=lambda: os.getenv("CMCI_ADJUDICATION", "1").strip() not in ("0", "false", "no")
    )
    # Raw CLIP image-text logit (finding F28): not CLIPScore and not suited to scientific
    # figures, so off by default; the 600 MB model is then never loaded.
    clip_score: bool = field(
        default_factory=lambda: os.getenv("CLIP_SCORE", "0").strip().lower() in ("1", "true", "yes")
    )
    cmci_judge_model: str = field(
        default_factory=lambda: os.getenv("CMCI_JUDGE_MODEL") or os.getenv("AUDITOR_LLM_MODEL", "google/gemini-3.8-flash")
    )
    # Faithfulness: claims citing a figure/table that its TEXT does not support are checked against
    # the original IMAGE (F64). VISUAL_SUPPORT=0 switches it off (text-only faithfulness).
    visual_support: bool = field(
        default_factory=lambda: os.getenv("VISUAL_SUPPORT", "1").strip() not in ("0", "false", "no")
    )
    # Independent of the pipeline's models (reasoner GLM, judge Gemini): default = the answer judge
    visual_support_model: str = field(
        default_factory=lambda: os.getenv("VISUAL_SUPPORT_MODEL") or os.getenv("ANSWER_JUDGE_MODEL", "qwen/qwen3.8-omni-flash")
    )
    # Reference-based correctness judge for datasets scored by an LLM (DocBench). gpt-4o matches
    # the judge of the Doc-Agent DocBench baseline, so accuracies are comparable.
    answer_judge_model: str = field(
        # qwen3.8-omni-flash agreed best with human labels on disputed cases (experiment J1, Oct 17);
        # it replaced gpt-4o (May 2024)
        default_factory=lambda: os.getenv("ANSWER_JUDGE_MODEL", "qwen/qwen3.8-omni-flash")
    )

@dataclass
class FrameworkConfig:
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

# Default global instance
config = FrameworkConfig()

