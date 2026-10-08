from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class CitationTrace(BaseModel):
    asset_id: str
    modality: str  # "table" | "image" | "text"
    page: Optional[Any] = None
    bbox: List[float] = Field(default_factory=list)
    text_span: str = ""  # The actual raw text or table markdown slice cited
    file_path: Optional[str] = None  # Full path to image or table CSV file
    status: str = "GROUNDED"  # "GROUNDED" | "UNGROUNDED_HALLUCINATION"

class ResourceMatchTrace(BaseModel):
    expected_modality: Optional[str] = None
    cited_modalities: List[str] = Field(default_factory=list)
    expected_assets: List[str] = Field(default_factory=list)
    cited_assets: List[str] = Field(default_factory=list)
    modality_match: bool = True
    status: str = "CORRECT"  # "CORRECT" | "MISMATCH"

class QueryPipelineTrace(BaseModel):
    query_id: str
    question: str
    reasoning_trajectory: str = ""
    answer: str = ""
    ground_truth: Optional[str] = None
    cited_evidence: List[CitationTrace] = Field(default_factory=list)
    resource_matching: Optional[ResourceMatchTrace] = None
    audit_status: str = "PENDING"
    audit_feedback: Optional[str] = None
    metrics: Dict[str, Any] = Field(default_factory=dict)
    # CMCI v2.1 candidate pairs with NLI scores, evidence excerpts and the judge's verdict,
    # so every CMCI decision can be audited from the report
    cmci_details: List[Dict[str, Any]] = Field(default_factory=list)
    # Agentic reasoner (roadmap 3.5/3.6): the reasoner's own answerable decision and its tool calls
    answerable: Optional[bool] = None
    reasoner_tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    reasoner_route: Optional[str] = None          # hybrid reasoner: batch | escalated | retry

class DocumentPipelineTrace(BaseModel):
    doc_id: str
    source_file: str
    timestamp: str
    extraction_summary: Dict[str, int] = Field(default_factory=dict)
    queries: List[QueryPipelineTrace] = Field(default_factory=list)
    aggregate_metrics: Dict[str, Any] = Field(default_factory=dict)
    cost_summary: Dict[str, Any] = Field(default_factory=dict)

