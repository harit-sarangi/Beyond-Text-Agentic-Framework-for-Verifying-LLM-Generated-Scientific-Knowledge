from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class EvidenceConflict(BaseModel):
    metric_or_claim: str
    values_detected: List[Dict[str, Any]] = Field(default_factory=list)
    description: str = ""
    severity: str = "INFO"  # "INFO", "MINOR_ROUNDING", "SIGNIFICANT_CONTRADICTION"

class PerQueryAudit(BaseModel):
    query_id: str
    status: str  # "PASS" | "FAIL"
    issues: List[str] = Field(default_factory=list)
    conflicts: List[EvidenceConflict] = Field(default_factory=list)

class AuditResult(BaseModel):
    overall_status: str  # "PASS" | "FAIL" | "PARTIAL_PASS"
    per_query_audit: List[PerQueryAudit] = Field(default_factory=list)
    contradictions_found: List[str] = Field(default_factory=list)
    evidence_conflicts: List[EvidenceConflict] = Field(default_factory=list)
    ungrounded_claims: List[str] = Field(default_factory=list)
    feedback_for_agent: str = ""

class EvaluationSummary(BaseModel):
    doc_id: str
    mode: str  # "REFERENCE_BASED" | "REFERENCE_FREE_EXPLORATION"
    evaluated_at: str
    spatial_localization: Dict[str, Any] = Field(default_factory=dict)
    reference_free_evaluation: Dict[str, Any] = Field(default_factory=dict)
    reference_based_evaluation: Dict[str, Any] = Field(default_factory=dict)
    modality_verification: Dict[str, Any] = Field(default_factory=dict)
    spatial_grounding_details: List[Dict[str, Any]] = Field(default_factory=list)

