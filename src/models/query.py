from pydantic import BaseModel, Field
from typing import Optional, List

class BenchmarkQuery(BaseModel):
    query_id: str
    question: str
    ground_truth: Optional[str] = None
    expected_modality: Optional[str] = None  # "table", "image", "text", "multi"
    expected_assets: List[str] = Field(default_factory=list)

class QueryResult(BaseModel):
    query_id: str
    reasoning_trajectory: str = ""
    answer: str = ""
    cited_asset_ids: List[str] = Field(default_factory=list)

