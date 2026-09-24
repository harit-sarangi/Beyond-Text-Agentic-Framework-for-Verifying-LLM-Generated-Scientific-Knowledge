from pydantic import BaseModel, Field
from typing import List, Optional, Union, Dict, Any

class TextBlock(BaseModel):
    id: str
    page: Union[int, str] = 1
    bbox: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    content: str
    doubtful: bool = False
    doubt_reasons: List[str] = Field(default_factory=list)
    source_modality: str = "text"

class TableAsset(BaseModel):
    id: str
    page: Union[int, str] = 1
    caption: str = ""
    csv_path: Optional[str] = None
    screenshot_path: Optional[str] = None
    markdown: str = ""
    row_count: int = 0
    col_count: int = 0
    bbox: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    doubtful: bool = False
    doubt_reasons: List[str] = Field(default_factory=list)
    source_modality: str = "table"

class ImageAsset(BaseModel):
    id: str
    page: Union[int, str] = 1
    caption: str = ""
    image_path: Optional[str] = None
    width: int = 0
    height: int = 0
    format: str = "png"
    parsed_vision: Optional[Dict[str, Any]] = None
    bbox: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    doubtful: bool = False
    doubt_reasons: List[str] = Field(default_factory=list)
    source_modality: str = "image"

class Modalities(BaseModel):
    text: List[TextBlock] = Field(default_factory=list)
    tables: List[TableAsset] = Field(default_factory=list)
    images: List[ImageAsset] = Field(default_factory=list)

class DocumentManifest(BaseModel):
    doc_id: str
    source_file: str
    file_type: str
    modalities: Modalities

