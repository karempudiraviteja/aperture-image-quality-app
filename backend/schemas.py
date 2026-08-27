from typing import List, Optional
from pydantic import BaseModel


class Issue(BaseModel):
    type: str
    severity: str
    confidence: float
    explanation: str


class ImageStats(BaseModel):
    width: int
    height: int
    sharpness: float
    mean_brightness: float
    contrast: float
    noise_sigma: float
    saturation_mean: float


class TopFactor(BaseModel):
    feature: str
    importance: float


class Explainability(BaseModel):
    method: str
    top_contributing_factors: List[TopFactor]


class AnalysisResponse(BaseModel):
    id: int
    filename: str
    created_at: str
    quality_score: int
    quality_label: str
    issues: List[Issue]
    image_stats: ImageStats
    explainability: Explainability
    thumbnail_b64: Optional[str] = None

    class Config:
        from_attributes = True


class AnalysisListItem(BaseModel):
    id: int
    filename: str
    created_at: str
    quality_score: int
    quality_label: str
    issue_count: int
    thumbnail_b64: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str
