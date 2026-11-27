"""Pydantic v2 schemas defining the ML service API contract."""
from typing import Literal, Optional
from pydantic import BaseModel, Field


# Error Schemas
class ErrorDetail(BaseModel):
    code: Literal["INVALID_IMAGE", "FILE_TOO_LARGE", "MODEL_UNAVAILABLE", "BAD_REQUEST", "INTERNAL"]
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


# GET /health
class ModelsStatus(BaseModel):
    backbone: Optional[str] = None
    classifier: bool = False
    compatibility: bool = False


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    mock: bool
    device: Literal["cuda", "cpu"]
    models: ModelsStatus


# POST /tag
class TopKItem(BaseModel):
    category: str
    confidence: float


class ColorItem(BaseModel):
    name: str
    hex: str
    share: float


class TagResponse(BaseModel):
    category: str
    label: str
    slot: str
    confidence: float
    needs_review: bool
    top_k: list[TopKItem]
    colors: list[ColorItem]


# POST /embed
class EmbedResponse(BaseModel):
    embedding: list[float]
    dim: int
    model: str


# POST /ingest_url
class IngestUrlRequest(BaseModel):
    image_url: str
    filename: Optional[str] = None
    background: Literal["transparent", "white"] = "transparent"


class IngestUrlResponse(BaseModel):
    cutout_base64: str
    tag: TagResponse
    embed: EmbedResponse


# POST /score_outfits
class ScoreItem(BaseModel):
    id: int
    slot: Optional[str] = "top"
    embedding: list[float] = Field(default_factory=list)
    colors: list[str] = Field(default_factory=list)


class ScoreOutfitsRequest(BaseModel):
    items: list[ScoreItem]
    candidates: list[list[int]]


class ScoreOutfitsResponse(BaseModel):
    scores: list[float]
    reasons: list[list[str]]


# POST /random_outfit
class OutfitItem(BaseModel):
    id: int
    category: Optional[str] = "clothing"
    slot: Optional[str] = "top"
    embedding: list[float] = Field(default_factory=list)
    colors: list[str] = Field(default_factory=list)
    occasions: list[str] = Field(default_factory=list)
    seasons: list[str] = Field(default_factory=list)
    styles: list[str] = Field(default_factory=list)


class OutfitConstraints(BaseModel):
    occasion: Optional[str] = None
    season: Optional[str] = None
    style: Optional[str] = None


class RandomOutfitRequest(BaseModel):
    items: list[OutfitItem]
    locked_ids: list[int] = Field(default_factory=list)
    constraints: Optional[OutfitConstraints] = None
    mode: Literal["random", "top"] = "random"
    n: int = Field(default=5, ge=1, le=20)
    seed: Optional[int] = None


class OutfitResult(BaseModel):
    item_ids: list[int]
    score: float
    reasons: list[str]


class RandomOutfitResponse(BaseModel):
    outfits: list[OutfitResult]
    message: Optional[str] = None
