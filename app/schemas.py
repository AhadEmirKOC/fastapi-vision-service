"""İstek ve yanıt modelleri."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Detection(BaseModel):
    class_id: int = Field(..., description="Modeldeki sınıf indeksi")
    class_name: str = Field(..., description="Sınıf adı (ör. person)")
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: list[float] = Field(
        ..., min_length=4, max_length=4, description="[x1, y1, x2, y2]"
    )


class DetectionResponse(BaseModel):
    width: int
    height: int
    count: int
    detections: list[Detection]


class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool
    model_path: str


class ModelInfoResponse(BaseModel):
    model_path: str
    device: str
    conf: float
    iou: float
    imgsz: int
    classes: int


class FrameRequest(BaseModel):
    image_base64: str = Field(
        ...,
        description="data:image/jpeg;base64,... önekli veya düz base64 görsel verisi",
    )
