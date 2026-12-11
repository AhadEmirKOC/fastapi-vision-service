"""FastAPI uygulaması ve endpoint'ler."""

from __future__ import annotations

import base64
import binascii

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from app.detector import VisionService
from app.schemas import (
    DetectionResponse,
    FrameRequest,
    HealthResponse,
    ModelInfoResponse,
)
from app.settings import Settings, get_settings

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/png",
    "image/bmp",
    "image/webp",
}

_settings: Settings = get_settings()
_service: VisionService = VisionService(_settings)

app = FastAPI(
    title="Vision Inference API",
    version="1.0.0",
    description="YOLO tabanlı nesne tespiti için HTTP servisi.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_service() -> VisionService:
    """Testlerde bağımlılık olarak değiştirilebilir."""
    return _service


def _decode_image(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Görsel çözümlenemedi.")
    return image


async def _read_upload(upload: UploadFile, settings: Settings) -> np.ndarray:
    if upload.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=(
                "Desteklenmeyen içerik türü. "
                f"İzin verilenler: {', '.join(sorted(ALLOWED_CONTENT_TYPES))}"
            ),
        )

    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail="Boş dosya gönderildi.")
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"Dosya {settings.max_upload_mb} MB sınırını aşıyor.",
        )
    return _decode_image(data)


@app.get("/health", response_model=HealthResponse, tags=["sistem"])
def health(service: VisionService = Depends(get_service)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=service.model_loaded,
        model_path=service.settings.model_path,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["sistem"])
def model_info(service: VisionService = Depends(get_service)) -> ModelInfoResponse:
    return ModelInfoResponse(**service.info())


@app.post("/detect", response_model=DetectionResponse, tags=["tespit"])
async def detect(
    file: UploadFile = File(...),
    service: VisionService = Depends(get_service),
) -> DetectionResponse:
    image = await _read_upload(file, service.settings)
    detections = service.detect(image)
    height, width = image.shape[:2]
    return DetectionResponse(
        width=width,
        height=height,
        count=len(detections),
        detections=detections,
    )


@app.post(
    "/detect/annotated",
    responses={200: {"content": {"image/jpeg": {}}}},
    tags=["tespit"],
)
async def detect_annotated(
    file: UploadFile = File(...),
    service: VisionService = Depends(get_service),
) -> Response:
    image = await _read_upload(file, service.settings)
    detections = service.detect(image)
    annotated = service.annotate(image, detections)

    ok, buffer = cv2.imencode(".jpg", annotated)
    if not ok:
        raise HTTPException(status_code=500, detail="Görsel kodlanamadı.")
    return Response(content=buffer.tobytes(), media_type="image/jpeg")


@app.post("/detect/frame", response_model=DetectionResponse, tags=["tespit"])
def detect_frame(
    payload: FrameRequest,
    service: VisionService = Depends(get_service),
) -> DetectionResponse:
    encoded = payload.image_base64.strip()
    if encoded.startswith("data:") and "," in encoded:
        encoded = encoded.split(",", 1)[1]

    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(
            status_code=400, detail="Geçersiz base64 verisi."
        ) from exc

    image = _decode_image(raw)
    detections = service.detect(image)
    height, width = image.shape[:2]
    return DetectionResponse(
        width=width,
        height=height,
        count=len(detections),
        detections=detections,
    )
