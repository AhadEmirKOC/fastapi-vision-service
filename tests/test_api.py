from __future__ import annotations

import base64

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app, get_service
from app.settings import Settings


class FakeService:
    """Model indirmeden endpoint akışını test etmek için."""

    def __init__(self) -> None:
        self.settings = Settings(model_path="fake.pt")

    @property
    def model_loaded(self) -> bool:
        return True

    def info(self) -> dict[str, object]:
        return {
            "model_path": self.settings.model_path,
            "device": "cpu",
            "conf": self.settings.conf,
            "iou": self.settings.iou,
            "imgsz": self.settings.imgsz,
            "classes": 80,
        }

    def detect(self, image: np.ndarray) -> list[dict[str, object]]:
        return [
            {
                "class_id": 0,
                "class_name": "person",
                "confidence": 0.9,
                "bbox": [1.0, 2.0, 30.0, 40.0],
            }
        ]

    def annotate(
        self, image: np.ndarray, detections: list[dict[str, object]]
    ) -> np.ndarray:
        return image


@pytest.fixture
def client():
    app.dependency_overrides[get_service] = lambda: FakeService()
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _jpeg_bytes() -> bytes:
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    return buffer.tobytes()


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_model_info(client):
    response = client.get("/model/info")

    assert response.status_code == 200
    assert response.json()["classes"] == 80


def test_detect_returns_detections(client):
    response = client.post(
        "/detect", files={"file": ("test.jpg", _jpeg_bytes(), "image/jpeg")}
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 1
    assert payload["width"] == 32
    assert payload["detections"][0]["class_name"] == "person"


def test_detect_annotated_returns_jpeg(client):
    response = client.post(
        "/detect/annotated",
        files={"file": ("test.jpg", _jpeg_bytes(), "image/jpeg")},
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"


def test_detect_frame_accepts_base64(client):
    payload = {"image_base64": base64.b64encode(_jpeg_bytes()).decode("ascii")}

    response = client.post("/detect/frame", json=payload)

    assert response.status_code == 200
    assert response.json()["count"] == 1


def test_rejects_non_image_content_type(client):
    response = client.post(
        "/detect", files={"file": ("notes.txt", b"merhaba", "text/plain")}
    )

    assert response.status_code == 415


def test_rejects_invalid_base64(client):
    response = client.post("/detect/frame", json={"image_base64": "!!!not-base64!!!"})

    assert response.status_code == 400
