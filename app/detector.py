"""Model yükleme, tespit ve görsel üzerine çizim."""

from __future__ import annotations

import threading

import cv2
import numpy as np

from app.settings import Settings

_COLORS: tuple[tuple[int, int, int], ...] = (
    (56, 56, 255),
    (151, 157, 255),
    (31, 112, 255),
    (29, 178, 255),
    (49, 210, 207),
    (10, 249, 72),
    (23, 204, 146),
    (134, 219, 61),
    (52, 147, 26),
    (187, 212, 0),
    (168, 153, 44),
    (255, 194, 0),
    (147, 69, 52),
    (255, 115, 100),
    (236, 24, 0),
    (255, 56, 132),
)


class VisionService:
    """Ultralytics YOLO modelini servis ömrü boyunca tek kez yükler."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    def _ensure_model(self):
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    from ultralytics import YOLO

                    self._model = YOLO(self.settings.model_path)
        return self._model

    def info(self) -> dict[str, object]:
        model = self._ensure_model()
        return {
            "model_path": self.settings.model_path,
            "device": self.settings.device or "auto",
            "conf": self.settings.conf,
            "iou": self.settings.iou,
            "imgsz": self.settings.imgsz,
            "classes": len(model.names),
        }

    def detect(self, image: np.ndarray) -> list[dict[str, object]]:
        if image is None or image.size == 0:
            return []

        model = self._ensure_model()
        kwargs: dict[str, object] = {
            "conf": self.settings.conf,
            "iou": self.settings.iou,
            "imgsz": self.settings.imgsz,
            "verbose": False,
        }
        if self.settings.device:
            kwargs["device"] = self.settings.device

        # Ultralytics oturumları eşzamanlı çağrıda güvenli değil.
        with self._infer_lock:
            result = model.predict(image, **kwargs)[0]

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)
        names = result.names

        detections: list[dict[str, object]] = []
        for i in range(len(xyxy)):
            class_id = int(class_ids[i])
            detections.append(
                {
                    "class_id": class_id,
                    "class_name": str(names[class_id]),
                    "confidence": round(float(confidences[i]), 4),
                    "bbox": [round(float(v), 1) for v in xyxy[i][:4]],
                }
            )
        return detections

    def annotate(
        self, image: np.ndarray, detections: list[dict[str, object]]
    ) -> np.ndarray:
        canvas = image.copy()
        for detection in detections:
            x1, y1, x2, y2 = (int(v) for v in detection["bbox"])
            color = _COLORS[int(detection["class_id"]) % len(_COLORS)]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            label = f"{detection['class_name']} {float(detection['confidence']):.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
            )
            top = max(0, y1 - text_h - baseline - 4)
            cv2.rectangle(canvas, (x1, top), (x1 + text_w + 6, y1), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 3, max(text_h + 2, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return canvas
