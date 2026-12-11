"""Ortam değişkenleriyle yapılandırma."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VISION_", env_file=".env", extra="ignore"
    )

    model_path: str = "yolov8n.pt"
    conf: float = 0.35
    iou: float = 0.5
    imgsz: int = 640
    device: str | None = None
    max_upload_mb: int = 10
    cors_origins: str = "*"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
