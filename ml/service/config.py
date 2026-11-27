"""Configuration and environment settings for Fitfolio ML service."""
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal


class Settings:
    """Application settings read from environment variables prefixed with FITFOLIO_."""

    def __init__(self) -> None:
        self.MOCK: bool = self._get_bool("FITFOLIO_MOCK", default=True)
        self.PRELOAD: bool = self._get_bool("FITFOLIO_PRELOAD", default=False)
        self.DEVICE: str = os.getenv("FITFOLIO_DEVICE", "auto")
        self.CHECKPOINT_DIR: str = os.getenv("FITFOLIO_CHECKPOINT_DIR", "checkpoints")
        self.CLASSIFIER_PATH: str = os.getenv("FITFOLIO_CLASSIFIER_PATH", "")
        self.COMPATIBILITY_PATH: str = os.getenv("FITFOLIO_COMPATIBILITY_PATH", "")
        self.BACKBONE: str = os.getenv("FITFOLIO_BACKBONE", "facebook/dinov2-base")
        self.TAG_CONFIDENCE_THRESHOLD: float = float(
            os.getenv("FITFOLIO_TAG_CONFIDENCE_THRESHOLD", "0.6")
        )
        self.BG_MODEL: str = os.getenv("FITFOLIO_BG_MODEL", "u2netp")
        self.MAX_UPLOAD_MB: int = int(os.getenv("FITFOLIO_MAX_UPLOAD_MB", "10"))
        self.API_KEY: str = os.getenv("FITFOLIO_API_KEY", "").strip()
        self.CORS_ORIGINS: list[str] = [
            o.strip() for o in os.getenv("FITFOLIO_CORS_ORIGINS", "*").split(",") if o.strip()
        ]

    @staticmethod
    def _get_bool(key: str, default: bool = True) -> bool:
        val = os.getenv(key)
        if val is None:
            return default
        return val.strip().lower() in ("true", "1", "yes", "t", "y")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings singleton."""
    return Settings()


def resolve_device(settings: Settings | None = None) -> Literal["cuda", "cpu"]:
    """Resolve compute device string to 'cuda' or 'cpu'."""
    s = settings or get_settings()
    requested = s.DEVICE.strip().lower()
    if requested == "cuda":
        return "cuda"
    if requested == "cpu":
        return "cpu"
    # 'auto'
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"
