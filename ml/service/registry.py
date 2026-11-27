"""Model registry singleton holding lazy-loaded ML models."""
import logging
from pathlib import Path
import threading
from typing import Any, Optional

from service.config import Settings, get_settings, resolve_device
from service.errors import ModelUnavailableError

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Thread-safe registry for lazy model instances."""

    def __init__(self) -> None:
        self._backbone: Optional[Any] = None
        self._processor: Optional[Any] = None
        self._classifier: Optional[Any] = None
        self._compatibility: Optional[Any] = None
        self._bg_remover: Optional[Any] = None
        self._lock = threading.Lock()

    def is_backbone_loaded(self) -> bool:
        return self._backbone is not None

    def is_classifier_loaded(self) -> bool:
        return self._classifier is not None

    def is_compatibility_loaded(self) -> bool:
        return self._compatibility is not None

    def is_bg_remover_loaded(self) -> bool:
        return self._bg_remover is not None

    def get_backbone(self) -> Optional[Any]:
        if self._backbone is None:
            return None
        if self._processor is not None:
            return (self._backbone, self._processor)
        return self._backbone

    def get_processor(self) -> Optional[Any]:
        return self._processor

    def get_classifier(self) -> Optional[Any]:
        return self._classifier

    def get_compatibility(self) -> Optional[Any]:
        return self._compatibility

    def get_bg_remover(self) -> Optional[Any]:
        return self._bg_remover

    def set_backbone(self, model: Any, processor: Any = None) -> None:
        with self._lock:
            if processor is not None:
                self._backbone = model
                self._processor = processor
            elif isinstance(model, tuple) and len(model) == 2:
                self._backbone, self._processor = model
            else:
                self._backbone = model
                self._processor = getattr(model, "processor", None)

    def set_processor(self, processor: Any) -> None:
        with self._lock:
            self._processor = processor

    def set_classifier(self, model: Any) -> None:
        with self._lock:
            self._classifier = model

    def set_compatibility(self, model: Any) -> None:
        with self._lock:
            self._compatibility = model

    def set_bg_remover(self, model: Any) -> None:
        with self._lock:
            self._bg_remover = model

    def get_or_load_bg_remover(self, settings: Settings | None = None) -> Any:
        """Return background remover singleton, loading lazily if not yet initialized."""
        if self._bg_remover is not None:
            return self._bg_remover

        with self._lock:
            if self._bg_remover is not None:
                return self._bg_remover

            s = settings or get_settings()
            try:
                from src.background import RembgRemover

                self._bg_remover = RembgRemover(model_name=s.BG_MODEL)
                return self._bg_remover
            except Exception as e:
                raise ModelUnavailableError(
                    f"Failed to load background remover '{s.BG_MODEL}': {e}"
                ) from e

    def get_or_load_backbone(self, settings: Settings | None = None) -> tuple[Any, Any]:
        """Return backbone and processor singleton, loading lazily if not yet initialized."""
        if self._backbone is not None:
            return self._backbone, self._processor

        with self._lock:
            if self._backbone is not None:
                return self._backbone, self._processor

            s = settings or get_settings()
            device = resolve_device(s)
            half = (device == "cuda")
            try:
                from src.features import load_backbone

                model, processor = load_backbone(name=s.BACKBONE, device=device, half=half)
                self._backbone = model
                self._processor = processor
                return self._backbone, self._processor
            except Exception as e:
                raise ModelUnavailableError(
                    f"Failed to load backbone '{s.BACKBONE}': {e}"
                ) from e

    def get_or_load_classifier(self, settings: Settings | None = None) -> Any:
        """Return classifier bundle singleton, loading lazily if not yet initialized."""
        if self._classifier is not None:
            return self._classifier

        with self._lock:
            if self._classifier is not None:
                return self._classifier

            s = settings or get_settings()
            ckpt_path = (
                Path(s.CLASSIFIER_PATH)
                if s.CLASSIFIER_PATH
                else Path(s.CHECKPOINT_DIR) / "classifier.pt"
            )

            if not ckpt_path.is_file():
                ml_ckpt = Path("ml") / ckpt_path
                if ml_ckpt.is_file():
                    ckpt_path = ml_ckpt

            if not ckpt_path.is_file():
                raise ModelUnavailableError(
                    f"Classifier checkpoint not found at {ckpt_path}"
                )

            device = resolve_device(s)
            try:
                from src.classifier import load_head

                bundle = load_head(ckpt_path, device=device)
            except Exception as e:
                raise ModelUnavailableError(
                    f"Failed to load classifier checkpoint from {ckpt_path}: {e}"
                ) from e

            ckpt_backbone = getattr(bundle, "backbone", None) or bundle.get("backbone")
            if ckpt_backbone != s.BACKBONE:
                raise ModelUnavailableError(
                    f"Classifier checkpoint backbone '{ckpt_backbone}' differs from FITFOLIO_BACKBONE '{s.BACKBONE}'"
                )

            self._classifier = bundle
            return self._classifier

    def get_or_load_compatibility(self, settings: Settings | None = None) -> Any:
        """Return compatibility model singleton, loading lazily if not yet initialized."""
        if self._compatibility is not None:
            return self._compatibility

        with self._lock:
            if self._compatibility is not None:
                return self._compatibility

            s = settings or get_settings()
            ckpt_path = (
                Path(s.COMPATIBILITY_PATH)
                if getattr(s, "COMPATIBILITY_PATH", "")
                else Path(s.CHECKPOINT_DIR) / "compatibility.pt"
            )

            if not ckpt_path.is_file():
                ml_ckpt = Path("ml") / ckpt_path
                if ml_ckpt.is_file():
                    ckpt_path = ml_ckpt

            if not ckpt_path.is_file():
                raise ModelUnavailableError(
                    f"Compatibility checkpoint not found at {ckpt_path}"
                )

            device = resolve_device(s)
            try:
                from src.compatibility import load_checkpoint

                model = load_checkpoint(ckpt_path, device=device)
            except Exception as e:
                raise ModelUnavailableError(
                    f"Failed to load compatibility checkpoint from {ckpt_path}: {e}"
                ) from e

            self._compatibility = model
            return self._compatibility

    def preload(self, settings: Settings | None = None) -> None:
        """Preload backbone, classifier, and compatibility models at startup if not in mock mode."""
        s = settings or get_settings()
        if s.MOCK or not getattr(s, "PRELOAD", False):
            return

        loaders = [
            ("backbone", self.get_or_load_backbone),
            ("classifier", self.get_or_load_classifier),
            ("compatibility", self.get_or_load_compatibility),
        ]
        for name, loader in loaders:
            try:
                loader(s)
            except Exception as e:
                logger.warning("Failed to preload %s model: %s", name, e)

    def clear(self) -> None:
        with self._lock:
            self._backbone = None
            self._processor = None
            self._classifier = None
            self._compatibility = None
            self._bg_remover = None


# Global registry singleton
registry = ModelRegistry()
