"""Background removal interfaces, rembg session wrapper, and compositing helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
import os
import threading
from typing import Optional

from PIL import Image

# Supported model names by the installed rembg version (2.0.86)
SUPPORTED_MODELS: tuple[str, ...] = (
    "birefnet-general",
    "birefnet-general-lite",
    "birefnet-general-fp16",
    "birefnet-portrait",
    "birefnet-dis",
    "birefnet-hrsod",
    "birefnet-cod",
    "birefnet-massive",
    "isnet-anime",
    "dis_custom",
    "isnet-general-use",
    "sam",
    "silueta",
    "u2net_cloth_seg",
    "u2net_custom",
    "u2net_human_seg",
    "u2net",
    "u2netp",
    "bria-rmbg",
    "ben_custom",
    "withoutbg",
    "atlascloud",
)

DEFAULT_MODEL: str = "u2netp"


def get_supported_models() -> tuple[str, ...]:
    """Return tuple of supported model names from installed rembg sessions."""
    try:
        import rembg.sessions as s

        names = getattr(s, "sessions_names", None)
        if names:
            return tuple(names)
        if hasattr(s, "sessions_class"):
            return tuple(sc.name() for sc in s.sessions_class)
    except Exception:
        pass
    return SUPPORTED_MODELS


class Remover(ABC):
    """Abstract interface for garment background removal."""

    @abstractmethod
    def remove(self, pil_image: Image.Image) -> Image.Image:
        """Remove background from image and return an RGBA PIL Image."""
        pass


class RembgRemover(Remover):
    """Background remover implementation using rembg sessions.

    Lazily loads and caches a single rembg session upon first inference.
    The model name is selectable via FITFOLIO_BG_MODEL or explicit constructor argument.
    """

    def __init__(self, model_name: Optional[str] = None) -> None:
        selected_model = (
            model_name
            if model_name is not None
            else os.getenv("FITFOLIO_BG_MODEL", DEFAULT_MODEL)
        )
        supported = get_supported_models()
        if selected_model not in supported:
            raise ValueError(
                f"Unsupported model '{selected_model}'. "
                f"Installed rembg supports: {', '.join(supported)}"
            )

        self.model_name: str = selected_model
        self._session = None
        self._lock = threading.Lock()

    def _get_session(self):
        """Lazy thread-safe initialization of the cached rembg session."""
        if self._session is None:
            with self._lock:
                if self._session is None:
                    import rembg

                    self._session = rembg.new_session(self.model_name)
        return self._session

    def remove(self, pil_image: Image.Image) -> Image.Image:
        """Remove background from image and return an RGBA PIL Image."""
        import rembg

        session = self._get_session()
        result = rembg.remove(pil_image, session=session)
        if isinstance(result, Image.Image):
            return result.convert("RGBA") if result.mode != "RGBA" else result

        # Fallback in case raw bytes or array is returned
        if isinstance(result, bytes):
            import io

            return Image.open(io.BytesIO(result)).convert("RGBA")
        raise TypeError(f"Unexpected output type from rembg: {type(result)}")


def composite_on_white(rgba: Image.Image) -> Image.Image:
    """Composite an RGBA image onto a solid white background, returning an RGB image.

    Transparent pixels become pure white (255, 255, 255), and opaque pixels remain unchanged.
    """
    if rgba.mode != "RGBA":
        rgba = rgba.convert("RGBA")

    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    composited = Image.alpha_composite(background, rgba)
    return composited.convert("RGB")
