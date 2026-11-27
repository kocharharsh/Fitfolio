"""Unit tests for background removal module, compositing, and Remover interface."""

import io
from PIL import Image
import pytest

from src.background import (
    DEFAULT_MODEL,
    SUPPORTED_MODELS,
    RembgRemover,
    Remover,
    composite_on_white,
    get_supported_models,
)


class DummyRemover(Remover):
    """Concrete Remover implementation for interface testing."""

    def remove(self, pil_image: Image.Image) -> Image.Image:
        out = Image.new("RGBA", pil_image.size, (0, 0, 0, 0))
        # Center region opaque red, rest transparent
        w, h = pil_image.size
        center = Image.new("RGBA", (w // 2, h // 2), (255, 0, 0, 255))
        out.paste(center, (w // 4, h // 4))
        return out


def test_remover_interface():
    """Remover cannot be instantiated directly; concrete subclass implements remove()."""
    with pytest.raises(TypeError):
        Remover()  # type: ignore[abstract]

    dummy = DummyRemover()
    inp = Image.new("RGB", (40, 40), (128, 128, 128))
    out = dummy.remove(inp)
    assert out.mode == "RGBA"
    assert out.size == (40, 40)


def test_composite_on_white_transparent_to_white():
    """Transparent pixels (alpha=0) become pure white (255, 255, 255)."""
    rgba = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    result = composite_on_white(rgba)
    assert result.mode == "RGB"
    assert result.size == (10, 10)
    for x in range(10):
        for y in range(10):
            assert result.getpixel((x, y)) == (255, 255, 255)


def test_composite_on_white_opaque_unchanged():
    """Opaque pixels (alpha=255) remain completely unchanged."""
    rgba = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    # Set distinct opaque colors
    rgba.putpixel((0, 0), (255, 0, 0, 255))      # Red
    rgba.putpixel((1, 0), (0, 255, 0, 255))      # Green
    rgba.putpixel((0, 1), (0, 0, 255, 255))      # Blue
    rgba.putpixel((1, 1), (50, 100, 150, 255))   # Custom color

    result = composite_on_white(rgba)
    assert result.mode == "RGB"
    assert result.getpixel((0, 0)) == (255, 0, 0)
    assert result.getpixel((1, 0)) == (0, 255, 0)
    assert result.getpixel((0, 1)) == (0, 0, 255)
    assert result.getpixel((1, 1)) == (50, 100, 150)
    # The rest remain white
    assert result.getpixel((3, 3)) == (255, 255, 255)


def test_composite_on_white_semi_transparent():
    """Semi-transparent pixels blend correctly over white background."""
    # 50% red: (255, 0, 0, 128) over white (255, 255, 255)
    rgba = Image.new("RGBA", (2, 2), (255, 0, 0, 128))
    result = composite_on_white(rgba)
    assert result.mode == "RGB"
    r, g, b = result.getpixel((0, 0))
    assert r == 255
    # Green and blue blend: 0 * (128/255) + 255 * (1 - 128/255) = 127
    assert 126 <= g <= 128
    assert 126 <= b <= 128


def test_composite_on_white_rgb_input():
    """An RGB input image without alpha is converted and preserved."""
    rgb = Image.new("RGB", (4, 4), (10, 20, 30))
    result = composite_on_white(rgb)
    assert result.mode == "RGB"
    assert result.getpixel((0, 0)) == (10, 20, 30)


def test_rembg_remover_lazy_loading(monkeypatch):
    """RembgRemover does not create an ONNX session on instantiation."""
    remover = RembgRemover(model_name="isnet-general-use")
    assert remover._session is None
    assert remover.model_name == "isnet-general-use"


def test_rembg_remover_model_selection_env(monkeypatch):
    """Model name defaults to FITFOLIO_BG_MODEL env var if not explicitly passed."""
    monkeypatch.setenv("FITFOLIO_BG_MODEL", "silueta")
    remover = RembgRemover()
    assert remover.model_name == "silueta"


def test_rembg_remover_unsupported_model():
    """Instantiating with an unsupported model name raises ValueError."""
    with pytest.raises(ValueError, match="Unsupported model"):
        RembgRemover(model_name="completely_unsupported_model_xyz")


def test_supported_models_list():
    """SUPPORTED_MODELS contains expected default and alternative models."""
    assert DEFAULT_MODEL in SUPPORTED_MODELS
    assert "silueta" in SUPPORTED_MODELS
    assert "u2net" in SUPPORTED_MODELS
    models = get_supported_models()
    assert len(models) >= 10
