"""Unit tests for feature extraction, padding, and embedding utilities."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from transformers import BitImageProcessor

from src.features import combine, embed_items, extract, pad_to_square


class FakeBackbone(nn.Module):
    """Tiny fake vision backbone for testing without downloading real models."""

    def __init__(self, hidden_dim: int = 16, num_register_tokens: int = 0) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_dim,
            num_register_tokens=num_register_tokens,
            patch_size=14,
        )
        self.hidden_dim = hidden_dim
        self.num_register_tokens = num_register_tokens
        self.dummy_param = nn.Parameter(torch.zeros(1))

    def forward(self, pixel_values: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
        b = pixel_values.shape[0]
        # 1 CLS token + num_register_tokens + 16 patch tokens (for a small sequence)
        num_patches = 16
        seq_len = 1 + self.num_register_tokens + num_patches

        # Construct deterministic tokens:
        # CLS token filled with 1.0
        # Register tokens filled with 99.0 (to verify they get skipped in patch_mean)
        # Patch tokens filled with 2.0
        tokens = torch.zeros(b, seq_len, self.hidden_dim, dtype=torch.float32)
        tokens[:, 0, :] = 1.0
        if self.num_register_tokens > 0:
            tokens[:, 1 : 1 + self.num_register_tokens, :] = 99.0
        tokens[:, 1 + self.num_register_tokens :, :] = 2.0

        return SimpleNamespace(last_hidden_state=tokens)


class FakeProcessor:
    """Tiny fake processor returning dummy pixel values tensor."""

    def __call__(
        self,
        images: list[Image.Image] | Image.Image,
        return_tensors: str = "pt",
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        if isinstance(images, list):
            b = len(images)
        else:
            b = 1
        return {"pixel_values": torch.zeros(b, 3, 224, 224, dtype=torch.float32)}


def test_pad_to_square_output_shape():
    """Verify non-square images are padded to centered square without cropping."""
    # Landscape
    img_land = Image.new("RGB", (300, 100), (200, 100, 50))
    sq_land = pad_to_square(img_land)
    assert sq_land.size == (300, 300)
    assert sq_land.mode == "RGB"

    # Portrait
    img_port = Image.new("RGB", (120, 240), (10, 20, 30))
    sq_port = pad_to_square(img_port)
    assert sq_port.size == (240, 240)
    assert sq_port.mode == "RGB"

    # Already square
    img_sq = Image.new("RGB", (150, 150), (50, 50, 50))
    sq_sq = pad_to_square(img_sq)
    assert sq_sq.size == (150, 150)


def test_pad_to_square_aspect_and_padding_color():
    """Verify original image is centered and padding is white."""
    w, h = 100, 200
    img = Image.new("RGB", (w, h), (10, 20, 30))
    sq = pad_to_square(img)
    assert sq.size == (200, 200)

    # Padding on left should be pure white (255, 255, 255)
    offset_x = (200 - 100) // 2  # 50
    assert sq.getpixel((10, 100)) == (255, 255, 255)
    assert sq.getpixel((180, 100)) == (255, 255, 255)

    # Centered region should match original content
    assert sq.getpixel((offset_x + 10, 100)) == (10, 20, 30)


def test_pad_to_square_rgba_transparency_to_white():
    """Verify RGBA, LA, and paletted transparency are composited onto white."""
    # Transparent RGBA with a colored center
    rgba = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    rgba.putpixel((50, 50), (255, 0, 0, 255))  # Red pixel
    res = pad_to_square(rgba)
    assert res.mode == "RGB"
    # Transparent pixel must become white
    assert res.getpixel((0, 0)) == (255, 255, 255)
    # Red pixel remains red
    assert res.getpixel((50, 50)) == (255, 0, 0)

    # LA mode
    la = Image.new("LA", (80, 80), (128, 0))  # Transparent gray
    res_la = pad_to_square(la)
    assert res_la.mode == "RGB"
    assert res_la.getpixel((0, 0)) == (255, 255, 255)


def test_preprocessing_no_crop_black_band():
    """Verify processor with do_center_crop=False does not crop leftmost 10% band."""
    proc = BitImageProcessor(
        size={"height": 224, "width": 224},
        do_center_crop=False,
    )

    # 300x300 white image with black band covering leftmost 10% (columns 0..29)
    arr = np.full((300, 300, 3), 255, dtype=np.uint8)
    arr[:, :30, :] = 0
    img = Image.fromarray(arr)

    # Preprocess
    inputs = proc(images=img, return_tensors="pt")
    pixel_values = inputs["pixel_values"]  # Shape: (1, 3, 224, 224)
    assert pixel_values.shape == (1, 3, 224, 224)

    # In 224x224, leftmost 10% is columns 0..22
    left_band = pixel_values[0, :, :, :22]
    right_rest = pixel_values[0, :, :, 22:]

    left_mean = left_band.mean().item()
    right_mean = right_rest.mean().item()

    # Left band must be clearly darker than the rest
    assert left_mean < right_mean - 1.0, (
        f"Left band mean ({left_mean}) should be clearly darker than right ({right_mean})"
    )


def test_combine():
    """Verify combine with 'cls', 'mean', and 'cls+mean'."""
    cls = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    mean = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)

    assert np.array_equal(combine(cls, mean, "cls"), cls)
    assert np.array_equal(combine(cls, mean, "mean"), mean)

    combined = combine(cls, mean, "cls+mean")
    assert combined.shape == (2, 4)
    expected = np.array([[1.0, 2.0, 5.0, 6.0], [3.0, 4.0, 7.0, 8.0]], dtype=np.float32)
    assert np.array_equal(combined, expected)

    with pytest.raises(ValueError, match="Unknown combine kind"):
        combine(cls, mean, "invalid_kind")


def test_extract_fake_model_without_register_tokens():
    """Verify extract and embed_items on fake model with 0 register tokens."""
    model = FakeBackbone(hidden_dim=16, num_register_tokens=0)
    processor = FakeProcessor()

    img1 = Image.new("RGB", (100, 100), "red")
    img2 = Image.new("RGB", (100, 100), "blue")
    cls_np, mean_np = extract([img1, img2], model, processor, "cpu")

    assert cls_np.shape == (2, 16)
    assert mean_np.shape == (2, 16)
    assert cls_np.dtype == np.float32
    assert mean_np.dtype == np.float32

    # CLS tokens were set to 1.0
    assert np.allclose(cls_np, 1.0)
    # Patch tokens were set to 2.0
    assert np.allclose(mean_np, 2.0)

    # Test embed_items canonical embedding (CLS L2-normalised)
    emb = embed_items([img1, img2], model, processor, "cpu")
    assert emb.shape == (2, 16)
    assert emb.dtype == np.float32
    # L2 norm of each row must be 1.0
    norms = np.linalg.norm(emb, axis=-1)
    assert np.allclose(norms, 1.0)


def test_extract_fake_model_with_register_tokens():
    """Verify extract skips register tokens when averaging patch tokens."""
    # 4 register tokens filled with 99.0
    model = FakeBackbone(hidden_dim=16, num_register_tokens=4)
    processor = FakeProcessor()

    img = Image.new("RGB", (100, 100), "green")
    cls_np, mean_np = extract(img, model, processor, "cpu")

    assert cls_np.shape == (1, 16)
    assert mean_np.shape == (1, 16)

    # CLS token is 1.0
    assert np.allclose(cls_np, 1.0)
    # If register tokens (99.0) were included, mean would be much higher than 2.0
    # Because register tokens are skipped, patch_mean must be exactly 2.0
    assert np.allclose(mean_np, 2.0), f"Expected mean 2.0, got {mean_np}"
