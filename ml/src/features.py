"""Feature extraction and backbone loading using DINOv2."""

from __future__ import annotations

import os
from typing import Any, Literal
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModel

# Cache loaded backbones to avoid repeated downloads / allocations
_BACKBONE_CACHE: dict[tuple[str, str, bool], tuple[torch.nn.Module, Any]] = {}


def pad_to_square(img: Image.Image) -> Image.Image:
    """Pad an image to a centered square on a white background without cropping.

    Handles RGBA, LA, or paletted images with transparency by compositing on white.
    Converts any other non-RGB mode to RGB. Centered on white canvas.

    Args:
        img: Input PIL Image.

    Returns:
        Square PIL Image in RGB mode.
    """
    # Check for transparency in paletted image or alpha channel
    has_alpha = img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        # Paste RGBA image using itself as alpha mask
        bg.paste(rgba, (0, 0), rgba)
        rgb_img = bg.convert("RGB")
    elif img.mode != "RGB":
        rgb_img = img.convert("RGB")
    else:
        rgb_img = img

    w, h = rgb_img.size
    if w == h:
        return rgb_img

    max_side = max(w, h)
    square = Image.new("RGB", (max_side, max_side), (255, 255, 255))
    offset_x = (max_side - w) // 2
    offset_y = (max_side - h) // 2
    square.paste(rgb_img, (offset_x, offset_y))
    return square


def load_backbone(
    name: str | None = None,
    device: str | torch.device | None = None,
    half: bool = True,
) -> tuple[torch.nn.Module, Any]:
    """Load frozen backbone model and image processor.

    Configured in eval mode, requires_grad=False, and fp16 on CUDA only.
    Image processor is configured with size={"height": 224, "width": 224}
    and do_center_crop=False so that the padded square is resized directly with no crop.

    Args:
        name: HuggingFace model identifier (default: FITFOLIO_BACKBONE env var or
            'facebook/dinov2-base').
        device: Device to place the model on. Defaults to 'cuda' if available else 'cpu'.
        half: Whether to use half precision (fp16) when placed on CUDA.

    Returns:
        Tuple of (model, processor).

    Raises:
        RuntimeError: If the model or processor fails to load.
    """
    if name is None:
        name = os.environ.get("FITFOLIO_BACKBONE", "facebook/dinov2-base")

    if device is None:
        device_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device_obj = torch.device(device)

    cache_key = (name, str(device_obj), half)
    if cache_key in _BACKBONE_CACHE:
        return _BACKBONE_CACHE[cache_key]

    try:
        processor = AutoImageProcessor.from_pretrained(
            name,
            size={"height": 224, "width": 224},
            do_center_crop=False,
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to load image processor for backbone '{name}'. "
            f"Ensure network access or cached model weights. Details: {e}"
        ) from e

    # Ensure processor size and crop settings explicitly
    processor.size = {"height": 224, "width": 224}
    processor.do_center_crop = False
    if hasattr(processor, "crop_size"):
        processor.crop_size = {"height": 224, "width": 224}

    try:
        model = AutoModel.from_pretrained(name)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load backbone model '{name}'. "
            f"Ensure network access or cached model weights. Details: {e}"
        ) from e

    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    if device_obj.type == "cuda" and half:
        model = model.half()
    else:
        model = model.float()

    model = model.to(device_obj)

    _BACKBONE_CACHE[cache_key] = (model, processor)
    return model, processor


def extract(
    images: list[Image.Image] | Image.Image | torch.Tensor | dict[str, torch.Tensor],
    model: torch.nn.Module,
    processor: Any,
    device: str | torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract CLS and patch mean embeddings for a batch of images.

    Args:
        images: PIL Image, list of PIL Images, tensor of pixel values (B, C, H, W),
            or preprocessed inputs dict.
        model: Backbone vision model.
        processor: Backbone image processor.
        device: Device on which inference is performed.

    Returns:
        Tuple of (cls, patch_mean) float32 numpy arrays of shape (B, D).
        cls is last_hidden_state[:, 0].
        patch_mean is mean over tokens after skipping 1 + num_register_tokens.
    """
    device_obj = torch.device(device)

    if isinstance(images, Image.Image):
        images_list = [images]
        padded = [pad_to_square(img) for img in images_list]
        inputs = processor(images=padded, return_tensors="pt")
        inputs = {k: v.to(device_obj) for k, v in inputs.items()}
    elif isinstance(images, list):
        padded = [pad_to_square(img) if isinstance(img, Image.Image) else img for img in images]
        inputs = processor(images=padded, return_tensors="pt")
        inputs = {k: v.to(device_obj) for k, v in inputs.items()}
    elif isinstance(images, torch.Tensor):
        inputs = {"pixel_values": images.to(device_obj)}
    elif isinstance(images, dict):
        inputs = {k: v.to(device_obj) for k, v in images.items()}
    else:
        raise TypeError(f"Unsupported images type: {type(images)}")

    # Match input dtype if model is half
    model_param = next(model.parameters(), None)
    if model_param is not None and "pixel_values" in inputs:
        if inputs["pixel_values"].dtype != model_param.dtype:
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype=model_param.dtype)

    with torch.no_grad():
        outputs = model(**inputs)
        last_hidden = outputs.last_hidden_state  # (B, seq_len, D)

    cls_tokens = last_hidden[:, 0]  # (B, D)

    num_reg = getattr(model.config, "num_register_tokens", 0) or 0
    patch_start = 1 + num_reg
    patch_tokens = last_hidden[:, patch_start:, :]

    if patch_tokens.shape[1] == 0:
        patch_mean = cls_tokens
    else:
        patch_mean = patch_tokens.mean(dim=1)  # (B, D)

    cls_np = cls_tokens.detach().cpu().to(torch.float32).numpy()
    patch_mean_np = patch_mean.detach().cpu().to(torch.float32).numpy()

    return cls_np, patch_mean_np


def embed_items(
    images: list[Image.Image] | Image.Image | torch.Tensor | dict[str, torch.Tensor],
    model: torch.nn.Module,
    processor: Any,
    device: str | torch.device,
) -> np.ndarray:
    """Compute canonical item embeddings: CLS token, L2-normalised, float32.

    Args:
        images: Input image(s) or preprocessed tensors.
        model: Backbone vision model.
        processor: Backbone image processor.
        device: Target execution device.

    Returns:
        L2-normalised float32 numpy array of shape (B, D).
    """
    cls_feats, _ = extract(images, model, processor, device)
    norms = np.linalg.norm(cls_feats, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (cls_feats / norms).astype(np.float32)


def combine(
    cls: np.ndarray,
    mean: np.ndarray,
    kind: Literal["cls", "mean", "cls+mean"] | str,
) -> np.ndarray:
    """Combine CLS and patch mean representations.

    Args:
        cls: CLS embeddings array of shape (B, D).
        mean: Patch mean embeddings array of shape (B, D).
        kind: Combination strategy ('cls', 'mean', or 'cls+mean').

    Returns:
        Combined embeddings array.

    Raises:
        ValueError: If kind is not one of {'cls', 'mean', 'cls+mean'}.
    """
    if kind == "cls":
        return cls
    elif kind == "mean":
        return mean
    elif kind == "cls+mean":
        return np.concatenate([cls, mean], axis=-1)
    else:
        raise ValueError(
            f"Unknown combine kind '{kind}', expected 'cls', 'mean', or 'cls+mean'"
        )
