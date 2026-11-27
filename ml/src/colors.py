"""Garment color extraction and CIELAB palette matching."""

import warnings
from typing import Any
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.color import rgb2lab
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning

# Exactly 16 named garment colors with sensible, standard hex values.
# Color choices rationale:
# - black:   #000000 (Pure black, L*=0)
# - white:   #ffffff (Pure white, L*=100)
# - grey:    #808080 (Midtone neutral gray, L*≈54)
# - beige:   #f5f5dc (Standard warm ivory/beige, light neutral)
# - brown:   #8b4513 (Saddle brown / earth tone)
# - red:     #ff0000 (Vivid primary red)
# - orange:  #ffa500 (Standard vibrant orange)
# - yellow:  #ffff00 (Bright primary yellow)
# - green:   #008000 (Classic deep green)
# - olive:   #808000 (Muted dark yellow-green)
# - teal:    #008080 (Medium dark cyan-green)
# - blue:    #0000ff (Primary saturated blue)
# - navy:    #000080 (Traditional deep navy blue)
# - purple:  #800080 (Standard magenta-purple)
# - pink:    #ffc0cb (Soft rose pink)
# - maroon:  #800000 (Deep dark red / burgundy tone)
PALETTE: dict[str, str] = {
    "black": "#000000",
    "white": "#ffffff",
    "grey": "#808080",
    "beige": "#f5f5dc",
    "brown": "#8b4513",
    "red": "#ff0000",
    "orange": "#ffa500",
    "yellow": "#ffff00",
    "green": "#008000",
    "olive": "#808000",
    "teal": "#008080",
    "blue": "#0000ff",
    "navy": "#000080",
    "purple": "#800080",
    "pink": "#ffc0cb",
    "maroon": "#800000",
}

PALETTE_NAMES: list[str] = list(PALETTE.keys())
PALETTE_HEXES: list[str] = list(PALETTE.values())

_PALETTE_LAB: np.ndarray | None = None


def _hex_to_rgb(hex_code: str) -> list[int]:
    """Convert hex string (e.g. #000080) to RGB integer list."""
    h = hex_code.lstrip("#")
    return [int(h[i : i + 2], 16) for i in (0, 2, 4)]


def _get_palette_lab() -> np.ndarray:
    """Lazily compute and cache CIELAB coordinates for the 16 palette colors."""
    global _PALETTE_LAB
    if _PALETTE_LAB is None:
        rgb_arr = np.array([[_hex_to_rgb(h) for h in PALETTE_HEXES]], dtype=np.uint8)
        _PALETTE_LAB = rgb2lab(rgb_arr)[0]
    return _PALETTE_LAB


def garment_pixels(
    img: Image.Image | np.ndarray,
    ignore_background: bool = True,
    bg_tolerance: float = 35.0,
    use_rembg: bool = False,
    remover: Any = None,
) -> np.ndarray:
    """Extract garment foreground pixels from an image, ignoring background colors.

    If the image has an alpha channel with transparency (alpha <= 16), pixels with
    alpha > 16 are returned.
    If use_rembg is True (or remover is provided), a neural background remover is used
    to generate an alpha cutout, with automatic graceful fallback to the heuristic filter.
    Otherwise, when ignore_background is True, background colors are detected along
    the image perimeter/corners (handling white, off-white, grey, black, colored studio
    backdrops, and gradients) and masked out using fast border-connected component analysis
    to isolate true garment pixels while preserving interior garment patterns.

    Args:
        img: PIL Image or numpy array (RGB or RGBA).
        ignore_background: If True (default), detect and ignore dominating background colors.
        bg_tolerance: Euclidean color distance threshold in RGB space for background matching.
        use_rembg: If True, invoke neural background removal (e.g. rembg session).
        remover: Optional background Remover instance to reuse.

    Returns:
        (N, 3) uint8 array of garment pixels. Falls back to all pixels if
        fewer than 50 pixels remain.
    """
    if isinstance(img, Image.Image):
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            arr = np.array(img.convert("RGBA"))
            has_alpha = True
        else:
            arr = np.array(img.convert("RGB"))
            has_alpha = False
    elif isinstance(img, np.ndarray):
        if img.ndim == 3 and img.shape[2] == 4:
            arr = img
            has_alpha = True
        elif img.ndim == 3 and img.shape[2] == 3:
            arr = img
            has_alpha = False
        elif img.ndim == 2:
            arr = np.stack([img, img, img], axis=-1)
            has_alpha = False
        else:
            raise ValueError(f"Unsupported image array shape: {img.shape}")
    else:
        raise TypeError(f"Unsupported image type: {type(img)}")

    if arr.dtype in (np.float32, np.float64) and arr.max() <= 1.0:
        arr = (arr * 255).clip(0, 255).astype(np.uint8)

    if has_alpha:
        alpha = arr[:, :, 3]
        if np.any(alpha <= 16):
            rgb = arr[:, :, :3]
            mask = alpha > 16
            pixels = rgb[mask]
            if len(pixels) >= 50:
                return pixels

    if use_rembg or remover is not None:
        try:
            if remover is None:
                from src.background import RembgRemover

                remover = RembgRemover()
            pil_inp = img if isinstance(img, Image.Image) else Image.fromarray(arr[:, :, :3])
            cutout = remover.remove(pil_inp)
            cutout_arr = np.array(cutout.convert("RGBA"))
            c_alpha = cutout_arr[:, :, 3]
            if np.any(c_alpha <= 16):
                c_rgb = cutout_arr[:, :, :3]
                c_mask = c_alpha > 16
                c_pixels = c_rgb[c_mask]
                if len(c_pixels) >= 50:
                    return c_pixels
        except Exception as exc:
            warnings.warn(
                f"Neural background removal failed ({exc}), falling back to heuristic filter."
            )

    rgb = arr[:, :, :3]
    if not ignore_background:
        return rgb.reshape(-1, 3)

    h, w, _ = rgb.shape
    max_dim = max(h, w)
    if max_dim > 600:
        scale = 600.0 / max_dim
        small_w = max(1, int(w * scale))
        small_h = max(1, int(h * scale))
        small_img = Image.fromarray(rgb).resize((small_w, small_h), Image.Resampling.BILINEAR)
        s_arr = np.array(small_img)
    else:
        s_arr = rgb

    sh, sw, _ = s_arr.shape
    b = max(1, min(sh, sw) // 50)
    edges = {
        "top": s_arr[:b, :].reshape(-1, 3),
        "bottom": s_arr[-b:, :].reshape(-1, 3),
        "left": s_arr[:, :b].reshape(-1, 3),
        "right": s_arr[:, -b:].reshape(-1, 3),
    }
    corners = [s_arr[0, 0], s_arr[0, -1], s_arr[-1, 0], s_arr[-1, -1]]

    border_pixels = np.vstack(list(edges.values()))
    step = max(1, len(border_pixels) // 400)
    sub_border = border_pixels[::step]

    unique_border = np.unique(sub_border, axis=0)
    k = min(3, len(unique_border))
    valid_bg_centers = []
    if k > 0:
        km = KMeans(n_clusters=k, random_state=42, n_init=5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            km.fit(sub_border)
        shares = np.bincount(km.labels_) / len(sub_border)
        for center, share in zip(km.cluster_centers_, shares):
            in_corner = any(np.linalg.norm(c.astype(float) - center) < bg_tolerance for c in corners)
            edges_present = sum(
                (np.linalg.norm(edge.astype(float) - center, axis=1) < bg_tolerance).mean() > 0.12
                for edge in edges.values()
            )
            if in_corner or edges_present >= 2:
                valid_bg_centers.append(center)

    if not valid_bg_centers:
        for c in corners:
            valid_bg_centers.append(c.astype(float))

    is_bg = np.zeros((sh, sw), dtype=bool)
    for center in valid_bg_centers:
        d = np.linalg.norm(s_arr.astype(float) - center, axis=2)
        is_bg |= (d < bg_tolerance)

    # Pad with True boundary so border-connected background forms a single component
    padded = np.pad(is_bg, 1, mode="constant", constant_values=True)
    labeled, _ = ndimage.label(padded)
    bg_mask = labeled[1:-1, 1:-1] == labeled[0, 0]

    if max(sh, sw) > 50:
        bg_mask = ndimage.binary_dilation(bg_mask, iterations=1)

    if max_dim > 600:
        mask_img = Image.fromarray(bg_mask.astype(np.uint8) * 255).resize((w, h), Image.Resampling.NEAREST)
        full_bg_mask = np.array(mask_img) > 128
        pixels = rgb[~full_bg_mask]
    else:
        pixels = rgb[~bg_mask]

    if len(pixels) < 50:
        pixels = rgb.reshape(-1, 3)
    return pixels


def dominant_colors(
    img: Image.Image | np.ndarray,
    k: int = 4,
    ignore_background: bool = True,
    use_rembg: bool = False,
    remover: Any = None,
) -> list[dict[str, Any]]:
    """Extract dominant garment colors using K-means in CIELAB space.

    Clustering is performed in CIELAB, mapped to the nearest of 16 palette
    entries via Euclidean distance in Lab, with same-name clusters merged
    and their shares summed. By default, background colors dominating the
    image are detected and ignored via a fast, deterministic border-connected
    component filter. Alternatively, a neural background remover (rembg) can be
    enabled via use_rembg=True.

    Args:
        img: Input image as PIL Image or numpy array.
        k: Number of initial color clusters to find (default 4).
        ignore_background: Whether to ignore the dominant background color (default True).
        use_rembg: Whether to use neural background removal (default False for speed & reliability).
        remover: Optional background Remover instance to reuse when use_rembg=True.

    Returns:
        List of up to 3 dicts {"name": str, "hex": str, "share": float} sorted by share descending.
    """
    pixels = garment_pixels(
        img,
        ignore_background=ignore_background,
        use_rembg=use_rembg,
        remover=remover,
    )
    if len(pixels) == 0:
        return []

    if len(pixels) > 10000:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(pixels), size=10000, replace=False)
        pixels = pixels[idx]

    actual_k = min(k, len(pixels))
    lab_pixels = rgb2lab(pixels)

    kmeans = KMeans(n_clusters=actual_k, random_state=42, n_init=10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        kmeans.fit(lab_pixels)

    centers = kmeans.cluster_centers_
    labels = kmeans.labels_
    palette_lab = _get_palette_lab()

    merged: dict[str, dict[str, Any]] = {}
    total_pixels = float(len(lab_pixels))

    for i in range(actual_k):
        cnt = np.sum(labels == i)
        if cnt == 0:
            continue
        share = float(cnt) / total_pixels
        dists = np.linalg.norm(palette_lab - centers[i], axis=1)
        best_idx = int(np.argmin(dists))
        name = PALETTE_NAMES[best_idx]
        hx = PALETTE_HEXES[best_idx]

        if name in merged:
            merged[name]["share"] += share
        else:
            merged[name] = {"name": name, "hex": hx, "share": share}

    sorted_colors = sorted(merged.values(), key=lambda x: x["share"], reverse=True)
    for item in sorted_colors:
        item["share"] = round(item["share"], 4)

    return sorted_colors[:3]
