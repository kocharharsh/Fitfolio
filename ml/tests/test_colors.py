"""Unit tests for garment color extraction, CIELAB clustering, and palette mapping."""

import numpy as np
from PIL import Image
import pytest

from src.colors import PALETTE, dominant_colors, garment_pixels


def test_solid_red_image():
    """Solid red image extracts 'red' as dominant color with 1.0 share."""
    img = Image.new("RGB", (60, 80), (255, 0, 0))
    colors = dominant_colors(img)
    assert len(colors) >= 1
    assert colors[0]["name"] == "red"
    assert colors[0]["hex"] == PALETTE["red"]
    assert pytest.approx(colors[0]["share"], abs=1e-3) == 1.0


def test_half_navy_half_white_garment_on_white():
    """Half navy / half white garment on white background returns navy first."""
    # 100x100 white background
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    # Garment centered in y: 20..80, x: 20..80
    for y in range(20, 80):
        for x in range(20, 50):  # Navy half
            img.putpixel((x, y), (0, 0, 128))
        for x in range(50, 80):  # White half (near-white or white)
            img.putpixel((x, y), (255, 255, 255))

    colors = dominant_colors(img)
    assert len(colors) >= 1
    assert colors[0]["name"] == "navy"


def test_transparent_background_ignored():
    """Transparent background (alpha <= 16) is ignored, isolating garment color."""
    # 80x80 image with transparent background (alpha = 0)
    img = Image.new("RGBA", (80, 80), (0, 0, 0, 0))
    # Blue square in the center (alpha = 255)
    for y in range(20, 60):
        for x in range(20, 60):
            img.putpixel((x, y), (0, 0, 255, 255))

    colors = dominant_colors(img)
    assert len(colors) >= 1
    assert colors[0]["name"] == "blue"
    # Transparent black border must not be counted as black
    assert all(c["name"] != "black" for c in colors)
    assert pytest.approx(colors[0]["share"], abs=1e-3) == 1.0


def test_white_shirt_on_white_background_white_returned():
    """White garment on white background returns 'white' even if border flooding triggers."""
    # 80x80 image where background is pure white and garment is slightly off-white or white
    img = Image.new("RGB", (80, 80), (255, 255, 255))
    for y in range(20, 60):
        for x in range(20, 60):
            img.putpixel((x, y), (250, 250, 250))

    colors = dominant_colors(img)
    assert len(colors) >= 1
    assert colors[0]["name"] == "white"

    # Entirely pure white image (where all pixels flood fill and fallback to all pixels triggers)
    pure_white_img = Image.new("RGB", (50, 50), (255, 255, 255))
    colors_fallback = dominant_colors(pure_white_img)
    assert len(colors_fallback) >= 1
    assert colors_fallback[0]["name"] == "white"


def test_determinism():
    """Color extraction is deterministic across multiple calls on the same image."""
    rng = np.random.RandomState(123)
    noisy_arr = rng.randint(0, 256, (120, 120, 3), dtype=np.uint8)
    img = Image.fromarray(noisy_arr)

    res1 = dominant_colors(img)
    res2 = dominant_colors(img)
    assert res1 == res2


def test_palette_exactly_sixteen_unique_colors():
    """Palette must contain exactly the 16 specified garment colors."""
    expected_names = {
        "black",
        "white",
        "grey",
        "beige",
        "brown",
        "red",
        "orange",
        "yellow",
        "green",
        "olive",
        "teal",
        "blue",
        "navy",
        "purple",
        "pink",
        "maroon",
    }
    assert set(PALETTE.keys()) == expected_names
    assert len(PALETTE) == 16


def test_cluster_merging_and_max_three_colors():
    """Clusters mapping to the same palette name merge their shares and return top 3."""
    # Create image with 4 stripes of different shades of blue and one stripe of green
    img = Image.new("RGB", (100, 100), (0, 0, 0))
    # 3 shades of blue that map to blue
    img.paste(Image.new("RGB", (100, 25), (0, 0, 255)), (0, 0))
    img.paste(Image.new("RGB", (100, 25), (30, 30, 240)), (0, 25))
    img.paste(Image.new("RGB", (100, 25), (20, 20, 230)), (0, 50))
    # 1 stripe of green
    img.paste(Image.new("RGB", (100, 25), (0, 128, 0)), (0, 75))

    colors = dominant_colors(img, k=4)
    # Output is at most top 3
    assert len(colors) <= 3
    # Top color should be blue (merged from the 3 blue clusters)
    assert colors[0]["name"] == "blue"
    assert colors[0]["share"] > 0.70


def test_downsampling_large_image():
    """Images exceeding 10,000 pixels are downsampled for performance and succeed."""
    large_img = Image.new("RGB", (200, 200), (255, 0, 0))  # 40,000 pixels
    colors = dominant_colors(large_img)
    assert len(colors) >= 1
    assert colors[0]["name"] == "red"


def test_black_background_ignored():
    """Solid black background (dominating >60% of image) is ignored, returning garment color."""
    # 100x100 black background (#000000)
    img = Image.new("RGB", (100, 100), (0, 0, 0))
    # Red garment patch in center: y: 25..75, x: 25..75 (2500 pixels out of 10000)
    for y in range(25, 75):
        for x in range(25, 75):
            img.putpixel((x, y), (255, 0, 0))

    colors = dominant_colors(img)
    assert len(colors) >= 1
    assert colors[0]["name"] == "red"
    assert all(c["name"] != "black" for c in colors)
    assert pytest.approx(colors[0]["share"], abs=1e-2) == 1.0


def test_studio_offwhite_grey_background_ignored():
    """Studio off-white/light-grey background (RGB ~235) is ignored instead of dominating."""
    # 100x100 off-white background (#ebebeb, 235, 235, 235)
    img = Image.new("RGB", (100, 100), (235, 235, 235))
    # Teal/Green garment patch in center: y: 20..80, x: 20..80
    for y in range(20, 80):
        for x in range(20, 80):
            img.putpixel((x, y), (0, 128, 128))  # Teal

    colors = dominant_colors(img)
    assert len(colors) >= 1
    assert colors[0]["name"] == "teal"
    assert all(c["name"] not in ("white", "grey") for c in colors)


def test_colored_backdrop_ignored():
    """Solid colored studio backdrop (e.g. blue backdrop) is ignored for yellow garment."""
    # 100x100 saturated blue background
    img = Image.new("RGB", (100, 100), (0, 0, 255))
    # Bright yellow garment in center: y: 30..70, x: 30..70
    for y in range(30, 70):
        for x in range(30, 70):
            img.putpixel((x, y), (255, 255, 0))

    colors = dominant_colors(img)
    assert len(colors) >= 1
    assert colors[0]["name"] == "yellow"
    assert all(c["name"] != "blue" for c in colors)


def test_two_tone_gradient_background_ignored():
    """Two-tone gradient/split background (white top, grey bottom) is properly ignored."""
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    # Bottom half is studio grey (#dcdcdc, 220, 220, 220)
    for y in range(50, 100):
        for x in range(100):
            img.putpixel((x, y), (220, 220, 220))

    # Red garment in center spanning both halves: y: 25..75, x: 25..75
    for y in range(25, 75):
        for x in range(25, 75):
            img.putpixel((x, y), (255, 0, 0))

    colors = dominant_colors(img)
    assert len(colors) >= 1
    assert colors[0]["name"] == "red"
    assert all(c["name"] not in ("white", "grey") for c in colors)


def test_ignore_background_false_retains_background():
    """When ignore_background=False, the dominating background color is preserved."""
    # 100x100 black background with small red patch (9% area)
    img = Image.new("RGB", (100, 100), (0, 0, 0))
    for y in range(35, 65):
        for x in range(35, 65):
            img.putpixel((x, y), (255, 0, 0))

    # With ignore_background=False, black should be dominant
    colors_raw = dominant_colors(img, ignore_background=False)
    assert colors_raw[0]["name"] == "black"

    # With ignore_background=True, red should be dominant
    colors_filtered = dominant_colors(img, ignore_background=True)
    assert colors_filtered[0]["name"] == "red"


def test_garment_touching_one_border_preserved():
    """Garment extending off the bottom border (like trousers) is not mistaken for background."""
    # 100x100 white background
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    # Navy trousers from y=20 to y=100 (bottom border), x=30 to x=70
    for y in range(20, 100):
        for x in range(30, 70):
            img.putpixel((x, y), (0, 0, 128))

    colors = dominant_colors(img)
    assert len(colors) >= 1
    assert colors[0]["name"] == "navy"
    assert all(c["name"] != "white" for c in colors)


def test_rembg_integration_with_custom_remover():
    """dominant_colors with use_rembg=True extracts colors from the generated cutout."""
    class MockRemover:
        def remove(self, pil_img):
            # Return transparent image with green center
            out = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
            for y in range(30, 70):
                for x in range(30, 70):
                    out.putpixel((x, y), (0, 128, 0, 255))  # Green
            return out

    # Solid red image
    img = Image.new("RGB", (100, 100), (255, 0, 0))
    colors = dominant_colors(img, use_rembg=True, remover=MockRemover())
    assert len(colors) >= 1
    assert colors[0]["name"] == "green"


