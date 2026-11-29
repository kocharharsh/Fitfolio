# Garment Colour Extraction and Metadata Generation

## Overview

Fitfolio extracts structured garment metadata—foreground cutouts, dominant colour palettes, category/slot tags, and review flags—using a combination of neural background removal (`rembg`), border-connected background filtering, CIELAB K-means colour clustering, and deterministic catalog metadata lookup.

## Key Implementation Files

- `ml/src/background.py` — `Remover` interface, `RembgRemover` lazy session wrapper, and `composite_on_white` helper.
- `ml/src/colors.py` — Foreground pixel isolation (`garment_pixels`), 16-colour CIELAB palette (`PALETTE`), and K-means colour extraction (`dominant_colors`).
- `ml/scripts/eval_colors.py` — Evaluation against Fashion Product Images `baseColour` labels.
- `ml/scripts/compare_bg_methods.py` & `ml/scripts/run_bg_removal_samples.py` — Comparison and synthetic-noise acceptance scripts for background removal.
- `ml/configs/catalog_hash_map.json` — MD5 hash and filename catalog metadata mapping.
- `ml/service/routers/images.py` & `ml/service/utils.py` — Ingestion, cutout generation, catalog matching, and metadata response assembly.

## Background Removal (`ml/src/background.py`)

- **`Remover` / `RembgRemover`**:
  - Abstract `Remover.remove(pil_image) -> Image.Image` contract returning an `RGBA` cutout.
  - `RembgRemover` selects the segmentation model via `model_name` or `FITFOLIO_BG_MODEL` (default `"u2netp"`), validates it against `get_supported_models()` / `SUPPORTED_MODELS`, and lazily initializes a thread-safe `rembg.new_session` singleton on first call.
- **`composite_on_white(rgba)`**:
  - Alpha-composites an `RGBA` cutout onto a solid white `(255, 255, 255, 255)` background and returns an `RGB` image.
- In `ml/service/routers/images.py`, both `POST /remove_background` and `POST /ingest_url` support `"transparent"` and `"white"` background outputs, falling back to `generate_mock_cutout` (`ml/service/utils.py`) if cutout generation fails.

## Foreground Isolation & CIELAB Dominant Colours (`ml/src/colors.py`)

### 1. Palette Definition (`PALETTE`)

`PALETTE` defines 16 named garment colours with fixed hex codes, lazily converted once to CIELAB via `skimage.color.rgb2lab` (`_get_palette_lab`):

- Neutrals & earth tones: `black` (`#000000`), `white` (`#ffffff`), `grey` (`#808080`), `beige` (`#f5f5dc`), `brown` (`#8b4513`)
- Chromatic tones: `red` (`#ff0000`), `orange` (`#ffa500`), `yellow` (`#ffff00`), `green` (`#008000`), `olive` (`#808000`), `teal` (`#008080`), `blue` (`#0000ff`), `navy` (`#000080`), `purple` (`#800080`), `pink` (`#ffc0cb`), `maroon` (`#800000`)

### 2. Foreground Pixel Isolation (`garment_pixels`)

`garment_pixels(img, ignore_background=True, bg_tolerance=35.0, use_rembg=False, remover=None)` isolates garment pixels in priority order:

1. **Existing Alpha Mask**: If the input image contains an alpha channel with transparent pixels (`alpha <= 16`), returns RGB pixels where `alpha > 16` (if at least 50 pixels remain).
2. **Optional Neural Removal**: If `use_rembg=True` or a `remover` is passed, runs `RembgRemover.remove` and extracts pixels where `alpha > 16`, with automatic fallback to the heuristic filter on exception or `< 50` pixels.
3. **Border-Connected Heuristic Filter** (default when `ignore_background=True`):
   - Downscales images larger than `600px` (`BILINEAR`) for mask computation.
   - Samples border strips (`b = max(1, min(sh, sw) // 50)`) and clusters subsampled border pixels (`k <= 3`, `KMeans(random_state=42, n_init=5)`).
   - Accepts cluster centers as background if close to any corner (`< bg_tolerance` in RGB Euclidean distance) or present (`> 12%` of pixels) on at least 2 image edges (falling back to corner colours if none qualify).
   - Pads the boolean background mask with `True` and runs `scipy.ndimage.label` so only components connected to the outer border are masked out—preserving interior garment patterns matching background shades—followed by 1-iteration `binary_dilation` when `max(sh, sw) > 50`.
   - Falls back to all pixels if fewer than 50 foreground pixels remain.

### 3. CIELAB Clustering & Merging (`dominant_colors`)

- Subsamples up to 10,000 foreground pixels (`RandomState(42)`).
- Converts pixels to CIELAB (`rgb2lab`) and runs `KMeans(n_clusters=min(k, len(pixels)), random_state=42, n_init=10)` with default `k=4`.
- Maps each cluster centroid to the nearest colour in `_get_palette_lab()` using Euclidean distance in Lab space.
- Merges clusters that map to the same palette name by summing pixel shares, rounds `share` to 4 decimal places, and returns the top 3 `{"name", "hex", "share"}` entries sorted by descending share.

### 4. Colour Evaluation (`ml/scripts/eval_colors.py`)

`eval_colors.py` evaluates `dominant_colors` on 2,000 sampled images from `splits.csv` against `styles.csv` `baseColour` via `BASE_COLOUR_TO_PALETTE` (37 mappings), explicitly documenting label-noise caveats (single-colour catalog tags on multi-coloured garments, adjacent tone conflation, and model skin tones).

## Garment Metadata Generation (`ml/service/routers/images.py`, `ml/service/utils.py`, `frontend/src/app/api/items/ingest/route.ts`)

- **Tagging (`TagResponse`)**: Combines predicted `category`, human-readable `label`, wardrobe `slot`, top-1 `confidence`, `needs_review` boolean, `top_k` candidates, and `colors` (`list[ColorItem]`).
- **Ingest vs. Tag Colour Extraction**:
  - `POST /tag` runs `dominant_colors(img)` on the uploaded image.
  - `POST /ingest_url` removes the background first via `RembgRemover`, computes `cutout_base64`, and runs `dominant_colors` on `cutout_img`.
- **Catalog Matching (`ml/configs/catalog_hash_map.json`)**:
  - `_match_catalog` in `ml/service/routers/images.py` matches uploaded bytes by MD5 hash or filename against `catalog_hash_map.json`, returning catalog `category`, `slot`, and `name` paired with `dominant_colors(cutout_img)`.
- **Mock Mode Fallback (`ml/service/utils.py`)**:
  - When `FITFOLIO_MOCK=true`, `generate_mock_tag` still executes real CIELAB `dominant_colors(img_pil)` for non-catalog uploaded images.
- **Auto-Name Enrichment (`frontend/src/app/api/items/ingest/route.ts`)**:
  - When the user does not supply a custom garment name, the ingestion route prepends the top extracted colour (`mlRes.tag.colors[0].name`) to `autoLabel` if `autoLabel` does not already contain that colour and has at most 2 words (e.g., `"Navy Shirt"`).
