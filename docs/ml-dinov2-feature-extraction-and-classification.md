# DINOv2 Garment Feature Extraction and Classification

## Overview

Fitfolio uses a frozen DINOv2 vision backbone (`facebook/dinov2-base` by default, configurable via `FITFOLIO_BACKBONE`) to extract 768-dimensional garment embeddings and drive supervised garment category classification across 23 clothing categories and 6 wardrobe slots.

## Key Implementation Files

- `ml/src/features.py` — Square padding, frozen backbone loading/caching, CLS and patch-mean feature extraction, and canonical L2-normalized embeddings.
- `ml/configs/categories.yaml` — Source of truth mapping 23 category keys to display labels, wardrobe slots, and dataset `articleType` values.
- `ml/src/categories.py` — YAML loader, schema validation, and `label_for` / `slot_for` helpers.
- `ml/src/data.py` & `ml/scripts/make_splits.py` — Dataset loading, label mapping, class filtering, and stratified train/val/test splitting.
- `ml/scripts/extract_features.py` — Offline batched feature caching (`<tag>_cls.npy`, `<tag>_mean.npy`, `ids.npy`).
- `ml/src/classifier.py` & `ml/scripts/train_classifier.py` — Standardization, `LinearHead`, class-weighted training, baseline/grid evaluation, and `weights_only=True` checkpointing.
- `ml/service/routers/images.py` — Online `/tag` and `/embed` inference helpers (`_run_tag_inference`, `_run_embed_inference`).

## Feature Extraction Pipeline (`ml/src/features.py`)

1. **Aspect-Preserving Square Padding (`pad_to_square`)**:
   - Composites `RGBA`, `LA`, and paletted `"P"` images with transparency onto a white `(255, 255, 255, 255)` background.
   - Pads non-square RGB images onto a centered white `(255, 255, 255)` square without cropping.
2. **Backbone Loading (`load_backbone`)**:
   - Caches `(model, processor)` pairs in `_BACKBONE_CACHE` keyed by `(name, device, half)`.
   - Configures `AutoImageProcessor` with `size={"height": 224, "width": 224}` and `do_center_crop=False` so padded squares resize directly without center cropping.
   - Freezes all parameters (`requires_grad = False`), sets `eval()` mode, and uses `fp16` on CUDA when `half=True` (`float32` on CPU).
3. **Token Extraction & Embedding (`extract`, `embed_items`, `combine`)**:
   - `extract` runs inference under `torch.no_grad()` and returns `float32` arrays `(cls_np, patch_mean_np)` of shape `(B, D)`:
     - `cls_tokens = last_hidden_state[:, 0]`
     - `patch_mean` averages `last_hidden_state[:, 1 + num_register_tokens:, :]` (falling back to `cls_tokens` if no patch tokens are present).
   - `embed_items` returns L2-normalized `cls` embeddings (`float32`, norm floor `1e-12`), producing the canonical 768-dim item representation for `facebook/dinov2-base`.
   - `combine` supports `"cls"`, `"mean"`, and `"cls+mean"` (concatenation along `axis=-1`).

## Category Taxonomy & Dataset Splits (`ml/configs/categories.yaml`, `ml/src/data.py`)

- **Allowed slots (`ALLOWED_SLOTS`)**: `top`, `bottom`, `outerwear`, `full_body`, `shoes`, `accessory`.
- **23 configured categories**:
  - `top`: `t_shirt`, `shirt`, `top`, `kurta`, `sweatshirt`, `sweater`
  - `outerwear`: `jacket` (`Jackets`, `Blazers`)
  - `bottom`: `jeans`, `trousers`, `track_pants`, `shorts`, `skirt`
  - `full_body`: `dress`
  - `shoes`: `casual_shoes`, `sports_shoes`, `formal_shoes`, `sandals`, `heels`, `flats`
  - `accessory`: `belt`, `bag`, `cap_hat`, `sunglasses`
- `load_categories` validates required fields (`label`, `slot`, `article_types`), allowed slots, and uniqueness of `article_types` across all categories.
- `make_splits` (`ml/src/data.py`, `ml/scripts/make_splits.py`) drops classes with fewer than `min_per_class=200` samples and performs a stratified split (`val_frac=0.1`, `test_frac=0.1`, `seed=42`) with zero ID overlap assertions across `train`, `val`, and `test`.

## Classifier Head & Training (`ml/src/classifier.py`, `ml/scripts/train_classifier.py`)

- **`Standardizer`**: Computes per-feature mean and standard deviation (`eps=1e-8`, floor `1.0` for constant features) strictly on the training split to avoid leakage, and serializes statistics to JSON-compatible float lists.
- **`LinearHead`**: Single `nn.Linear(in_features, num_classes)` classification head.
- **Training (`train_head`)**:
  - Optimizer: `AdamW` with `CosineAnnealingLR(T_max=epochs, eta_min=1e-6)`.
  - Loss: `nn.CrossEntropyLoss` weighted by normalized inverse class frequencies computed on `y_train` only.
  - Model selection: Restores weights from the epoch achieving the highest validation macro-F1.
- **Evaluation & Grid Search (`train_classifier.py`)**:
  - Evaluates validation baselines on `cls` features: `LogisticRegression(class_weight="balanced", max_iter=1000)` and `KNeighborsClassifier(n_neighbors=5, metric="cosine")`.
  - Runs a 12-configuration grid search over `feature_kinds = ["cls", "mean", "cls+mean"]`, `lr = [1e-3, 3e-4]`, and `weight_decay = [1e-2, 1e-4]` (`epochs=25`, `batch_size=128`).
  - Saves the selected checkpoint via `save_head` (`checkpoints/classifier.pt`, compatible with `torch.load(..., weights_only=True)`), verifies `load_head` reproduces validation macro-F1 within `1e-4`, evaluates once on the test split, and writes `results/classifier_metrics.json`, `results/classifier_report.md`, `results/misclassified_val.csv`, and `results/confusion_matrix.png`.

## Service Inference (`ml/service/routers/images.py`)

- `_run_tag_inference` pads the image to square, extracts and combines features according to the checkpoint's `feature_type`, applies the saved `Standardizer` and `LinearHead`, returns the top-1 `category`, mapped `label` and `slot`, `top_k` (top 3 predictions), and sets `needs_review = top_conf < threshold` (default `FITFOLIO_TAG_CONFIDENCE_THRESHOLD=0.6`).
- `_run_embed_inference` pads the image to square and returns the 768-dim L2-normalized DINOv2 CLS embedding via `embed_items`.
