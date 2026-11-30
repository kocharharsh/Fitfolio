# OutfitTransformer Architecture and Compatibility Scoring

## Overview

Fitfolio models outfit compatibility over unordered sets of garment embeddings using `OutfitTransformer`, trained on the Polyvore Outfits dataset (`disjoint` split) with frozen DINOv2 item embeddings, and pairs it with a constrained candidate generator and rule-based outfit explanation engine.

## Key Implementation Files

- `ml/src/compatibility.py` — `OutfitTransformer`, `MeanPairwiseCosineBaseline`, `MLPCompatibilityBaseline`, slot vocabulary, and `weights_only=True` checkpoint serialization.
- `ml/configs/polyvore_slots.yaml` & `ml/src/polyvore.py` — Polyvore dataset index, item-to-slot mapping, compatibility pairs, and Fill-In-The-Blank (FITB) evaluation loaders.
- `ml/scripts/extract_polyvore_embeddings.py` — Resumable, chunked DINOv2 CLS embedding extraction for Polyvore items.
- `ml/scripts/train_compatibility.py` — Dynamic hard/easy negative sampling (`OutfitPairDataset`), mixed-precision training, baseline/ablation benchmarks, and evaluation reporting.
- `ml/src/generator.py` — Lock validation, constraint filtering, candidate outfit enumeration, batched compatibility scoring, softmax/top selection, and explanation generation.
- `ml/service/routers/outfits.py` — FastAPI `/score_outfits` and `/random_outfit` endpoints.

## `OutfitTransformer` Architecture (`ml/src/compatibility.py`)

### Slot Vocabulary

`SLOT_VOCAB` defines 8 integer token IDs:

- `0..5`: `"top"`, `"bottom"`, `"outerwear"`, `"full_body"`, `"shoes"`, `"accessory"`
- `6`: `"unknown"` (`UNKNOWN_SLOT_ID`)
- `7`: `"pad"` (`PAD_SLOT_ID`)

### Forward Pass & Scoring

Given item embeddings `(B, S, dim_in)` (default `dim_in=768`), optional slot IDs `(B, S)`, and an optional boolean `padding_mask` `(B, S)` where `True` denotes padded positions:

1. **Input Projection**: `self.input_proj = nn.Linear(dim_in, d_model)` projects each item embedding to `d_model=256`.
2. **Slot Embeddings**: When `use_slot_embeddings=True`, `self.slot_embedding = nn.Embedding(num_slots, d_model)` is added element-wise to the projected item vectors so the model distinguishes garment roles without relying on sequence order.
3. **Unordered Set Representation**: A learnable `self.cls_token` of shape `(1, 1, d_model)` (initialized with `normal_(std=0.02)`) is prepended at index `0` to form `(B, 1 + S, d_model)`. No positional encoding is added.
4. **Transformer Encoder**: `nn.TransformerEncoder` with `num_layers=4`, `nn.TransformerEncoderLayer(d_model=256, nhead=4, dim_feedforward=1024, dropout=0.1, activation="relu", norm_first=True, batch_first=True)`. A `False` mask bit is prepended for the CLS token to construct `src_key_padding_mask` of shape `(B, 1 + S)`.
5. **Compatibility Head**: `self.head = nn.Linear(d_model, 1)` maps `out[:, 0, :]` (the CLS output representation) to a scalar logit.
6. **Inference Helpers**: `score` and `score_candidates` temporarily switch to `eval()` under `@torch.no_grad()` and return `torch.sigmoid(logits)` probabilities in `[0, 1]` (with mini-batching in `score_candidates`, default `batch_size=256`).

### Checkpointing & Baselines

- `save_checkpoint` / `load_checkpoint` serialize `model_state_dict`, model `config`, `backbone`, `feature_type="cls"`, `slot_vocab`, and `created_date` in a `weights_only=True`-compatible checkpoint.
- Two baselines are implemented alongside `OutfitTransformer`:
  - `MeanPairwiseCosineBaseline`: zero-parameter mean pairwise cosine similarity across valid off-diagonal item pairs.
  - `MLPCompatibilityBaseline`: mean-pools unmasked item embeddings and applies `Linear(dim_in, 256) -> ReLU -> Dropout -> Linear(256, 1)`.

## Training & Evaluation (`ml/src/polyvore.py`, `ml/scripts/train_compatibility.py`)

- **Embeddings (`extract_polyvore_embeddings.py`)**: Extracts canonical L2-normalized 768-dim DINOv2 CLS embeddings via `embed_items`, supporting chunked checkpoints (`--chunk-size 5000`) and `--resume`.
- **Dynamic Negative Sampling (`OutfitPairDataset`)**: Each epoch generates one negative outfit per positive outfit (`max_len=8`):
  - **Hard negatives** (`hard_neg_ratio=0.5`): replaces `1` to `k // 2` items with random items drawn from the same wardrobe slot.
  - **Easy negatives**: replaces all `k` items with random training items.
- **Optimization**: `BCEWithLogitsLoss`, `AdamW(lr=3e-4, weight_decay=1e-4)`, `CosineAnnealingLR(eta_min=1e-6)`, CUDA AMP (`GradScaler`), and early stopping (`patience=4`) monitoring validation Compatibility ROC AUC.
- **Benchmarks & Ablations**: `train_compatibility.py` compares `MeanPairwiseCosineBaseline`, `MLPCompatibilityBaseline`, the main 4-layer `OutfitTransformer`, and three ablations (`use_slot_embeddings=False`, `hard_neg_ratio=0.0` easy negatives only, and `num_layers=2` vs. `4`) on Compatibility AUC and 4-choice Fill-In-The-Blank (FITB) accuracy.

## Candidate Generation, Scoring & Explanations (`ml/src/generator.py`)

1. **Constraint & Lock Validation (`validate_locks`, `item_matches_constraints`)**:
   - Filters items by optional `occasion`, `season`, and `style` constraints (items with empty attribute lists pass any filter).
   - Validates `locked_ids`: enforces at most 1 item for `top`, `bottom`, `full_body`, `shoes`, and `outerwear`, at most 2 for `accessory`, and forbids combining `full_body` with `top` or `bottom`.
2. **Template Enumeration (`enumerate_candidates`)**:
   - **Template 1**: `[top, bottom, shoes]`
   - **Template 2**: `[full_body, shoes]`
   - Combines valid cores with `0` or `1` outerwear item and `0`, `1`, or `2` distinct accessories. When `total_candidates > max_candidates` (`5000`), uniformly samples `max_candidates` via `_unravel_candidate`.
3. **Batched Scoring & Selection (`score_candidates_batched`, `select_outfits`)**:
   - Pads variable-length candidates to `max_s` with `PAD_SLOT_ID` and scores them in batches (`batch_size=256`).
   - `"top"` mode sorts deterministically by score descending; `"random"` mode samples without replacement from `softmax(score / temperature)` (`temperature=0.15`).
4. **Rule-Based Explanations (`explain_outfit`, `get_score_tier`)**:
   - Slot completeness check (`"Complete outfit: top, bottom and shoes"`).
   - Colour harmony rules against `NEUTRALS = {"black", "white", "grey", "gray", "beige", "navy", "brown"}`: `"Monochrome look"`, `"Neutral base with one accent colour"`, or `"Colour-clashing: more than 3 strong hues"`.
   - Score quality tier: `>= 0.70` (`"Strong match"`), `0.40 <= score < 0.70` (`"Decent match"`), `< 0.40` (`"Weak match"`).
