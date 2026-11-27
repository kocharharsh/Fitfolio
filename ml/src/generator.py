"""Random outfit generator: candidate enumeration, constraint filtering, compatibility scoring, and explanations."""
from __future__ import annotations

import itertools
import random
from typing import Any, Literal, Sequence

import numpy as np
import torch

from src.categories import slot_for
from src.compatibility import PAD_SLOT_ID, slot_to_id

# Valid wardrobe slots per ml/configs/categories.yaml
VALID_SLOTS: frozenset[str] = frozenset({
    "top",
    "bottom",
    "outerwear",
    "full_body",
    "shoes",
    "accessory",
})

# Neutrals defined by specification
NEUTRALS: frozenset[str] = frozenset({
    "black",
    "white",
    "grey",
    "gray",
    "beige",
    "navy",
    "brown",
})

# Quality tiers for compatibility scores with documented thresholds
SCORE_TIER_STRONG: float = 0.70
SCORE_TIER_DECENT: float = 0.40


def get_score_tier(score: float) -> str:
    """Classify compatibility score into documented quality tiers.

    Thresholds:
        - score >= 0.70: "Strong match"
        - 0.40 <= score < 0.70: "Decent match"
        - score < 0.40: "Weak match"
    """
    if score >= SCORE_TIER_STRONG:
        return "Strong match"
    if score >= SCORE_TIER_DECENT:
        return "Decent match"
    return "Weak match"


def _get_field(item: Any, field: str, default: Any = None) -> Any:
    """Retrieve field value from an item object or dictionary."""
    if isinstance(item, dict):
        return item.get(field, default)
    return getattr(item, field, default)


def _get_item_slot(item: Any) -> str:
    """Resolve wardrobe slot for an item using slot or category."""
    raw_slot = _get_field(item, "slot")
    if raw_slot and str(raw_slot).strip():
        return str(raw_slot).strip().lower()
    category = _get_field(item, "category")
    if category:
        try:
            return slot_for(str(category).strip())
        except KeyError:
            pass
    return "unknown"


def item_matches_constraints(item: Any, constraints: Any) -> bool:
    """Check if an item satisfies the given constraints.

    An item passes a constraint when its list for that dimension is empty (unknown)
    or contains the requested value (case-insensitive).
    """
    if not constraints:
        return True

    if hasattr(constraints, "model_dump"):
        c_dict = constraints.model_dump(exclude_unset=False)
    elif isinstance(constraints, dict):
        c_dict = constraints
    else:
        c_dict = {
            k: getattr(constraints, k, None)
            for k in ("occasion", "season", "style")
            if hasattr(constraints, k)
        }

    dim_map = {
        "occasion": ("occasions", "occasion"),
        "season": ("seasons", "season"),
        "style": ("styles", "style"),
    }

    for dim_name, req_val in c_dict.items():
        if req_val is None:
            continue
        req_str = str(req_val).strip()
        if not req_str:
            continue
        req_norm = req_str.lower()

        field_names = dim_map.get(dim_name.lower(), (f"{dim_name}s", dim_name))
        raw_val = None
        for fn in field_names:
            v = _get_field(item, fn, None)
            if v is not None:
                raw_val = v
                break

        if raw_val is None:
            continue

        if isinstance(raw_val, (list, tuple, set)):
            if len(raw_val) == 0:
                continue
            val_strs = [str(x).strip().lower() for x in raw_val if x is not None]
            if req_norm not in val_strs:
                return False
        elif isinstance(raw_val, str):
            if not raw_val.strip():
                continue
            if raw_val.strip().lower() != req_norm:
                return False
        else:
            if str(raw_val).strip().lower() != req_norm:
                return False

    return True


def filter_items_by_constraints(items: Sequence[Any], constraints: Any) -> list[Any]:
    """Filter list of items according to constraints."""
    return [it for it in items if item_matches_constraints(it, constraints)]


def validate_locks(
    locked_ids: Sequence[int],
    item_by_id: dict[int, Any],
    constraints: Any,
) -> tuple[bool, str | None, list[Any]]:
    """Validate locked items for existence, constraints, slot limits, and template compatibility."""
    if not locked_ids:
        return True, None, []

    locked_items: list[Any] = []
    seen_ids: set[int] = set()

    for lid in locked_ids:
        if lid in seen_ids:
            continue
        seen_ids.add(lid)
        if lid not in item_by_id:
            return False, f"Locked item id {lid} not found in available items", []
        it = item_by_id[lid]
        if not item_matches_constraints(it, constraints):
            return False, f"Locked item id {lid} does not satisfy requested constraints", []
        locked_items.append(it)

    # Check slot limits
    slot_counts: dict[str, int] = {}
    for it in locked_items:
        s = _get_item_slot(it)
        if s not in VALID_SLOTS:
            return False, f"Locked item id {_get_field(it, 'id')} has invalid slot '{s}'", []
        slot_counts[s] = slot_counts.get(s, 0) + 1

    # Check single-item slots
    for single_slot in ("top", "bottom", "full_body", "shoes", "outerwear"):
        if slot_counts.get(single_slot, 0) > 1:
            return False, f"Locked items conflict: multiple items in slot '{single_slot}'", []

    # Accessory allows at most 2
    if slot_counts.get("accessory", 0) > 2:
        return False, f"Locked items conflict: at most 2 accessories allowed, found {slot_counts['accessory']}", []

    # Mutually exclusive slots: full_body vs top/bottom
    if slot_counts.get("full_body", 0) > 0 and (
        slot_counts.get("top", 0) > 0 or slot_counts.get("bottom", 0) > 0
    ):
        return False, "Locked items conflict: impossible template combining full_body with top or bottom", []

    return True, None, locked_items


def _unravel_candidate(
    idx: int,
    t1_cores: list[list[Any]],
    t2_cores: list[list[Any]],
    outerwear_options: list[list[Any]],
    accessory_options: list[list[Any]],
) -> list[Any]:
    """Map a flat integer index to a unique combination of outfit items."""
    n_outw = len(outerwear_options)
    n_acc = len(accessory_options)
    n_per_core = n_outw * n_acc
    total_t1 = len(t1_cores) * n_per_core

    if idx < total_t1:
        core_idx, rem = divmod(idx, n_per_core)
        outw_idx, acc_idx = divmod(rem, n_acc)
        return t1_cores[core_idx] + outerwear_options[outw_idx] + accessory_options[acc_idx]

    rem_idx = idx - total_t1
    core_idx, rem = divmod(rem_idx, n_per_core)
    outw_idx, acc_idx = divmod(rem, n_acc)
    return t2_cores[core_idx] + outerwear_options[outw_idx] + accessory_options[acc_idx]


def enumerate_candidates(
    items: Sequence[Any],
    locked_ids: Sequence[int] | None = None,
    constraints: Any = None,
    seed: int | None = None,
    max_candidates: int = 5000,
) -> tuple[list[list[Any]], str | None]:
    """Enumerate candidate outfits from given items respecting templates, locks, and constraints."""
    if not items:
        return [], "No items provided"

    item_by_id = {_get_field(it, "id"): it for it in items}
    lock_list = list(locked_ids or [])

    is_valid, lock_err, locked_items = validate_locks(lock_list, item_by_id, constraints)
    if not is_valid:
        return [], lock_err

    filtered_items = filter_items_by_constraints(items, constraints)
    if not filtered_items:
        return [], "No items match the specified constraints"

    by_slot: dict[str, list[Any]] = {s: [] for s in VALID_SLOTS}
    for it in filtered_items:
        s = _get_item_slot(it)
        if s in by_slot:
            by_slot[s].append(it)

    locked_by_slot: dict[str, list[Any]] = {s: [] for s in VALID_SLOTS}
    for it in locked_items:
        s = _get_item_slot(it)
        locked_by_slot[s].append(it)

    # Template 1: [top, bottom, shoes]
    can_t1 = False
    tops: list[Any] = []
    bottoms: list[Any] = []
    t1_shoes: list[Any] = []
    if not locked_by_slot["full_body"]:
        tops = locked_by_slot["top"] if locked_by_slot["top"] else by_slot["top"]
        bottoms = locked_by_slot["bottom"] if locked_by_slot["bottom"] else by_slot["bottom"]
        t1_shoes = locked_by_slot["shoes"] if locked_by_slot["shoes"] else by_slot["shoes"]
        if tops and bottoms and t1_shoes:
            can_t1 = True

    # Template 2: [full_body, shoes]
    can_t2 = False
    full_bodies: list[Any] = []
    t2_shoes: list[Any] = []
    if not (locked_by_slot["top"] or locked_by_slot["bottom"]):
        full_bodies = (
            locked_by_slot["full_body"]
            if locked_by_slot["full_body"]
            else by_slot["full_body"]
        )
        t2_shoes = locked_by_slot["shoes"] if locked_by_slot["shoes"] else by_slot["shoes"]
        if full_bodies and t2_shoes:
            can_t2 = True

    if not can_t1 and not can_t2:
        missing_slots: list[str] = []
        if locked_by_slot["full_body"]:
            if not (locked_by_slot["shoes"] or by_slot["shoes"]):
                missing_slots.append("shoes")
        elif locked_by_slot["top"] or locked_by_slot["bottom"]:
            if not (locked_by_slot["top"] or by_slot["top"]):
                missing_slots.append("top")
            if not (locked_by_slot["bottom"] or by_slot["bottom"]):
                missing_slots.append("bottom")
            if not (locked_by_slot["shoes"] or by_slot["shoes"]):
                missing_slots.append("shoes")
        else:
            if not (locked_by_slot["shoes"] or by_slot["shoes"]):
                missing_slots.append("shoes")
            if not ((by_slot["top"] and by_slot["bottom"]) or by_slot["full_body"]):
                missing_slots.append("top+bottom or full_body")

        msg = f"Missing required slots to form a complete outfit: {', '.join(missing_slots) if missing_slots else 'shoes'}"
        return [], msg

    # Outerwear options: at most 1 (0 or 1)
    if locked_by_slot["outerwear"]:
        outerwear_options = [[locked_by_slot["outerwear"][0]]]
    else:
        outerwear_options = [[]] + [[o] for o in by_slot["outerwear"]]

    # Accessory options: at most 2 (0, 1, or 2 distinct items)
    locked_acc = locked_by_slot["accessory"]
    if len(locked_acc) == 2:
        accessory_options = [locked_acc]
    elif len(locked_acc) == 1:
        acc1 = locked_acc[0]
        acc1_id = _get_field(acc1, "id")
        other_accs = [a for a in by_slot["accessory"] if _get_field(a, "id") != acc1_id]
        accessory_options = [[acc1]] + [[acc1, a] for a in other_accs]
    else:
        accs = by_slot["accessory"]
        accessory_options = (
            [[]]
            + [[a] for a in accs]
            + [list(pair) for pair in itertools.combinations(accs, 2)]
        )

    t1_cores: list[list[Any]] = []
    if can_t1:
        t1_cores = [[t, b, s] for t in tops for b in bottoms for s in t1_shoes]

    t2_cores: list[list[Any]] = []
    if can_t2:
        t2_cores = [[f, s] for f in full_bodies for s in t2_shoes]

    n_per_core = len(outerwear_options) * len(accessory_options)
    total_candidates = (len(t1_cores) + len(t2_cores)) * n_per_core

    if total_candidates == 0:
        return [], "Unable to form valid outfits with provided constraints"

    if total_candidates <= max_candidates:
        candidates = [
            _unravel_candidate(i, t1_cores, t2_cores, outerwear_options, accessory_options)
            for i in range(total_candidates)
        ]
    else:
        rng = random.Random(seed)
        sampled_indices = rng.sample(range(total_candidates), max_candidates)
        candidates = [
            _unravel_candidate(i, t1_cores, t2_cores, outerwear_options, accessory_options)
            for i in sampled_indices
        ]

    return candidates, None


def score_candidates_batched(
    candidates: Sequence[Sequence[Any]],
    model: Any,
    batch_size: int = 256,
    device: str | torch.device | None = None,
) -> list[float]:
    """Score candidate outfits in batches with the injected compatibility model."""
    if not candidates:
        return []

    # Fast path if model is a custom lightweight callable returning list/array
    first_item = candidates[0][0]
    first_emb = _get_field(first_item, "embedding")
    dim_in = len(first_emb) if first_emb is not None else getattr(model, "dim_in", 768)

    if isinstance(model, torch.nn.Module) and list(model.parameters()):
        device = next(model.parameters()).device
    elif device is not None:
        device = torch.device(device)
    else:
        device = torch.device("cpu")

    all_scores: list[float] = []
    n = len(candidates)

    for i in range(0, n, batch_size):
        batch = candidates[i : i + batch_size]
        b = len(batch)
        max_s = max(len(c) for c in batch)

        b_embs = torch.zeros((b, max_s, dim_in), dtype=torch.float32, device=device)
        b_slots = torch.full((b, max_s), PAD_SLOT_ID, dtype=torch.long, device=device)
        b_mask = torch.ones((b, max_s), dtype=torch.bool, device=device)

        for b_idx, cand in enumerate(batch):
            for s_idx, it in enumerate(cand):
                emb = _get_field(it, "embedding")
                if emb is not None:
                    b_embs[b_idx, s_idx] = torch.as_tensor(emb, dtype=torch.float32, device=device)
                slot_str = _get_item_slot(it)
                b_slots[b_idx, s_idx] = slot_to_id(slot_str)
                b_mask[b_idx, s_idx] = False

        if hasattr(model, "score_candidates"):
            batch_scores = model.score_candidates(
                b_embs,
                candidate_slots=b_slots,
                padding_mask=b_mask,
                batch_size=batch_size,
            )
        elif hasattr(model, "score"):
            batch_scores = model.score(b_embs, slots=b_slots, padding_mask=b_mask)
        elif callable(model):
            try:
                batch_scores = model(b_embs, slots=b_slots, padding_mask=b_mask)
            except TypeError:
                batch_scores = model(b_embs)
        else:
            raise TypeError(f"Injected compatibility model {type(model)} is neither callable nor OutfitTransformer")

        if isinstance(batch_scores, torch.Tensor):
            vals = batch_scores.detach().cpu().flatten().tolist()
        elif isinstance(batch_scores, np.ndarray):
            vals = batch_scores.flatten().tolist()
        elif isinstance(batch_scores, (list, tuple)):
            vals = list(batch_scores)
        else:
            vals = [float(batch_scores)]

        all_scores.extend(vals)

    return all_scores


def explain_outfit(outfit: Sequence[Any], score: float) -> list[str]:
    """Generate rule-based explanation reasons and score tier for an outfit."""
    reasons: list[str] = []

    # 1. Slot balance check
    slots_present = {_get_item_slot(it) for it in outfit}
    if {"top", "bottom", "shoes"}.issubset(slots_present):
        reasons.append("Complete outfit: top, bottom and shoes")

    # 2. Color rules
    all_colors: list[str] = []
    for it in outfit:
        colors = _get_field(it, "colors", []) or []
        for c in colors:
            if isinstance(c, str) and c.strip():
                all_colors.append(c.strip().lower())

    unique_colors = set(all_colors)
    if unique_colors:
        accents = {c for c in unique_colors if c not in NEUTRALS}
        neutrals = {c for c in unique_colors if c in NEUTRALS}

        if len(unique_colors) == 1:
            reasons.append("Monochrome look")
        elif len(accents) == 1 and len(neutrals) >= 1:
            reasons.append("Neutral base with one accent colour")
        elif len(accents) > 3:
            reasons.append("Colour-clashing: more than 3 strong hues")

    # 3. Model score tier
    reasons.append(get_score_tier(score))

    return reasons


def select_outfits(
    scored_candidates: Sequence[tuple[list[Any], float]],
    n: int,
    mode: Literal["random", "top"] = "random",
    seed: int | None = None,
    temperature: float = 0.15,
) -> list[tuple[list[Any], float]]:
    """Select n outfits from scored candidates according to mode."""
    if not scored_candidates:
        return []

    k = min(n, len(scored_candidates))

    if mode == "top":
        # Deterministic sort: score descending, then sorted item IDs ascending for tie-breaking
        sorted_cands = sorted(
            scored_candidates,
            key=lambda item: (item[1], [-int(_get_field(x, "id", 0)) for x in item[0]]),
            reverse=True,
        )
        return sorted_cands[:k]

    # mode "random": sample without replacement from softmax(score / T)
    scores = np.array([s for _, s in scored_candidates], dtype=np.float64)
    t = max(temperature, 1e-6)
    logits = scores / t
    logits = logits - np.max(logits)
    exp_logits = np.exp(logits)
    probs = exp_logits / np.sum(exp_logits)
    probs = probs / np.sum(probs)

    rng = np.random.default_rng(seed)
    chosen_indices = rng.choice(len(scored_candidates), size=k, replace=False, p=probs)
    selected = [scored_candidates[idx] for idx in chosen_indices]
    selected.sort(key=lambda item: item[1], reverse=True)
    return selected


def generate_random_outfit(
    items: Sequence[Any],
    locked_ids: Sequence[int] | None = None,
    constraints: Any = None,
    compatibility_model: Any = None,
    mode: Literal["random", "top"] = "random",
    n: int = 5,
    seed: int | None = None,
    temperature: float = 0.15,
    max_candidates: int = 5000,
    batch_size: int = 256,
    device: str | torch.device | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Generate and score outfits matching locks and constraints."""
    if not items:
        return [], "No items provided"

    candidates, msg = enumerate_candidates(
        items=items,
        locked_ids=locked_ids,
        constraints=constraints,
        seed=seed,
        max_candidates=max_candidates,
    )
    if not candidates:
        return [], msg or "No valid outfits could be formed"

    if compatibility_model is not None:
        scores = score_candidates_batched(
            candidates,
            compatibility_model,
            batch_size=batch_size,
            device=device,
        )
    else:
        scores = [0.5] * len(candidates)

    scored_candidates = list(zip(candidates, scores))

    selected = select_outfits(
        scored_candidates,
        n=n,
        mode=mode,
        seed=seed,
        temperature=temperature,
    )

    outfits: list[dict[str, Any]] = []
    for cand, score in selected:
        item_ids = [_get_field(it, "id") for it in cand]
        reasons = explain_outfit(cand, score)
        outfits.append({
            "item_ids": item_ids,
            "score": round(float(score), 4),
            "reasons": reasons,
        })

    return outfits, None


def score_outfit_candidates(
    items: Sequence[Any],
    candidate_id_lists: Sequence[Sequence[int]],
    compatibility_model: Any,
    batch_size: int = 256,
    device: str | torch.device | None = None,
) -> tuple[list[float], list[list[str]]]:
    """Score explicit candidate id lists and explain each."""
    item_by_id = {_get_field(it, "id"): it for it in items}

    candidates: list[list[Any]] = []
    for cand_ids in candidate_id_lists:
        cand_items: list[Any] = []
        for i_id in cand_ids:
            if i_id not in item_by_id:
                raise KeyError(f"Candidate contains unknown item id {i_id}")
            cand_items.append(item_by_id[i_id])
        candidates.append(cand_items)

    if not candidates:
        return [], []

    scores = score_candidates_batched(
        candidates,
        compatibility_model,
        batch_size=batch_size,
        device=device,
    )

    reasons: list[list[str]] = []
    for cand, score in zip(candidates, scores):
        reasons.append(explain_outfit(cand, score))

    rounded_scores = [round(float(s), 4) for s in scores]
    return rounded_scores, reasons
