"""Unit tests for random outfit generator, constraint filtering, and rule-based reasons."""
from __future__ import annotations

import itertools
import pytest
import torch
import torch.nn as nn

from src.generator import (
    SCORE_TIER_DECENT,
    SCORE_TIER_STRONG,
    enumerate_candidates,
    explain_outfit,
    filter_items_by_constraints,
    generate_random_outfit,
    get_score_tier,
    item_matches_constraints,
    score_candidates_batched,
    score_outfit_candidates,
    select_outfits,
    validate_locks,
)


class FakeItem:
    """Lightweight item representation for unit testing."""

    def __init__(
        self,
        item_id: int,
        slot: str,
        category: str = "",
        embedding: list[float] | None = None,
        colors: list[str] | None = None,
        occasions: list[str] | None = None,
        seasons: list[str] | None = None,
        styles: list[str] | None = None,
    ) -> None:
        self.id = item_id
        self.slot = slot
        self.category = category or slot
        self.embedding = embedding if embedding is not None else [float(item_id)] * 8
        self.colors = colors or []
        self.occasions = occasions if occasions is not None else []
        self.seasons = seasons if seasons is not None else []
        self.styles = styles if styles is not None else []

    def __repr__(self) -> str:
        return f"FakeItem(id={self.id}, slot={self.slot})"


class FakeCompatibilityModel(nn.Module):
    """Deterministic fake compatibility scorer for tests."""

    def __init__(self, dim_in: int = 8) -> None:
        super().__init__()
        self.dim_in = dim_in
        self.weight = nn.Parameter(torch.ones(dim_in, dtype=torch.float32))

    def score_candidates(
        self,
        candidate_item_embeddings: torch.Tensor,
        candidate_slots: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        batch_size: int = 256,
    ) -> torch.Tensor:
        # candidate_item_embeddings: (N, S, D)
        if padding_mask is not None:
            mask = (~padding_mask).float().unsqueeze(-1)
            counts = mask.sum(dim=1).clamp(min=1.0)
            mean_emb = (candidate_item_embeddings * mask).sum(dim=1) / counts
        else:
            mean_emb = candidate_item_embeddings.mean(dim=1)

        raw = (mean_emb * self.weight.to(mean_emb.device)).sum(dim=-1)
        return torch.sigmoid(raw / 10.0)


@pytest.fixture
def fake_model() -> FakeCompatibilityModel:
    return FakeCompatibilityModel(dim_in=8)


@pytest.fixture
def sample_wardrobe() -> list[FakeItem]:
    """A standard wardrobe with tops, bottoms, shoes, outerwear, accessories."""
    items: list[FakeItem] = [
        # Tops
        FakeItem(1, "top", "t_shirt", colors=["black"], occasions=["casual"], seasons=["summer"]),
        FakeItem(2, "top", "shirt", colors=["white"], occasions=["formal"], seasons=["spring"]),
        FakeItem(3, "top", "kurta", colors=["blue"], occasions=["casual", "festive"], seasons=[]),
        # Bottoms
        FakeItem(4, "bottom", "jeans", colors=["navy"], occasions=["casual"], seasons=[]),
        FakeItem(5, "bottom", "trousers", colors=["grey"], occasions=["formal"], seasons=["winter"]),
        # Shoes
        FakeItem(6, "shoes", "casual_shoes", colors=["white"], occasions=["casual"], seasons=[]),
        FakeItem(7, "shoes", "formal_shoes", colors=["black"], occasions=["formal"], seasons=[]),
        # Outerwear
        FakeItem(8, "outerwear", "jacket", colors=["brown"], occasions=["casual"], seasons=["winter"]),
        # Accessories
        FakeItem(9, "accessory", "belt", colors=["black"]),
        FakeItem(10, "accessory", "sunglasses", colors=["black"]),
    ]
    return items


# ---------------------------------------------------------------------------
# Test 1: Locks respected and conflict detection
# ---------------------------------------------------------------------------
def test_locks_respected(sample_wardrobe: list[FakeItem], fake_model: FakeCompatibilityModel) -> None:
    """All generated outfits must contain all locked item IDs."""
    locked_ids = [1, 6]  # top 1 and shoes 6
    outfits, msg = generate_random_outfit(
        items=sample_wardrobe,
        locked_ids=locked_ids,
        compatibility_model=fake_model,
        n=5,
        seed=42,
    )
    assert msg is None
    assert len(outfits) > 0
    for out in outfits:
        assert 1 in out["item_ids"], f"Locked top 1 missing in {out['item_ids']}"
        assert 6 in out["item_ids"], f"Locked shoes 6 missing in {out['item_ids']}"


def test_locked_items_conflict_two_items_in_one_slot(sample_wardrobe: list[FakeItem]) -> None:
    """Locking two tops is impossible and returns empty result with message."""
    locked_ids = [1, 2]  # Both are slot 'top'
    candidates, msg = enumerate_candidates(sample_wardrobe, locked_ids=locked_ids)
    assert len(candidates) == 0
    assert msg is not None
    assert "multiple items in slot 'top'" in msg.lower() or "conflict" in msg.lower()


def test_locked_items_conflict_impossible_template(sample_wardrobe: list[FakeItem]) -> None:
    """Locking full_body and top creates an impossible template."""
    dress = FakeItem(11, "full_body", "dress")
    wardrobe = sample_wardrobe + [dress]
    locked_ids = [11, 1]  # dress + top
    candidates, msg = enumerate_candidates(wardrobe, locked_ids=locked_ids)
    assert len(candidates) == 0
    assert msg is not None
    assert "impossible template" in msg.lower()


def test_locked_items_conflict_too_many_accessories(sample_wardrobe: list[FakeItem]) -> None:
    """Locking 3 accessories violates at most 2 accessories constraint."""
    acc3 = FakeItem(12, "accessory", "cap_hat")
    wardrobe = sample_wardrobe + [acc3]
    locked_ids = [9, 10, 12]  # 3 accessories
    candidates, msg = enumerate_candidates(wardrobe, locked_ids=locked_ids)
    assert len(candidates) == 0
    assert msg is not None
    assert "at most 2 accessories" in msg.lower() or "conflict" in msg.lower()


def test_locked_item_violates_constraints(sample_wardrobe: list[FakeItem]) -> None:
    """If a locked item does not satisfy constraints, return empty result with message."""
    # Item 2 is formal, constraint is casual
    candidates, msg = enumerate_candidates(
        sample_wardrobe,
        locked_ids=[2],
        constraints={"occasion": "casual"},
    )
    assert len(candidates) == 0
    assert msg is not None
    assert "does not satisfy" in msg.lower() or "conflict" in msg.lower()


# ---------------------------------------------------------------------------
# Test 2: Constraints respected and unknown tags pass
# ---------------------------------------------------------------------------
def test_constraints_respected_and_unknown_pass() -> None:
    """Items with empty lists for a constraint pass (treated as unknown / wildcard)."""
    item_match = FakeItem(1, "top", occasions=["casual"])
    item_unknown = FakeItem(2, "bottom", occasions=[])  # empty list: unknown
    item_mismatch = FakeItem(3, "shoes", occasions=["formal"])

    constraints = {"occasion": "casual"}
    assert item_matches_constraints(item_match, constraints) is True
    assert item_matches_constraints(item_unknown, constraints) is True
    assert item_matches_constraints(item_mismatch, constraints) is False

    # Case-insensitive check
    assert item_matches_constraints(FakeItem(4, "top", occasions=["CASUAL"]), constraints) is True


def test_candidate_enumeration_filters_by_constraints(sample_wardrobe: list[FakeItem]) -> None:
    """Items conflicting with constraints must not appear in any candidate outfit."""
    candidates, msg = enumerate_candidates(
        sample_wardrobe,
        constraints={"occasion": "formal"},
    )
    assert msg is None
    assert len(candidates) > 0
    for cand in candidates:
        cand_ids = [it.id for it in cand]
        # Item 1 is casual-only, item 3 is casual/festive, item 4 is casual-only, item 6 is casual-only
        assert 1 not in cand_ids
        assert 4 not in cand_ids
        assert 6 not in cand_ids


# ---------------------------------------------------------------------------
# Test 3: Same seed -> same output
# ---------------------------------------------------------------------------
def test_same_seed_same_output(sample_wardrobe: list[FakeItem], fake_model: FakeCompatibilityModel) -> None:
    """Calling random_outfit with the same seed produces identical results."""
    out1, msg1 = generate_random_outfit(
        items=sample_wardrobe,
        compatibility_model=fake_model,
        mode="random",
        n=4,
        seed=12345,
    )
    out2, msg2 = generate_random_outfit(
        items=sample_wardrobe,
        compatibility_model=fake_model,
        mode="random",
        n=4,
        seed=12345,
    )
    assert msg1 is None and msg2 is None
    assert len(out1) == len(out2) == 4
    for o1, o2 in zip(out1, out2):
        assert o1["item_ids"] == o2["item_ids"]
        assert pytest.approx(o1["score"], abs=1e-4) == o2["score"]
        assert o1["reasons"] == o2["reasons"]


# ---------------------------------------------------------------------------
# Test 4: Different seeds -> different outputs
# ---------------------------------------------------------------------------
def test_different_seeds_different_outputs(fake_model: FakeCompatibilityModel) -> None:
    """Calling random_outfit with different seeds produces varied selections."""
    # Build a larger wardrobe with distinct item embeddings to give varied scores
    items: list[FakeItem] = []
    for i in range(5):
        items.append(FakeItem(10 + i, "top", embedding=[float(i)] * 8))
        items.append(FakeItem(20 + i, "bottom", embedding=[float(i * 2)] * 8))
        items.append(FakeItem(30 + i, "shoes", embedding=[float(i * 3)] * 8))

    out1, _ = generate_random_outfit(
        items=items,
        compatibility_model=fake_model,
        mode="random",
        n=3,
        seed=100,
        temperature=0.5,
    )
    out2, _ = generate_random_outfit(
        items=items,
        compatibility_model=fake_model,
        mode="random",
        n=3,
        seed=999,
        temperature=0.5,
    )
    ids1 = [tuple(sorted(o["item_ids"])) for o in out1]
    ids2 = [tuple(sorted(o["item_ids"])) for o in out2]
    assert ids1 != ids2, f"Expected different selections with different seeds, got {ids1}"


# ---------------------------------------------------------------------------
# Test 5: No duplicate outfits
# ---------------------------------------------------------------------------
def test_no_duplicate_outfits(sample_wardrobe: list[FakeItem], fake_model: FakeCompatibilityModel) -> None:
    """Outfits returned must all be distinct combinations of item IDs."""
    outfits, msg = generate_random_outfit(
        items=sample_wardrobe,
        compatibility_model=fake_model,
        mode="random",
        n=15,
        seed=42,
    )
    assert msg is None
    combos = [tuple(sorted(o["item_ids"])) for o in outfits]
    assert len(combos) == len(set(combos)), f"Found duplicate outfits in {combos}"


# ---------------------------------------------------------------------------
# Test 6: Wardrobes with missing slots -> empty result with a message
# ---------------------------------------------------------------------------
def test_wardrobe_missing_shoes_returns_empty_with_message() -> None:
    """A wardrobe with tops and bottoms but no shoes cannot form an outfit."""
    items = [
        FakeItem(1, "top"),
        FakeItem(2, "bottom"),
    ]
    candidates, msg = enumerate_candidates(items)
    assert len(candidates) == 0
    assert msg is not None
    assert "shoes" in msg.lower()


def test_wardrobe_missing_bottom_returns_empty_with_message() -> None:
    """A wardrobe with top and shoes but no bottom or full_body cannot form an outfit."""
    items = [
        FakeItem(1, "top"),
        FakeItem(6, "shoes"),
    ]
    candidates, msg = enumerate_candidates(items)
    assert len(candidates) == 0
    assert msg is not None
    assert "missing" in msg.lower()


def test_locked_full_body_missing_shoes_returns_message() -> None:
    """A locked full_body without shoes returns empty with message."""
    items = [
        FakeItem(1, "full_body"),
    ]
    candidates, msg = enumerate_candidates(items, locked_ids=[1])
    assert len(candidates) == 0
    assert msg is not None
    assert "shoes" in msg.lower()


# ---------------------------------------------------------------------------
# Test 7: Mode "top" really returns highest scores deterministically
# ---------------------------------------------------------------------------
def test_mode_top_returns_highest_scores(sample_wardrobe: list[FakeItem]) -> None:
    """Mode 'top' strictly returns the outfits with the highest compatibility scores."""
    # Custom scorer where score is proportional to sum of item IDs
    class SumIdScorer:
        def score_candidates(self, item_embeddings, candidate_slots=None, padding_mask=None, batch_size=256):
            return item_embeddings.sum(dim=(1, 2))

    scorer = SumIdScorer()
    outfits, msg = generate_random_outfit(
        items=sample_wardrobe,
        compatibility_model=scorer,
        mode="top",
        n=3,
    )
    assert msg is None
    assert len(outfits) == 3
    # Check strictly descending order
    scores = [o["score"] for o in outfits]
    assert scores == sorted(scores, reverse=True)

    # Enumerate all candidates and find maximum possible score
    all_cands, _ = enumerate_candidates(sample_wardrobe)
    all_scores = [sum(it.embedding[0] * len(it.embedding) for it in cand) for cand in all_cands]
    top_score_possible = max(all_scores)
    assert pytest.approx(outfits[0]["score"], abs=1e-4) == top_score_possible


# ---------------------------------------------------------------------------
# Test 8: Large candidate sets are capped at 5000
# ---------------------------------------------------------------------------
def test_large_candidate_sets_are_capped() -> None:
    """Wardrobe with >5000 combinations is capped at exactly 5000 sampled candidates."""
    # 10 tops, 10 bottoms, 10 shoes, 5 outerwear, 10 accessories
    # Core: 10 * 10 * 10 = 1000
    # Outerwear: 1 + 5 = 6
    # Accessory: 1 + 10 + 45 = 56
    # Total combinations = 1000 * 6 * 56 = 336,000 > 5000
    items: list[FakeItem] = []
    item_id = 1
    for _ in range(10):
        items.append(FakeItem(item_id, "top"))
        item_id += 1
    for _ in range(10):
        items.append(FakeItem(item_id, "bottom"))
        item_id += 1
    for _ in range(10):
        items.append(FakeItem(item_id, "shoes"))
        item_id += 1
    for _ in range(5):
        items.append(FakeItem(item_id, "outerwear"))
        item_id += 1
    for _ in range(10):
        items.append(FakeItem(item_id, "accessory"))
        item_id += 1

    candidates, msg = enumerate_candidates(items, seed=42, max_candidates=5000)
    assert msg is None
    assert len(candidates) == 5000
    # Verify no duplicates among sampled candidates
    cand_tuples = [tuple(sorted(it.id for it in c)) for c in candidates]
    assert len(cand_tuples) == len(set(cand_tuples))


# ---------------------------------------------------------------------------
# Test 9: Reason generation and quality tiers
# ---------------------------------------------------------------------------
def test_reasons_neutral_base_with_one_accent() -> None:
    """Neutral base (black, white) with 1 accent (blue) produces expected reason."""
    outfit = [
        FakeItem(1, "top", colors=["blue"]),     # 1 accent
        FakeItem(2, "bottom", colors=["black"]),  # neutral
        FakeItem(3, "shoes", colors=["white"]),   # neutral
    ]
    reasons = explain_outfit(outfit, score=0.85)
    assert "Complete outfit: top, bottom and shoes" in reasons
    assert "Neutral base with one accent colour" in reasons
    assert "Strong match" in reasons


def test_reasons_monochrome_look() -> None:
    """All items having the same color produces 'Monochrome look'."""
    outfit = [
        FakeItem(1, "top", colors=["black"]),
        FakeItem(2, "bottom", colors=["black"]),
        FakeItem(3, "shoes", colors=["black"]),
    ]
    reasons = explain_outfit(outfit, score=0.72)
    assert "Monochrome look" in reasons
    assert "Strong match" in reasons


def test_reasons_colour_clashing() -> None:
    """More than 3 strong hues produces 'Colour-clashing: more than 3 strong hues'."""
    outfit = [
        FakeItem(1, "top", colors=["red"]),
        FakeItem(2, "bottom", colors=["yellow"]),
        FakeItem(3, "shoes", colors=["green"]),
        FakeItem(4, "outerwear", colors=["purple"]),
    ]
    reasons = explain_outfit(outfit, score=0.35)
    assert "Colour-clashing: more than 3 strong hues" in reasons
    assert "Weak match" in reasons


def test_score_tiers() -> None:
    """Documented thresholds: >=0.70 strong, >=0.40 decent, <0.40 weak."""
    assert get_score_tier(0.95) == "Strong match"
    assert get_score_tier(0.70) == "Strong match"
    assert get_score_tier(0.69) == "Decent match"
    assert get_score_tier(0.40) == "Decent match"
    assert get_score_tier(0.39) == "Weak match"
    assert get_score_tier(0.10) == "Weak match"


# ---------------------------------------------------------------------------
# Test 10: Explicit candidate scoring (/score_outfits logic)
# ---------------------------------------------------------------------------
def test_score_outfit_candidates_happy_path(sample_wardrobe: list[FakeItem], fake_model: FakeCompatibilityModel) -> None:
    """score_outfit_candidates returns scores and reasons in the requested order."""
    candidates = [[1, 4, 6], [2, 5, 7]]
    scores, reasons = score_outfit_candidates(
        items=sample_wardrobe,
        candidate_id_lists=candidates,
        compatibility_model=fake_model,
    )
    assert len(scores) == 2
    assert len(reasons) == 2
    for s in scores:
        assert 0.0 <= s <= 1.0


def test_score_outfit_candidates_unknown_id_raises_keyerror(sample_wardrobe: list[FakeItem], fake_model: FakeCompatibilityModel) -> None:
    """Unknown item id in candidate list raises KeyError for 400 response handling."""
    candidates = [[1, 4, 999]]
    with pytest.raises(KeyError) as exc:
        score_outfit_candidates(
            items=sample_wardrobe,
            candidate_id_lists=candidates,
            compatibility_model=fake_model,
        )
    assert "999" in str(exc.value)
