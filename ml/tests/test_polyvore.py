"""Unit tests for Polyvore index, dataset loaders, slot mappings, and embedding extraction."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

from src.polyvore import (
    PolyvoreCompatibilityDataset,
    PolyvoreFITBDataset,
    PolyvoreIndex,
    SLOTS_ALLOWED,
)


class FakeBackbone(nn.Module):
    """Tiny fake vision backbone for testing without downloading weights."""

    def __init__(self, hidden_dim: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_dim,
            num_register_tokens=0,
            patch_size=14,
        )
        self.hidden_dim = hidden_dim
        self.dummy_param = nn.Parameter(torch.zeros(1))

    def forward(self, pixel_values: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
        b = pixel_values.shape[0]
        # 1 CLS token + 16 patch tokens
        seq_len = 17
        tokens = torch.ones(b, seq_len, self.hidden_dim, dtype=torch.float32)
        return SimpleNamespace(last_hidden_state=tokens)


class FakeProcessor:
    """Tiny fake processor for testing."""

    def __call__(self, images: list[Image.Image], return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        b = len(images)
        return {"pixel_values": torch.zeros((b, 3, 224, 224), dtype=torch.float32)}


@pytest.fixture
def synthetic_polyvore_dir(tmp_path: Path) -> Path:
    """Create a minimal synthetic Polyvore dataset directory matching real structure."""
    poly_dir = tmp_path / "polyvore"
    poly_dir.mkdir(parents=True)
    images_dir = poly_dir / "images"
    images_dir.mkdir(parents=True)
    disjoint_dir = poly_dir / "disjoint"
    disjoint_dir.mkdir(parents=True)

    # 1. Create dummy images for items 101..106 and one corrupted image 999
    for iid in range(101, 107):
        img = Image.new("RGB", (30, 40), color=(iid % 255, 100, 150))
        img.save(images_dir / f"{iid}.jpg")

    # Corrupted image file
    (images_dir / "999.jpg").write_bytes(b"not a valid jpeg header content")

    # 2. categories.csv
    cat_csv_content = [
        ["11", "sweater", "tops"],
        ["7", "skirt", "bottoms"],
        ["25", "jacket", "outerwear"],
        ["4", "dress", "all-body"],
        ["46", "heels", "shoes"],
        ["62", "necklace", "jewellery"],
    ]
    with open(poly_dir / "categories.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(cat_csv_content)

    # 3. polyvore_item_metadata.json
    metadata = {
        "101": {"category_id": "11", "semantic_category": "tops", "title": "Sweater 101"},
        "102": {"category_id": "7", "semantic_category": "bottoms", "title": "Skirt 102"},
        "103": {"category_id": "46", "semantic_category": "shoes", "title": "Heels 103"},
        "104": {"category_id": "25", "semantic_category": "outerwear", "title": "Jacket 104"},
        "105": {"category_id": "62", "semantic_category": "jewellery", "title": "Necklace 105"},
        "106": {"category_id": "99", "semantic_category": "unknown_future_alien_wear", "title": "Unknown 106"},
        "999": {"category_id": "11", "semantic_category": "tops", "title": "Corrupted 999"},
    }
    with open(poly_dir / "polyvore_item_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f)

    # 4. Outfits in disjoint/
    train_outfits = [
        {
            "set_id": "1001",
            "items": [
                {"item_id": "101", "index": 1},
                {"item_id": "102", "index": 2},
                {"item_id": "103", "index": 3},
            ],
        },
        {
            "set_id": "1002",
            "items": [
                {"item_id": "104", "index": 1},
                {"item_id": "105", "index": 2},
                {"item_id": "106", "index": 3},
            ],
        },
    ]
    with open(disjoint_dir / "train.json", "w", encoding="utf-8") as f:
        json.dump(train_outfits, f)

    valid_outfits = [
        {
            "set_id": "2001",
            "items": [
                {"item_id": "101", "index": 1},
                {"item_id": "103", "index": 2},
            ],
        }
    ]
    with open(disjoint_dir / "valid.json", "w", encoding="utf-8") as f:
        json.dump(valid_outfits, f)

    test_outfits = [
        {
            "set_id": "3001",
            "items": [
                {"item_id": "102", "index": 1},
                {"item_id": "103", "index": 2},
            ],
        }
    ]
    with open(disjoint_dir / "test.json", "w", encoding="utf-8") as f:
        json.dump(test_outfits, f)

    # 5. Compatibility files
    comp_train = [
        "1 1001_1 1001_2 1001_3",
        "0 1001_1 1002_2 1001_3",
    ]
    (disjoint_dir / "compatibility_train.txt").write_text("\n".join(comp_train) + "\n", encoding="utf-8")

    comp_test = [
        "1 3001_1 3001_2",
        "0 3001_1 1001_1",
    ]
    (disjoint_dir / "compatibility_test.txt").write_text("\n".join(comp_test) + "\n", encoding="utf-8")

    # 6. Fill-in-the-blank files
    fib_train = [
        {
            "question": ["1001_2", "1001_3"],
            "blank_position": 1,
            "answers": ["1002_1", "1001_1", "1002_2", "1002_3"],
        }
    ]
    with open(disjoint_dir / "fill_in_blank_train.json", "w", encoding="utf-8") as f:
        json.dump(fib_train, f)

    fib_test = [
        {
            "question": ["3001_1"],
            "blank_position": 2,
            "answers": ["3001_2", "1001_2", "1001_3", "1002_1"],
        }
    ]
    with open(disjoint_dir / "fill_in_blank_test.json", "w", encoding="utf-8") as f:
        json.dump(fib_test, f)

    return poly_dir


def test_polyvore_index_initialization(synthetic_polyvore_dir: Path) -> None:
    """Test PolyvoreIndex loads metadata, outfits, and resolves items."""
    index = PolyvoreIndex(data_dir=synthetic_polyvore_dir)

    assert len(index.items) == 7
    assert "101" in index.items
    assert index.items["101"]["semantic_category"] == "tops"
    assert index.items["101"]["slot"] == "top"

    # Check outfits loaded
    assert len(index.outfits["train"]) == 2
    assert len(index.outfits["valid"]) == 1
    assert len(index.outfits["test"]) == 1

    # Check token resolution
    assert index.resolve_token("1001_1") == "101"
    assert index.resolve_token("1001_2") == "102"
    assert index.resolve_token("1002_2") == "105"
    assert index.resolve_token("3001_1") == "102"

    with pytest.raises(KeyError):
        index.resolve_token("non_existent_token_1")


def test_slot_mapping_assignments(synthetic_polyvore_dir: Path) -> None:
    """Test standard semantic categories map to valid Fitfolio slots."""
    index = PolyvoreIndex(data_dir=synthetic_polyvore_dir)

    assert index.get_slot("101") == "top"
    assert index.get_slot("102") == "bottom"
    assert index.get_slot("103") == "shoes"
    assert index.get_slot("104") == "outerwear"
    assert index.get_slot("105") == "accessory"

    # All assigned slots must be from SLOTS_ALLOWED
    for item_info in index.items.values():
        if item_info["slot"] is not None:
            assert item_info["slot"] in SLOTS_ALLOWED


def test_unknown_category_default_skipped(synthetic_polyvore_dir: Path) -> None:
    """Test unknown category defaults to slot=None, is skipped and counted."""
    index = PolyvoreIndex(data_dir=synthetic_polyvore_dir, map_unknown_to_accessory=False)

    item106 = index.get_item("106")
    assert item106["slot"] is None
    assert index.get_slot("106") is None
    assert "unknown_future_alien_wear" in index.unknown_category_counts
    assert index.unknown_category_counts["unknown_future_alien_wear"] == 1


def test_unknown_category_approved_mapping(synthetic_polyvore_dir: Path) -> None:
    """Test unknown category maps to 'accessory' when explicitly approved."""
    index = PolyvoreIndex(data_dir=synthetic_polyvore_dir, map_unknown_to_accessory=True)

    item106 = index.get_item("106")
    assert item106["slot"] == "accessory"
    assert index.get_slot("106") == "accessory"


def test_load_train_outfits(synthetic_polyvore_dir: Path) -> None:
    """Test loading outfits for training."""
    index = PolyvoreIndex(data_dir=synthetic_polyvore_dir)
    train_outfits = index.load_train_outfits("train")

    assert len(train_outfits) == 2
    assert train_outfits[0]["set_id"] == "1001"
    assert len(train_outfits[0]["items"]) == 3
    assert train_outfits[0]["items"][0]["item_id"] == "101"
    assert train_outfits[0]["items"][0]["slot"] == "top"


def test_load_compatibility_pairs(synthetic_polyvore_dir: Path) -> None:
    """Test loading compatibility evaluation pairs."""
    index = PolyvoreIndex(data_dir=synthetic_polyvore_dir)
    pairs = index.load_compatibility_pairs("train")

    assert len(pairs) == 2
    assert pairs[0]["label"] == 1
    assert pairs[0]["item_ids"] == ["101", "102", "103"]
    assert pairs[1]["label"] == 0
    assert pairs[1]["item_ids"] == ["101", "105", "103"]


def test_load_fitb_questions(synthetic_polyvore_dir: Path) -> None:
    """Test loading fill-in-the-blank questions and identifying ground truth answer."""
    index = PolyvoreIndex(data_dir=synthetic_polyvore_dir)
    questions = index.load_fitb_questions("train")

    assert len(questions) == 1
    q = questions[0]
    assert q["question_item_ids"] == ["102", "103"]
    assert q["blank_position"] == 1
    assert len(q["answer_item_ids"]) == 4
    # The correct answer in fib_train is at index 1 ("1001_1" -> item 101)
    assert q["ground_truth_index"] == 1
    assert q["answer_item_ids"][q["ground_truth_index"]] == "101"


def test_compatibility_dataset(synthetic_polyvore_dir: Path) -> None:
    """Test PyTorch dataset wrapping compatibility pairs."""
    index = PolyvoreIndex(data_dir=synthetic_polyvore_dir)
    pairs = index.load_compatibility_pairs("test")
    dataset = PolyvoreCompatibilityDataset(pairs)

    assert len(dataset) == 2
    items, label = dataset[0]
    assert items == ["102", "103"]
    assert label == 1


def test_fitb_dataset(synthetic_polyvore_dir: Path) -> None:
    """Test PyTorch dataset wrapping fill-in-the-blank questions."""
    index = PolyvoreIndex(data_dir=synthetic_polyvore_dir)
    questions = index.load_fitb_questions("test")
    dataset = PolyvoreFITBDataset(questions)

    assert len(dataset) == 1
    q_items, a_items, gt_idx = dataset[0]
    assert q_items == ["102"]
    assert len(a_items) == 4
    assert gt_idx == 0
    assert a_items[gt_idx] == "103"


def test_statistics_and_overlap(synthetic_polyvore_dir: Path) -> None:
    """Test dataset empirical statistics computation."""
    index = PolyvoreIndex(data_dir=synthetic_polyvore_dir)
    stats = index.get_statistics()

    assert stats["splits"]["train"]["outfits_count"] == 2
    assert stats["splits"]["valid"]["outfits_count"] == 1
    assert stats["splits"]["test"]["outfits_count"] == 1
    assert stats["total_unique_items_across_splits"] == 6

    # In synthetic fixtures:
    # train has items {101, 102, 103, 104, 105, 106}
    # test has items {102, 103} -> overlap is 2
    assert stats["item_overlaps"]["train_test"] == 2


def test_extract_polyvore_embeddings_synthetic(
    synthetic_polyvore_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test extract_polyvore_embeddings with chunks, resume, and corrupted image skipping."""
    from scripts import extract_polyvore_embeddings

    # Mock load_backbone to avoid network access or real model downloads
    fake_model = FakeBackbone(hidden_dim=16)
    fake_processor = FakeProcessor()
    monkeypatch.setattr(
        extract_polyvore_embeddings,
        "load_backbone",
        lambda *args, **kwargs: (fake_model, fake_processor),
    )

    # Add corrupted item 999 to test outfit to verify error handling
    test_file = synthetic_polyvore_dir / "disjoint" / "test.json"
    with open(test_file, "r", encoding="utf-8") as f:
        test_outfits = json.load(f)
    test_outfits.append({
        "set_id": "3002",
        "items": [{"item_id": "999", "index": 1}],
    })
    with open(test_file, "w", encoding="utf-8") as f:
        json.dump(test_outfits, f)

    out_dir = tmp_path / "test_features"

    # Run extraction with chunk_size=2 to test chunking
    ret = extract_polyvore_embeddings.main([
        "--data-dir", str(synthetic_polyvore_dir),
        "--out", str(out_dir),
        "--tag", "synthetic_test",
        "--device", "cpu",
        "--workers", "0",
        "--chunk-size", "2",
        "--force",
    ])
    assert ret == 0

    npy_file = out_dir / "polyvore_synthetic_test.npy"
    index_file = out_dir / "polyvore_synthetic_test_index.json"
    assert npy_file.exists()
    assert index_file.exists()

    embs = np.load(npy_file)
    with open(index_file, "r", encoding="utf-8") as f:
        index_data = json.load(f)

    # 6 valid items (101..106); corrupted item 999 was skipped
    assert len(index_data) == 6
    assert "999" not in index_data
    assert embs.shape == (6, 16)
    assert embs.dtype == np.float16

    # Test resume behavior: with --resume and already completed files, should exit gracefully
    ret_resume = extract_polyvore_embeddings.main([
        "--data-dir", str(synthetic_polyvore_dir),
        "--out", str(out_dir),
        "--tag", "synthetic_test",
        "--device", "cpu",
        "--workers", "0",
        "--resume",
    ])
    assert ret_resume == 0

