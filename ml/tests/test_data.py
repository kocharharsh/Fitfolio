"""Unit tests for data pipeline (load_styles, apply_label_map, make_splits)."""

from pathlib import Path
import warnings

import pandas as pd
import pytest

from src.data import (
    apply_label_map,
    get_dropped_article_types,
    load_styles,
    make_splits,
)


def test_load_styles_missing_image_handling(tmp_path: Path) -> None:
    """Test load_styles drops rows with missing images and adds path column."""
    images_dir = tmp_path / "images"
    images_dir.mkdir(parents=True)

    # Create dummy images for ids 101, 102, 103 (104 is missing)
    for img_id in [101, 102, 103]:
        (images_dir / f"{img_id}.jpg").write_bytes(b"dummy image bytes")

    styles_csv = tmp_path / "styles.csv"
    styles_csv.write_text(
        "id,articleType,productDisplayName\n"
        "101,Tshirts,Test Shirt 1\n"
        "102,Tshirts,Test Shirt 2\n"
        "103,Jeans,Test Jeans 1\n"
        "104,Jeans,Missing Image Jeans\n",
        encoding="utf-8",
    )

    df = load_styles(tmp_path)

    assert len(df) == 3
    assert set(df["id"]) == {101, 102, 103}
    assert "path" in df.columns
    for _, row in df.iterrows():
        expected_path = str(images_dir / f"{row['id']}.jpg")
        assert row["path"] == expected_path
        assert Path(row["path"]).exists()


def test_load_styles_missing_file_raises(tmp_path: Path) -> None:
    """Test load_styles raises FileNotFoundError when styles.csv is missing."""
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="styles.csv not found"):
        load_styles(empty_dir)


def test_apply_label_map_mapping() -> None:
    """Test apply_label_map maps categories, slots, and drops unmapped article types."""
    categories = {
        "t_shirt": {
            "label": "T-shirt",
            "slot": "top",
            "article_types": ["Tshirts"],
        },
        "jeans": {
            "label": "Jeans",
            "slot": "bottom",
            "article_types": ["Jeans"],
        },
    }

    raw_df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "articleType": ["Tshirts", "Jeans", "Watches", "Tshirts"],
        }
    )

    mapped_df = apply_label_map(raw_df, categories=categories)

    # Watches should be dropped
    assert len(mapped_df) == 3
    assert list(mapped_df["id"]) == [1, 2, 4]
    assert list(mapped_df["category"]) == ["t_shirt", "jeans", "t_shirt"]
    assert list(mapped_df["slot"]) == ["top", "bottom", "top"]

    # Check helper for dropped article types
    dropped_counts = get_dropped_article_types(raw_df, categories=categories)
    assert "Watches" in dropped_counts
    assert dropped_counts["Watches"] == 1


def test_apply_label_map_warning_on_absent_article_type() -> None:
    """Test apply_label_map warns when configured article types are missing from data."""
    categories = {
        "t_shirt": {
            "label": "T-shirt",
            "slot": "top",
            "article_types": ["Tshirts"],
        },
        "jacket": {
            "label": "Jacket",
            "slot": "outerwear",
            "article_types": ["Jackets", "Blazers"],
        },
    }

    raw_df = pd.DataFrame(
        {
            "id": [1],
            "articleType": ["Tshirts"],
        }
    )

    with pytest.warns(UserWarning, match="Configured article type\\(s\\) absent from dataset"):
        mapped = apply_label_map(raw_df, categories=categories)

    assert len(mapped) == 1
    assert mapped.iloc[0]["category"] == "t_shirt"


def test_make_splits_small_class_dropping() -> None:
    """Test make_splits drops classes with sample count below min_per_class."""
    # Class A: 250 items, Class B: 250 items, Class C: 50 items (< 200)
    data = []
    item_id = 1
    for cat, count in [("class_a", 250), ("class_b", 250), ("class_c", 50)]:
        for _ in range(count):
            data.append({"id": item_id, "category": cat, "slot": "top"})
            item_id += 1

    df = pd.DataFrame(data)
    splits_df = make_splits(df, val_frac=0.1, test_frac=0.1, min_per_class=200, seed=42)

    assert "class_c" not in set(splits_df["category"])
    assert set(splits_df["category"]) == {"class_a", "class_b"}
    assert len(splits_df) == 500
    assert splits_df.attrs["dropped_classes"] == {"class_c": 50}


def test_make_splits_no_overlap() -> None:
    """Test no ID appears in more than one split."""
    data = []
    for item_id in range(600):
        cat = "class_a" if item_id < 300 else "class_b"
        data.append({"id": item_id, "category": cat, "slot": "top"})

    df = pd.DataFrame(data)
    splits_df = make_splits(df, val_frac=0.1, test_frac=0.1, min_per_class=200, seed=42)

    train_ids = set(splits_df.loc[splits_df["split"] == "train", "id"])
    val_ids = set(splits_df.loc[splits_df["split"] == "val", "id"])
    test_ids = set(splits_df.loc[splits_df["split"] == "test", "id"])

    assert len(train_ids & val_ids) == 0
    assert len(train_ids & test_ids) == 0
    assert len(val_ids & test_ids) == 0
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(splits_df)


def test_make_splits_proportions_within_one_percent() -> None:
    """Test split proportions are within 1% of the target for overall and per class."""
    # 2 classes of 1000 items each = 2000 total items
    data = []
    item_id = 1
    for cat in ["class_x", "class_y"]:
        for _ in range(1000):
            data.append({"id": item_id, "category": cat, "slot": "top"})
            item_id += 1

    df = pd.DataFrame(data)
    splits_df = make_splits(df, val_frac=0.1, test_frac=0.1, min_per_class=200, seed=42)

    total_len = len(splits_df)
    train_prop = len(splits_df[splits_df["split"] == "train"]) / total_len
    val_prop = len(splits_df[splits_df["split"] == "val"]) / total_len
    test_prop = len(splits_df[splits_df["split"] == "test"]) / total_len

    # Expected: train ~ 0.80, val ~ 0.10, test ~ 0.10 (within 1% tolerance: 0.01)
    assert abs(train_prop - 0.80) <= 0.01, f"Train prop {train_prop} not within 1% of 0.80"
    assert abs(val_prop - 0.10) <= 0.01, f"Val prop {val_prop} not within 1% of 0.10"
    assert abs(test_prop - 0.10) <= 0.01, f"Test prop {test_prop} not within 1% of 0.10"

    # Per-class stratification check
    for cat in ["class_x", "class_y"]:
        cat_df = splits_df[splits_df["category"] == cat]
        cat_total = len(cat_df)
        cat_train_prop = len(cat_df[cat_df["split"] == "train"]) / cat_total
        cat_val_prop = len(cat_df[cat_df["split"] == "val"]) / cat_total
        cat_test_prop = len(cat_df[cat_df["split"] == "test"]) / cat_total

        assert abs(cat_train_prop - 0.80) <= 0.01
        assert abs(cat_val_prop - 0.10) <= 0.01
        assert abs(cat_test_prop - 0.10) <= 0.01


def test_make_splits_invalid_inputs() -> None:
    """Test validation errors for invalid arguments in make_splits."""
    df = pd.DataFrame({"id": [1, 2], "category": ["a", "b"]})

    with pytest.raises(ValueError, match="Invalid split fractions"):
        make_splits(df, val_frac=0.6, test_frac=0.5)

    with pytest.raises(ValueError, match="DataFrame must contain 'category' column"):
        make_splits(pd.DataFrame({"id": [1, 2]}), min_per_class=1)

    with pytest.raises(ValueError, match="No classes have at least min_per_class"):
        make_splits(df, min_per_class=100)


def test_make_splits_script_cli(tmp_path: Path) -> None:
    """Test make_splits CLI end-to-end with synthetic dataset."""
    from scripts.make_splits import main

    data_dir = tmp_path / "dataset"
    images_dir = data_dir / "images"
    images_dir.mkdir(parents=True)

    # Generate synthetic items: 250 Tshirts, 250 Shirts, 50 Skirts (dropped), 5 Watches (unmapped)
    rows = []
    item_id = 1
    for art, count in [("Tshirts", 250), ("Shirts", 250), ("Skirts", 50), ("Watches", 5)]:
        for _ in range(count):
            (images_dir / f"{item_id}.jpg").write_bytes(b"dummy")
            rows.append(f"{item_id},{art},Sample {item_id}")
            item_id += 1

    (data_dir / "styles.csv").write_text(
        "id,articleType,productDisplayName\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )

    out_csv = tmp_path / "output" / "splits.csv"
    summary_md = tmp_path / "output" / "summary.md"

    # Run CLI main with custom arguments
    main(
        [
            "--data-dir",
            str(data_dir),
            "--out",
            str(out_csv),
            "--summary-out",
            str(summary_md),
            "--min-per-class",
            "200",
            "--seed",
            "42",
        ]
    )

    assert out_csv.exists()
    assert summary_md.exists()

    splits_df = pd.read_csv(out_csv)
    # 250 Tshirts + 250 Shirts = 500 kept (Skirts dropped < 200, Watches dropped unmapped)
    assert len(splits_df) == 500
    assert set(splits_df.columns) == {"id", "articleType", "category", "slot", "split"}
    assert set(splits_df["split"]) == {"train", "val", "test"}
    assert set(splits_df["category"]) == {"t_shirt", "shirt"}

    summary_content = summary_md.read_text(encoding="utf-8")
    assert "skirt" in summary_content
    assert "Watches" in summary_content
    assert "500" in summary_content

