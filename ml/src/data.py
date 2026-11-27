"""Data pipeline utilities for loading, mapping, and splitting fashion styles dataset."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import warnings

import pandas as pd
from sklearn.model_selection import train_test_split

from src.categories import get_categories


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve the dataset directory, checking standard naming variants."""
    if data_dir is not None:
        p = Path(data_dir)
        # If styles.csv exists in p, p is valid
        if (p / "styles.csv").exists():
            return p.resolve()

        # Check alternative case/dash variations in parent dir
        parent = p.parent
        name_lower = p.name.lower()
        if name_lower in ("fashion-product-images-small", "fashionproductimagessmall"):
            alt1 = parent / "FashionProductImagesSmall"
            if (alt1 / "styles.csv").exists():
                return alt1.resolve()
            alt2 = parent / "fashion-product-images-small"
            if (alt2 / "styles.csv").exists():
                return alt2.resolve()

        # If explicitly passed but not found, return p so caller gets clear error on p
        return p

    # If data_dir is None, check common workspace defaults
    defaults = [
        Path("data/FashionProductImagesSmall"),
        Path("data/fashion-product-images-small"),
        Path("ml/data/FashionProductImagesSmall"),
        Path("ml/data/fashion-product-images-small"),
    ]
    for cand in defaults:
        if (cand / "styles.csv").exists():
            return cand.resolve()

    return defaults[0]


def load_styles(data_dir: str | Path) -> pd.DataFrame:
    """Load styles.csv from data_dir, add image path, and drop rows with missing images.

    Args:
        data_dir: Directory containing styles.csv and an images/ subdirectory.

    Returns:
        pd.DataFrame with existing styles and a 'path' column.

    Raises:
        FileNotFoundError: If data_dir or styles.csv does not exist.
    """
    resolved_dir = resolve_data_dir(data_dir)
    styles_file = resolved_dir / "styles.csv"
    images_dir = resolved_dir / "images"

    if not styles_file.exists():
        raise FileNotFoundError(f"styles.csv not found in {resolved_dir}")

    df = pd.read_csv(styles_file, on_bad_lines="skip")

    # Fast existence check against directory contents without reading image files
    if images_dir.exists():
        existing_filenames = set(os.listdir(images_dir))
    else:
        existing_filenames = set()

    has_image = df["id"].apply(lambda x: f"{x}.jpg" in existing_filenames)
    dropped_count = int((~has_image).sum())
    print(f"Dropped {dropped_count} rows with missing images.")

    valid_df = df[has_image].copy()
    valid_df["path"] = valid_df["id"].apply(lambda x: str(images_dir / f"{x}.jpg"))
    valid_df = valid_df.reset_index(drop=True)
    return valid_df


def apply_label_map(
    df: pd.DataFrame,
    categories: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Add category and slot columns using configured article_types; drop unmapped rows.

    Args:
        df: Input DataFrame containing an 'articleType' column.
        categories: Category mapping dictionary. If None, loaded from categories.yaml.

    Returns:
        pd.DataFrame with 'category' and 'slot' columns added, unmapped rows dropped.
    """
    if categories is None:
        categories = get_categories()

    article_to_cat: dict[str, str] = {}
    article_to_slot: dict[str, str] = {}
    for cat_key, cat_val in categories.items():
        slot = cat_val.get("slot", "")
        for art_type in cat_val.get("article_types", []):
            article_to_cat[art_type] = cat_key
            article_to_slot[art_type] = slot

    configured_article_types = set(article_to_cat.keys())
    data_article_types = (
        set(df["articleType"].dropna().unique()) if "articleType" in df.columns else set()
    )
    absent = configured_article_types - data_article_types
    if absent:
        warnings.warn(
            f"Configured article type(s) absent from dataset: {sorted(absent)}",
            UserWarning,
            stacklevel=2,
        )

    out_df = df.copy()
    out_df["category"] = out_df["articleType"].map(article_to_cat)
    out_df["slot"] = out_df["articleType"].map(article_to_slot)
    out_df = out_df.dropna(subset=["category"]).reset_index(drop=True)
    return out_df


def get_dropped_article_types(
    df: pd.DataFrame,
    categories: dict[str, dict[str, Any]] | None = None,
) -> pd.Series:
    """Return counts of article types that are not mapped by categories config."""
    if categories is None:
        categories = get_categories()

    mapped_article_types: set[str] = set()
    for cat_val in categories.values():
        for art_type in cat_val.get("article_types", []):
            mapped_article_types.add(art_type)

    unmapped = df[~df["articleType"].isin(mapped_article_types)]
    return unmapped["articleType"].value_counts()


def make_splits(
    df: pd.DataFrame,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    min_per_class: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """Create stratified train/val/test splits, dropping classes below min_per_class.

    Args:
        df: Input DataFrame containing 'id' and 'category' columns.
        val_frac: Fraction of kept dataset for validation (default: 0.1).
        test_frac: Fraction of kept dataset for testing (default: 0.1).
        min_per_class: Minimum number of samples required for a class to be kept.
        seed: Random seed for stratified splitting.

    Returns:
        pd.DataFrame with 'split' column ('train', 'val', or 'test').
        Dropped classes dictionary is accessible via df.attrs['dropped_classes'].

    Raises:
        ValueError: On invalid fractions, missing required columns, or empty filtered dataset.
    """
    if val_frac <= 0 or test_frac <= 0 or (val_frac + test_frac) >= 1.0:
        raise ValueError(
            f"Invalid split fractions: val_frac={val_frac}, test_frac={test_frac}. "
            "Expected val_frac > 0, test_frac > 0, and val_frac + test_frac < 1.0"
        )

    if "category" not in df.columns:
        raise ValueError("DataFrame must contain 'category' column for stratified splitting.")
    if "id" not in df.columns:
        raise ValueError("DataFrame must contain 'id' column.")

    counts = df["category"].value_counts()
    dropped_mask = counts < min_per_class
    dropped_classes: dict[str, int] = counts[dropped_mask].to_dict()

    if dropped_classes:
        print(
            f"Dropped {len(dropped_classes)} class(es) with fewer than {min_per_class} samples: "
            f"{dropped_classes}"
        )

    kept_classes = counts[~dropped_mask].index
    filtered_df = df[df["category"].isin(kept_classes)].copy()
    if filtered_df.empty:
        raise ValueError(f"No classes have at least min_per_class={min_per_class} samples.")

    # First split: train+val vs test
    train_val_df, test_df = train_test_split(
        filtered_df,
        test_size=test_frac,
        stratify=filtered_df["category"],
        random_state=seed,
    )

    # Second split: train vs val from train+val
    val_relative = val_frac / (1.0 - test_frac)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_relative,
        stratify=train_val_df["category"],
        random_state=seed,
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    result = pd.concat([train_df, val_df, test_df], ignore_index=True)
    result.attrs["dropped_classes"] = dropped_classes

    # Integrity verification
    train_ids = set(result.loc[result["split"] == "train", "id"])
    val_ids = set(result.loc[result["split"] == "val", "id"])
    test_ids = set(result.loc[result["split"] == "test", "id"])

    assert not (train_ids & val_ids), "Overlap between train and val IDs"
    assert not (train_ids & test_ids), "Overlap between train and test IDs"
    assert not (val_ids & test_ids), "Overlap between val and test IDs"

    return result
