"""Tests for category loader and validation rules."""
from pathlib import Path
import pytest
import yaml

from src.categories import (
    ALLOWED_SLOTS,
    get_categories,
    label_for,
    load_categories,
    slot_for,
)


def test_load_categories_real_config():
    """Verify loading the real categories.yaml file."""
    cats = load_categories()
    assert len(cats) == 23
    assert "t_shirt" in cats
    assert cats["t_shirt"]["label"] == "T-shirt"
    assert cats["t_shirt"]["slot"] == "top"
    assert "Tshirts" in cats["t_shirt"]["article_types"]


def test_label_and_slot_for():
    """Verify label_for and slot_for helper functions."""
    assert label_for("jeans") == "Jeans"
    assert slot_for("jeans") == "bottom"
    assert label_for("sunglasses") == "Sunglasses"
    assert slot_for("sunglasses") == "accessory"

    with pytest.raises(KeyError):
        label_for("non_existent_category")

    with pytest.raises(KeyError):
        slot_for("non_existent_category")


def test_load_categories_file_not_found(tmp_path: Path):
    """Missing file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_categories(tmp_path / "missing.yaml")


def test_load_categories_missing_top_level(tmp_path: Path):
    """Missing 'categories' top-level key raises ValueError."""
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(yaml.dump({"other_key": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="top-level 'categories'"):
        load_categories(bad_yaml)


def test_load_categories_missing_field(tmp_path: Path):
    """Missing required field raises ValueError."""
    bad_yaml = tmp_path / "bad.yaml"
    content = {
        "categories": {
            "item1": {
                "label": "Item 1",
                # missing 'slot'
                "article_types": ["Type 1"],
            }
        }
    }
    bad_yaml.write_text(yaml.dump(content), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required field"):
        load_categories(bad_yaml)


def test_load_categories_unknown_slot(tmp_path: Path):
    """Unknown slot raises ValueError with allowed slots listed."""
    bad_yaml = tmp_path / "bad.yaml"
    content = {
        "categories": {
            "item1": {
                "label": "Item 1",
                "slot": "space_suit",
                "article_types": ["Type 1"],
            }
        }
    }
    bad_yaml.write_text(yaml.dump(content), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown slot 'space_suit'"):
        load_categories(bad_yaml)


def test_load_categories_duplicate_article_type(tmp_path: Path):
    """Duplicate article type across categories raises ValueError."""
    bad_yaml = tmp_path / "bad.yaml"
    content = {
        "categories": {
            "cat_a": {
                "label": "Cat A",
                "slot": "top",
                "article_types": ["Shirts", "SharedType"],
            },
            "cat_b": {
                "label": "Cat B",
                "slot": "bottom",
                "article_types": ["Jeans", "SharedType"],
            },
        }
    }
    bad_yaml.write_text(yaml.dump(content), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate article type 'SharedType'"):
        load_categories(bad_yaml)


def test_load_categories_empty_categories(tmp_path: Path):
    """Empty categories dictionary raises ValueError."""
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(yaml.dump({"categories": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="at least one category"):
        load_categories(bad_yaml)
