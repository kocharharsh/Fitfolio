"""Category configuration loader and validation utilities."""
from functools import lru_cache
from pathlib import Path
from typing import Any
import yaml

ALLOWED_SLOTS: frozenset[str] = frozenset(
    {"top", "bottom", "outerwear", "full_body", "shoes", "accessory"}
)

REQUIRED_FIELDS: frozenset[str] = frozenset({"label", "slot", "article_types"})

DEFAULT_CATEGORIES_PATH: Path = (
    Path(__file__).resolve().parent.parent / "configs" / "categories.yaml"
)


def load_categories(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load and validate the categories configuration from YAML.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If top-level key is missing, required fields are missing,
            unknown slots are used, or duplicate article types exist.
    """
    target_path = Path(path) if path is not None else DEFAULT_CATEGORIES_PATH
    if not target_path.exists():
        raise FileNotFoundError(f"Categories config not found: {target_path}")

    with open(target_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Categories config must be a YAML dictionary, got {type(data).__name__}")

    if "categories" not in data or not isinstance(data["categories"], dict):
        raise ValueError("Categories config must contain a top-level 'categories' mapping")

    categories: dict[str, dict[str, Any]] = data["categories"]
    if not categories:
        raise ValueError("Categories config must define at least one category")

    seen_article_types: dict[str, str] = {}

    for cat_key, cat_val in categories.items():
        if not isinstance(cat_val, dict):
            raise ValueError(f"Category '{cat_key}' must be a mapping, got {type(cat_val).__name__}")

        missing = REQUIRED_FIELDS - set(cat_val.keys())
        if missing:
            raise ValueError(
                f"Category '{cat_key}' is missing required field(s): {', '.join(sorted(missing))}"
            )

        slot = cat_val.get("slot")
        if slot not in ALLOWED_SLOTS:
            raise ValueError(
                f"Category '{cat_key}' has unknown slot '{slot}'. Allowed slots: {sorted(ALLOWED_SLOTS)}"
            )

        label = cat_val.get("label")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"Category '{cat_key}' must have a non-empty string label")

        article_types = cat_val.get("article_types")
        if not isinstance(article_types, list) or len(article_types) == 0:
            raise ValueError(f"Category '{cat_key}' must have a non-empty list of 'article_types'")

        for art_type in article_types:
            if not isinstance(art_type, str) or not art_type.strip():
                raise ValueError(
                    f"Category '{cat_key}' has invalid article type entry: {art_type!r}"
                )
            if art_type in seen_article_types:
                prev_cat = seen_article_types[art_type]
                raise ValueError(
                    f"Duplicate article type '{art_type}' in category '{cat_key}' "
                    f"(already assigned to category '{prev_cat}')"
                )
            seen_article_types[art_type] = cat_key

    return categories


@lru_cache(maxsize=16)
def _cached_categories(path_str: str) -> dict[str, dict[str, Any]]:
    return load_categories(path_str)


def get_categories(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Return loaded categories (cached by path)."""
    target_path = Path(path) if path is not None else DEFAULT_CATEGORIES_PATH
    return _cached_categories(str(target_path.resolve()))


def label_for(key: str, path: str | Path | None = None) -> str:
    """Return the display label for a category key."""
    cats = get_categories(path)
    if key not in cats:
        raise KeyError(f"Unknown category key: '{key}'. Available: {list(cats.keys())}")
    return str(cats[key]["label"])


def slot_for(key: str, path: str | Path | None = None) -> str:
    """Return the slot name for a category key."""
    cats = get_categories(path)
    if key not in cats:
        raise KeyError(f"Unknown category key: '{key}'. Available: {list(cats.keys())}")
    return str(cats[key]["slot"])
