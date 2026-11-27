"""Polyvore dataset index, item-to-slot mapping, and evaluation loaders."""

from __future__ import annotations

from collections import Counter
import csv
import json
import logging
from pathlib import Path
from typing import Any, Sequence
import yaml
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

SLOTS_ALLOWED = ("top", "bottom", "outerwear", "full_body", "shoes", "accessory")


def load_slots_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the slot mapping configuration file.

    Args:
        config_path: Path to polyvore_slots.yaml. If None, resolves from default config dir.

    Returns:
        Dictionary containing slots_allowed, semantic_categories, and categories mapping.

    Raises:
        FileNotFoundError: If the configuration file cannot be found.
    """
    if config_path is None:
        candidates = [
            Path(__file__).resolve().parent.parent / "configs" / "polyvore_slots.yaml",
            Path("configs/polyvore_slots.yaml"),
            Path("ml/configs/polyvore_slots.yaml"),
        ]
        for c in candidates:
            if c.exists():
                config_path = c
                break
        if config_path is None:
            raise FileNotFoundError(
                "Could not find polyvore_slots.yaml in default paths (configs/ or ml/configs/)."
            )

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Polyvore slots configuration not found at {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class PolyvoreIndex:
    """In-memory index for Polyvore Outfits dataset.

    Provides indexed access to items, outfit definitions, token resolution
    (<set_id>_<index> -> item_id), slot mappings, and benchmark evaluation loaders
    for outfit compatibility and fill-in-the-blank tasks.
    """

    def __init__(
        self,
        data_dir: str | Path | None = None,
        split_dir: str = "disjoint",
        slots_config_path: str | Path | None = None,
        map_unknown_to_accessory: bool = False,
    ) -> None:
        """Initialize the Polyvore index.

        Args:
            data_dir: Path to directory containing polyvore dataset (with images/ and split_dir/).
                Defaults to data/polyvore relative to current working directory or ml/.
            split_dir: Subdirectory name for the split (default: 'disjoint').
            slots_config_path: Path to polyvore_slots.yaml. If None, resolves automatically.
            map_unknown_to_accessory: If True, unmapped/unknown categories map to 'accessory'.
                If False (default), unknown categories are assigned None (skipped) and counted.
        """
        self.data_dir = self._resolve_data_dir(data_dir)
        self.split_dir_name = split_dir
        self.split_path = self.data_dir / split_dir
        self.images_dir = self.data_dir / "images"
        self.map_unknown_to_accessory = map_unknown_to_accessory

        self.slots_config = load_slots_config(slots_config_path)
        self.semantic_mapping: dict[str, str] = self.slots_config.get("semantic_categories", {})
        self.category_mapping: dict[str, str] = self.slots_config.get("categories", {})

        self.unknown_category_counts: Counter[str] = Counter()
        self.items: dict[str, dict[str, Any]] = {}
        self.item_to_slot: dict[str, str | None] = {}
        self.outfits: dict[str, list[dict[str, Any]]] = {}
        self.token_to_item: dict[str, str] = {}
        self.split_items: dict[str, set[str]] = {}
        self.all_split_items: set[str] = set()

        self._load_metadata()
        self._load_outfits()

    @staticmethod
    def _resolve_data_dir(data_dir: str | Path | None) -> Path:
        """Resolve the path to the Polyvore dataset directory."""
        if data_dir is not None:
            p = Path(data_dir)
            if p.exists():
                return p.resolve()
            raise FileNotFoundError(f"Provided Polyvore data directory does not exist: {p}")

        candidates = [
            Path("data/polyvore"),
            Path("ml/data/polyvore"),
            Path(__file__).resolve().parent.parent / "data" / "polyvore",
        ]
        for c in candidates:
            if c.exists() and (c / "images").exists():
                return c.resolve()

        raise FileNotFoundError(
            "Polyvore dataset directory not found. Expected ml/data/polyvore or data/polyvore "
            "with images/ directory."
        )

    def _assign_slot(self, semantic_cat: str | None, cat_name: str | None) -> str | None:
        """Resolve slot from semantic category or category name."""
        if semantic_cat and semantic_cat in self.semantic_mapping:
            return self.semantic_mapping[semantic_cat]
        if cat_name and cat_name in self.category_mapping:
            return self.category_mapping[cat_name]

        unknown_key = semantic_cat or cat_name or "unknown"
        self.unknown_category_counts[unknown_key] += 1
        if self.map_unknown_to_accessory:
            logger.info("Mapping unknown category '%s' to accessory (approved).", unknown_key)
            return "accessory"
        return None

    def _load_metadata(self) -> None:
        """Load item metadata and categories."""
        meta_path = self.data_dir / "polyvore_item_metadata.json"
        if not meta_path.exists():
            logger.warning("Item metadata file not found at %s", meta_path)
            return

        with open(meta_path, "r", encoding="utf-8") as f:
            raw_meta = json.load(f)

        # Also load categories.csv if present for fine-grained names
        cat_id_to_name: dict[str, str] = {}
        cat_csv = self.data_dir / "categories.csv"
        if cat_csv.exists():
            with open(cat_csv, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                for row in reader:
                    if len(row) >= 2:
                        cat_id_to_name[row[0].strip()] = row[1].strip()

        for item_id, info in raw_meta.items():
            iid = str(item_id)
            sem = info.get("semantic_category") or ""
            cid = str(info.get("category_id") or "")
            cname = cat_id_to_name.get(cid)

            slot = self._assign_slot(sem, cname)

            self.items[iid] = {
                "item_id": iid,
                "semantic_category": sem,
                "category_id": cid,
                "category_name": cname,
                "slot": slot,
                "url_name": info.get("url_name", ""),
                "title": info.get("title", ""),
                "description": info.get("description", ""),
            }
            self.item_to_slot[iid] = slot

    def _load_outfits(self) -> None:
        """Load split outfit JSON files and index items and tokens."""
        if not self.split_path.exists():
            logger.warning("Split directory not found at %s", self.split_path)
            return

        for split_name in ("train", "valid", "test"):
            split_file = self.split_path / f"{split_name}.json"
            if not split_file.exists():
                continue

            with open(split_file, "r", encoding="utf-8") as f:
                outfit_data = json.load(f)

            processed_outfits = []
            split_item_set: set[str] = set()

            for entry in outfit_data:
                sid = str(entry["set_id"])
                items_list = []
                for it in entry.get("items", []):
                    iid = str(it["item_id"])
                    idx = int(it["index"])
                    token = f"{sid}_{idx}"

                    self.token_to_item[token] = iid
                    split_item_set.add(iid)
                    self.all_split_items.add(iid)

                    slot = self.item_to_slot.get(iid)
                    items_list.append({
                        "item_id": iid,
                        "index": idx,
                        "token": token,
                        "slot": slot,
                    })

                processed_outfits.append({
                    "set_id": sid,
                    "items": items_list,
                })

            self.outfits[split_name] = processed_outfits
            self.split_items[split_name] = split_item_set

    def resolve_token(self, token: str) -> str:
        """Resolve a <set_id>_<index> token to an item_id.

        Args:
            token: String in the format '{set_id}_{index}'.

        Returns:
            The resolved item_id string.

        Raises:
            KeyError: If the token cannot be found in the index.
        """
        if token in self.token_to_item:
            return self.token_to_item[token]
        raise KeyError(f"Token '{token}' not recognized in Polyvore outfit index.")

    def get_item(self, item_id: str | int) -> dict[str, Any]:
        """Get metadata dict for an item by item_id."""
        iid = str(item_id)
        if iid in self.items:
            return self.items[iid]
        raise KeyError(f"Item '{iid}' not found in metadata.")

    def get_slot(self, item_id_or_category: str | int) -> str | None:
        """Get assigned slot for an item_id or category name/semantic category."""
        key = str(item_id_or_category)
        if key in self.item_to_slot:
            return self.item_to_slot[key]
        if key in self.semantic_mapping:
            return self.semantic_mapping[key]
        if key in self.category_mapping:
            return self.category_mapping[key]
        return None

    def get_image_path(self, item_id: str | int) -> Path:
        """Get absolute/resolved path to the image file for an item."""
        return self.images_dir / f"{item_id}.jpg"

    def load_train_outfits(self, split: str = "train") -> list[dict[str, Any]]:
        """Load outfits for model training/validation.

        Args:
            split: 'train', 'valid', or 'test'.

        Returns:
            List of outfit dicts with 'set_id' and 'items'.
        """
        if split not in self.outfits:
            raise ValueError(f"Split '{split}' not found. Available splits: {list(self.outfits.keys())}")
        return self.outfits[split]

    def load_compatibility_pairs(self, split: str = "test") -> list[dict[str, Any]]:
        """Load compatibility evaluation tuples from compatibility_<split>.txt.

        Args:
            split: 'train', 'valid', or 'test'.

        Returns:
            List of dicts: {'label': int, 'tokens': list[str], 'item_ids': list[str]}.
        """
        comp_file = self.split_path / f"compatibility_{split}.txt"
        if not comp_file.exists():
            raise FileNotFoundError(f"Compatibility evaluation file not found: {comp_file}")

        records = []
        with open(comp_file, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                tokens = line.strip().split()
                if not tokens:
                    continue
                label = int(tokens[0])
                item_tokens = tokens[1:]
                item_ids = [self.resolve_token(tok) for tok in item_tokens]
                records.append({
                    "label": label,
                    "tokens": item_tokens,
                    "item_ids": item_ids,
                })
        return records

    def load_fitb_questions(self, split: str = "test") -> list[dict[str, Any]]:
        """Load fill-in-the-blank evaluation questions from fill_in_blank_<split>.json.

        Args:
            split: 'train', 'valid', or 'test'.

        Returns:
            List of question dicts:
                {
                    'question_tokens': list[str],
                    'question_item_ids': list[str],
                    'blank_position': int,
                    'answer_tokens': list[str],
                    'answer_item_ids': list[str],
                    'ground_truth_index': int
                }
        """
        fib_file = self.split_path / f"fill_in_blank_{split}.json"
        if not fib_file.exists():
            raise FileNotFoundError(f"Fill-in-the-blank file not found: {fib_file}")

        with open(fib_file, "r", encoding="utf-8") as f:
            raw_questions = json.load(f)

        questions = []
        for q in raw_questions:
            q_toks = q.get("question", [])
            a_toks = q.get("answers", [])
            blank_pos = int(q.get("blank_position", 1))

            target_set_id = q_toks[0].split("_")[0] if q_toks else ""
            gt_index = -1
            for idx, ans_tok in enumerate(a_toks):
                if ans_tok.split("_")[0] == target_set_id:
                    gt_index = idx
                    break

            questions.append({
                "question_tokens": q_toks,
                "question_item_ids": [self.resolve_token(t) for t in q_toks],
                "blank_position": blank_pos,
                "answer_tokens": a_toks,
                "answer_item_ids": [self.resolve_token(t) for t in a_toks],
                "ground_truth_index": gt_index,
            })

        return questions

    def get_statistics(self) -> dict[str, Any]:
        """Compute empirical dataset statistics across splits."""
        stats: dict[str, Any] = {
            "splits": {},
            "item_overlaps": {},
            "length_distribution": Counter(),
        }

        for sp, outfit_list in self.outfits.items():
            lengths = [len(o["items"]) for o in outfit_list]
            stats["splits"][sp] = {
                "outfits_count": len(outfit_list),
                "unique_items_count": len(self.split_items.get(sp, set())),
                "min_length": min(lengths) if lengths else 0,
                "max_length": max(lengths) if lengths else 0,
            }
            for length in lengths:
                stats["length_distribution"][length] += 1

        train_items = self.split_items.get("train", set())
        valid_items = self.split_items.get("valid", set())
        test_items = self.split_items.get("test", set())

        stats["item_overlaps"]["train_test"] = len(train_items.intersection(test_items))
        stats["item_overlaps"]["train_valid"] = len(train_items.intersection(valid_items))
        stats["item_overlaps"]["valid_test"] = len(valid_items.intersection(test_items))
        stats["total_unique_items_across_splits"] = len(self.all_split_items)

        return stats


class PolyvoreCompatibilityDataset(Dataset):
    """PyTorch Dataset for outfit compatibility evaluation."""

    def __init__(self, records: Sequence[dict[str, Any]]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[list[str], int]:
        rec = self.records[idx]
        return rec["item_ids"], rec["label"]


class PolyvoreFITBDataset(Dataset):
    """PyTorch Dataset for fill-in-the-blank evaluation."""

    def __init__(self, questions: Sequence[dict[str, Any]]) -> None:
        self.questions = questions

    def __len__(self) -> int:
        return len(self.questions)

    def __getitem__(self, idx: int) -> tuple[list[str], list[str], int]:
        q = self.questions[idx]
        return q["question_item_ids"], q["answer_item_ids"], q["ground_truth_index"]
