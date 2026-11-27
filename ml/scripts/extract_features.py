"""Extract and cache DINOv2 backbone features for image dataset splits."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.data import resolve_data_dir
from src.features import extract, load_backbone, pad_to_square


class FashionImageDataset(Dataset):
    """Dataset for loading and padding images to square."""

    def __init__(self, paths: list[Path], ids: list[int | str]) -> None:
        self.paths = paths
        self.ids = ids

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[Image.Image, int | str, int]:
        path = self.paths[idx]
        with Image.open(path) as img:
            padded_img = pad_to_square(img)
            padded_img.load()
        return padded_img, self.ids[idx], idx


def collate_images(
    batch: list[tuple[Image.Image, int | str, int]],
) -> tuple[list[Image.Image], list[int | str], list[int]]:
    """Top-level picklable collate function for DataLoader."""
    images, ids, indices = zip(*batch)
    return list(images), list(ids), list(indices)


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Extract and cache DINOv2 features for dataset splits."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to Fashion Product Images dataset directory containing images/",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default="data/splits.csv",
        help="Path to splits.csv file (default: data/splits.csv)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="features",
        help="Output directory for cached features (default: features)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("FITFOLIO_BACKBONE", "facebook/dinov2-base"),
        help="Backbone model identifier (default: facebook/dinov2-base)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size for feature extraction (default: 128)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of DataLoader worker processes (default: 4)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit extraction to first N rows for testing / smoke run",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output files if present",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use ('cuda' or 'cpu'). Defaults to cuda if available.",
    )
    return parser.parse_args(args)


def main(args: argparse.Namespace) -> None:
    """Run feature extraction pipeline."""
    # Resolve splits path
    splits_path = Path(args.splits)
    if not splits_path.exists():
        alt_splits = Path("ml") / args.splits
        if alt_splits.exists():
            splits_path = alt_splits
        else:
            raise FileNotFoundError(f"Splits file not found at {splits_path}")

    # Resolve output directory
    out_dir = Path(args.out)
    if not out_dir.is_absolute() and not out_dir.exists():
        # Check if running from repo root
        if Path("ml").exists() and not Path("features.py").exists() and not Path("src").exists():
            out_dir = Path("ml") / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    tag = args.model.rstrip("/").split("/")[-1]
    cls_file = out_dir / f"{tag}_cls.npy"
    mean_file = out_dir / f"{tag}_mean.npy"
    ids_file = out_dir / "ids.npy"
    meta_file = out_dir / f"{tag}_meta.json"

    # Check for existing files unless --force
    if not args.force:
        existing = [f for f in (cls_file, mean_file, ids_file, meta_file) if f.exists()]
        if existing:
            raise FileExistsError(
                f"Output file(s) already exist in {out_dir}: "
                f"{[f.name for f in existing]}. Pass --force to overwrite."
            )

    # Resolve data directory
    data_dir = resolve_data_dir(args.data_dir)
    images_dir = data_dir / "images"
    if not images_dir.exists() and (data_dir / "myntradataset" / "images").exists():
        images_dir = data_dir / "myntradataset" / "images"
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found in {data_dir}")

    # Load splits CSV
    print(f"Reading splits from {splits_path}...")
    df = pd.read_csv(splits_path)
    if args.limit is not None and args.limit > 0:
        df = df.iloc[: args.limit].copy()
        print(f"Limiting extraction to first {len(df)} rows.")
    else:
        print(f"Extracting features for all {len(df)} rows.")

    image_paths: list[Path] = []
    ids: list[int | str] = []
    for item_id in df["id"]:
        img_path = images_dir / f"{item_id}.jpg"
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")
        image_paths.append(img_path)
        ids.append(item_id)

    # Resolve device
    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading backbone model '{args.model}' on {device}...")
    model, processor = load_backbone(args.model, device=device, half=True)

    # Verify token count and dimensions
    hidden_dim = getattr(model.config, "hidden_size", 768)
    patch_size = getattr(model.config, "patch_size", 14)
    image_size = 224
    num_reg = getattr(model.config, "num_register_tokens", 0) or 0
    expected_tokens = 1 + num_reg + (image_size // patch_size) ** 2

    print(
        f"Backbone config: hidden_size={hidden_dim}, patch_size={patch_size}, "
        f"num_register_tokens={num_reg}, expected_tokens={expected_tokens}"
    )

    # Create dataset and dataloader
    dataset = FashionImageDataset(image_paths, ids)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate_images,
        pin_memory=(device.type == "cuda"),
    )

    n_samples = len(dataset)
    all_cls = np.empty((n_samples, hidden_dim), dtype=np.float16)
    all_mean = np.empty((n_samples, hidden_dim), dtype=np.float16)
    collected_ids: list[int | str] = [None] * n_samples

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.perf_counter()
    first_batch_verified = False

    print(f"Starting extraction on {len(dataloader)} batches (batch size {args.batch_size})...")
    with tqdm(total=n_samples, unit="imgs", desc="Extracting features") as pbar:
        for batch_images, batch_ids, batch_indices in dataloader:
            # First batch verification of token count and processor dimensions
            if not first_batch_verified:
                inputs_check = processor(images=batch_images[:1], return_tensors="pt")
                pv_shape = tuple(inputs_check["pixel_values"].shape)
                with torch.no_grad():
                    inputs_cuda = {k: v.to(device) for k, v in inputs_check.items()}
                    if next(model.parameters()).dtype == torch.float16:
                        inputs_cuda["pixel_values"] = inputs_cuda["pixel_values"].half()
                    out_check = model(**inputs_cuda)
                    actual_tokens = out_check.last_hidden_state.shape[1]

                print(f"Processor output shape for batch: {pv_shape}")
                print(
                    f"Token count of last_hidden_state: {actual_tokens} "
                    f"(expected: {expected_tokens})"
                )
                assert pv_shape == (1, 3, 224, 224), (
                    f"Expected processor output (1, 3, 224, 224), got {pv_shape}"
                )
                assert actual_tokens == expected_tokens, (
                    f"Expected token count {expected_tokens}, got {actual_tokens}"
                )
                first_batch_verified = True

            cls_feats, mean_feats = extract(batch_images, model, processor, device)

            for local_idx, global_idx in enumerate(batch_indices):
                all_cls[global_idx] = cls_feats[local_idx].astype(np.float16)
                all_mean[global_idx] = mean_feats[local_idx].astype(np.float16)
                collected_ids[global_idx] = batch_ids[local_idx]

            pbar.update(len(batch_images))

    elapsed_time = time.perf_counter() - start_time
    throughput = n_samples / elapsed_time if elapsed_time > 0 else 0.0

    print(f"Extraction completed in {elapsed_time:.2f} seconds ({throughput:.1f} images/sec).")

    if device.type == "cuda":
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        print(f"Peak GPU memory allocated: {peak_vram_mb:.2f} MB")
    else:
        print("Executed on CPU.")

    # Validation checks
    assert not np.isnan(all_cls).any(), "NaN detected in CLS features!"
    assert not np.isinf(all_cls).any(), "Inf detected in CLS features!"
    assert not np.isnan(all_mean).any(), "NaN detected in patch mean features!"
    assert not np.isinf(all_mean).any(), "Inf detected in patch mean features!"
    print("Validation passed: No NaN or Inf found in extracted features.")

    # Check order preservation
    saved_ids = np.array(collected_ids)
    expected_ids = np.array(ids)
    assert np.array_equal(saved_ids, expected_ids), "Sample IDs order mismatch!"
    print("Validation passed: Exact row order preserved.")

    # Save arrays and metadata
    print(f"Saving features to {out_dir}...")
    np.save(cls_file, all_cls)
    np.save(mean_file, all_mean)
    np.save(ids_file, saved_ids)

    split_counts = (
        df["split"].value_counts().to_dict() if "split" in df.columns else {}
    )

    meta = {
        "model": args.model,
        "dim": int(hidden_dim),
        "rows": int(n_samples),
        "num_register_tokens": int(num_reg),
        "date": datetime.now(timezone.utc).isoformat(),
        "split_counts": split_counts,
    }
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved {cls_file} (shape: {all_cls.shape}, size: {cls_file.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"Saved {mean_file} (shape: {all_mean.shape}, size: {mean_file.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"Saved {ids_file} (shape: {saved_ids.shape}, size: {ids_file.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"Saved {meta_file}")


if __name__ == "__main__":
    main(parse_args())
