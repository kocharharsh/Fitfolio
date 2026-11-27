"""Extract and cache canonical DINOv2 embeddings for Polyvore items."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.features import embed_items, load_backbone, pad_to_square
from src.polyvore import PolyvoreIndex

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("extract_polyvore_embeddings")


class PolyvoreImageDataset(Dataset):
    """Dataset for loading Polyvore item images with error handling for corrupted files."""

    def __init__(self, image_paths: list[Path], item_ids: list[str]) -> None:
        self.image_paths = image_paths
        self.item_ids = item_ids

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[Image.Image | None, str, int, str | None]:
        path = self.image_paths[idx]
        item_id = self.item_ids[idx]

        if not path.exists():
            return None, item_id, idx, f"File does not exist: {path}"

        try:
            with Image.open(path) as img:
                padded = pad_to_square(img)
                padded.load()
            return padded, item_id, idx, None
        except Exception as e:
            return None, item_id, idx, f"Unreadable image ({type(e).__name__}): {e}"


def collate_polyvore_images(
    batch: list[tuple[Image.Image | None, str, int, str | None]],
) -> tuple[list[Image.Image], list[str], list[int], list[tuple[str, str]]]:
    """Top-level picklable collate function.

    Filters out failed/corrupted images and separates them into an errors list.
    """
    valid_images: list[Image.Image] = []
    valid_ids: list[str] = []
    valid_indices: list[int] = []
    failed_items: list[tuple[str, str]] = []

    for img, item_id, idx, err in batch:
        if img is None:
            failed_items.append((item_id, err or "Unknown error"))
        else:
            valid_images.append(img)
            valid_ids.append(item_id)
            valid_indices.append(idx)

    return valid_images, valid_ids, valid_indices, failed_items


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Extract and cache canonical DINOv2 embeddings for Polyvore items."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to Polyvore dataset directory containing images/ and split directories.",
    )
    parser.add_argument(
        "--split-dir",
        type=str,
        default="disjoint",
        help="Subdirectory name for split files (default: disjoint).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="features",
        help="Output directory for cached embeddings (default: features).",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="dinov2_base",
        help="Tag suffix for output filenames (default: dinov2_base).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("FITFOLIO_BACKBONE", "facebook/dinov2-base"),
        help="HuggingFace backbone model name (default: facebook/dinov2-base).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Inference batch size (default: 128).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of DataLoader workers (default: 4).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=5000,
        help="Number of items per checkpoint chunk for resumable extraction (default: 5000).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit extraction to first N items (useful for smoke runs).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume extraction from existing chunk checkpoints.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output files and discard prior chunks.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Execution device ('cuda' or 'cpu'). Defaults to CUDA if available.",
    )
    return parser.parse_args(args)


def main(args: list[str] | None = None) -> int:
    """Main extraction routine."""
    cli_args = parse_args(args)

    out_dir = Path(cli_args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    final_npy = out_dir / f"polyvore_{cli_args.tag}.npy"
    final_json = out_dir / f"polyvore_{cli_args.tag}_index.json"
    chunks_dir = out_dir / f".chunks_{cli_args.tag}"

    if final_npy.exists() and final_json.exists() and not cli_args.force and not cli_args.resume:
        logger.info(
            "Final embedding files %s and %s already exist. Use --force to overwrite.",
            final_npy,
            final_json,
        )
        return 0

    # Initialize index to get all items used by splits
    logger.info("Initializing PolyvoreIndex from %s (%s)...", cli_args.data_dir, cli_args.split_dir)
    poly_idx = PolyvoreIndex(data_dir=cli_args.data_dir, split_dir=cli_args.split_dir)
    target_item_ids = sorted(list(poly_idx.all_split_items))
    logger.info("Total unique items across splits: %d", len(target_item_ids))

    if cli_args.limit is not None and cli_args.limit > 0:
        target_item_ids = target_item_ids[: cli_args.limit]
        logger.info("Limiting extraction to first %d items.", len(target_item_ids))

    # Handle chunk resume state
    if cli_args.force and chunks_dir.exists():
        import shutil
        shutil.rmtree(chunks_dir)

    chunks_dir.mkdir(parents=True, exist_ok=True)

    # Check already processed chunks
    processed_ids: set[str] = set()
    existing_chunk_files = sorted(chunks_dir.glob("chunk_*.npy"))
    if cli_args.resume and existing_chunk_files:
        logger.info("Scanning existing chunks in %s for resume...", chunks_dir)
        for chunk_npy in existing_chunk_files:
            idx_file = chunk_npy.with_suffix(".json")
            if idx_file.exists():
                with open(idx_file, "r", encoding="utf-8") as f:
                    chunk_id_list = json.load(f)
                    processed_ids.update(chunk_id_list)
        logger.info("Resuming: Found %d items already extracted.", len(processed_ids))

    remaining_ids = [iid for iid in target_item_ids if iid not in processed_ids]
    logger.info("Items remaining to process: %d", len(remaining_ids))

    # Resolve device
    if cli_args.device:
        device = torch.device(cli_args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if remaining_ids:
        logger.info("Loading backbone model '%s' on %s...", cli_args.model, device)
        model, processor = load_backbone(cli_args.model, device=device, half=True)
        hidden_dim = getattr(model.config, "hidden_size", 768)

        # Process in chunks of chunk_size
        chunk_size = cli_args.chunk_size
        num_chunks = (len(remaining_ids) + chunk_size - 1) // chunk_size

        total_processed = 0
        total_skipped = 0
        start_time = time.perf_counter()

        # Find starting chunk index
        existing_indices = [
            int(p.stem.split("_")[1])
            for p in existing_chunk_files
            if p.stem.split("_")[1].isdigit()
        ]
        next_chunk_idx = max(existing_indices, default=-1) + 1

        for c_idx in range(num_chunks):
            chunk_slice = remaining_ids[c_idx * chunk_size : (c_idx + 1) * chunk_size]
            chunk_image_paths = [poly_idx.get_image_path(iid) for iid in chunk_slice]

            dataset = PolyvoreImageDataset(chunk_image_paths, chunk_slice)
            dataloader = DataLoader(
                dataset,
                batch_size=cli_args.batch_size,
                shuffle=False,
                num_workers=cli_args.workers,
                collate_fn=collate_polyvore_images,
                pin_memory=(device.type == "cuda"),
            )

            chunk_embs_list: list[np.ndarray] = []
            chunk_ids_list: list[str] = []

            desc = f"Chunk {next_chunk_idx:04d} ({len(chunk_slice)} items)"
            with tqdm(total=len(chunk_slice), unit="imgs", desc=desc) as pbar:
                for batch_imgs, batch_ids, batch_idxs, failed in dataloader:
                    if failed:
                        for bad_id, bad_err in failed:
                            logger.warning("Unreadable image for item %s: %s. Skipping.", bad_id, bad_err)
                            total_skipped += 1

                    if batch_imgs:
                        embs = embed_items(batch_imgs, model, processor, device)
                        chunk_embs_list.append(embs.astype(np.float16))
                        chunk_ids_list.extend(batch_ids)
                        total_processed += len(batch_imgs)

                    pbar.update(len(batch_ids) + len(failed))

            if chunk_embs_list:
                chunk_embs = np.concatenate(chunk_embs_list, axis=0)
                chunk_file = chunks_dir / f"chunk_{next_chunk_idx:04d}.npy"
                chunk_id_file = chunks_dir / f"chunk_{next_chunk_idx:04d}.json"

                np.save(chunk_file, chunk_embs)
                with open(chunk_id_file, "w", encoding="utf-8") as f:
                    json.dump(chunk_ids_list, f)

                logger.info(
                    "Saved chunk %04d (%d items) to %s",
                    next_chunk_idx,
                    len(chunk_ids_list),
                    chunk_file,
                )

            next_chunk_idx += 1

        elapsed = time.perf_counter() - start_time
        rate = total_processed / elapsed if elapsed > 0 else 0.0
        logger.info(
            "Batch extraction completed in %.2f s (%.1f items/s). Skipped %d unreadable.",
            elapsed,
            rate,
            total_skipped,
        )

    # Merge all chunks into final .npy and index .json
    logger.info("Consolidating all chunks into final files...")
    all_chunk_npys = sorted(chunks_dir.glob("chunk_*.npy"))
    if not all_chunk_npys:
        logger.warning("No feature chunks found in %s.", chunks_dir)
        return 0

    merged_embs = []
    merged_ids = []
    for c_npy in all_chunk_npys:
        c_json = c_npy.with_suffix(".json")
        if c_json.exists():
            with open(c_json, "r", encoding="utf-8") as f:
                c_ids = json.load(f)
            c_data = np.load(c_npy)
            merged_embs.append(c_data)
            merged_ids.extend(c_ids)

    final_matrix = np.concatenate(merged_embs, axis=0)
    logger.info("Final embedding matrix shape: %s, dtype: %s", final_matrix.shape, final_matrix.dtype)

    # Check for NaNs/Infs
    if np.isnan(final_matrix).any():
        raise RuntimeError("NaN values detected in final embeddings!")
    if np.isinf(final_matrix).any():
        raise RuntimeError("Inf values detected in final embeddings!")

    # Build index dictionary
    index_dict = {iid: idx for idx, iid in enumerate(merged_ids)}

    np.save(final_npy, final_matrix)
    with open(final_json, "w", encoding="utf-8") as f:
        json.dump(index_dict, f, indent=2)

    logger.info("Saved canonical embeddings to %s and index to %s", final_npy, final_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
