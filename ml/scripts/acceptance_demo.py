"""Acceptance verification script: build synthetic wardrobe of 30 dataset items,
embed with real DINOv2 backbone, score and generate outfits with real compatibility checkpoint,
and time the endpoint calls.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from PIL import Image
import torch

from service.config import Settings
from service.main import create_app
from service.registry import registry
from src.features import embed_items, load_backbone


def build_synthetic_wardrobe(
    splits_csv: str = "data/splits.csv",
    styles_csv: str = "data/FashionProductImagesSmall/styles.csv",
    images_dir: str = "data/FashionProductImagesSmall/images",
    total_target: int = 30,
) -> list[dict[str, Any]]:
    """Select 30 distinct items across all slots with existing images."""
    splits_df = pd.read_csv(splits_csv)
    styles_df = pd.read_csv(styles_csv, on_bad_lines="skip")
    merged = pd.merge(splits_df, styles_df, on="id", how="inner", suffixes=("", "_style"))

    # Slot quotas for a realistic wardrobe
    slot_quotas = {
        "top": 8,
        "bottom": 6,
        "shoes": 5,
        "full_body": 3,
        "outerwear": 4,
        "accessory": 4,
    }

    selected_rows = []
    images_path = Path(images_dir)

    for slot, quota in slot_quotas.items():
        slot_candidates = merged[merged["slot"] == slot]
        count = 0
        for _, row in slot_candidates.iterrows():
            img_file = images_path / f"{row['id']}.jpg"
            if img_file.is_file():
                selected_rows.append(row)
                count += 1
                if count >= quota:
                    break

    selected_df = pd.DataFrame(selected_rows)
    print(f"Selected {len(selected_df)} items across slots: {selected_df['slot'].value_counts().to_dict()}")
    return selected_df.to_dict(orient="records")


def main() -> None:
    print("=" * 70)
    print("FITFOLIO ACCEPTANCE DEMO: REAL BACKBONE & REAL COMPATIBILITY MODEL")
    print("=" * 70)

    # 1. Verify compatibility checkpoint
    ckpt_path = Path("checkpoints/compatibility.pt")
    if not ckpt_path.is_file():
        ckpt_path = Path("ml/checkpoints/compatibility.pt")
    assert ckpt_path.is_file(), f"Checkpoint not found at {ckpt_path}"
    print(f"[1/4] Found compatibility checkpoint: {ckpt_path} ({ckpt_path.stat().st_size / 1024 / 1024:.2f} MB)")

    # 2. Build 30 items synthetic wardrobe from dataset
    print("[2/4] Selecting 30 distinct items from dataset images...")
    raw_items = build_synthetic_wardrobe()
    assert len(raw_items) == 30, f"Expected 30 items, got {len(raw_items)}"

    # 3. Load backbone and embed items
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[3/4] Loading real backbone (facebook/dinov2-base) on {device}...")
    t0_bb = time.perf_counter()
    backbone_model, processor = load_backbone(name="facebook/dinov2-base", device=device, half=(device == "cuda"))
    print(f"      Backbone loaded in {time.perf_counter() - t0_bb:.2f}s")

    print("      Embedding 30 wardrobe items with real DINOv2 CLS token (L2-normalised)...")
    images_path = Path("data/FashionProductImagesSmall/images")
    wardrobe_items: list[dict[str, Any]] = []

    t0_emb = time.perf_counter()
    for row in raw_items:
        img_file = images_path / f"{row['id']}.jpg"
        img = Image.open(img_file).convert("RGB")
        emb = embed_items(img, backbone_model, processor, device=device)[0]  # 768-dim float32

        color_str = str(row.get("baseColour", "black")).lower()
        if color_str in ("nan", "none", ""):
            color_str = "black"

        usage = str(row.get("usage", "Casual")).lower()
        season = str(row.get("season", "Summer")).lower()

        wardrobe_items.append({
            "id": int(row["id"]),
            "category": str(row["category"]),
            "slot": str(row["slot"]),
            "embedding": emb.tolist(),
            "colors": [color_str],
            "occasions": [usage] if usage not in ("nan", "") else [],
            "seasons": [season] if season not in ("nan", "") else [],
            "styles": [usage] if usage not in ("nan", "") else [],
        })
    print(f"      Embedded 30 items in {time.perf_counter() - t0_emb:.2f}s")

    # Clean GPU memory from backbone before service calls
    del backbone_model, processor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Initialize service in REAL mode
    print("[4/4] Initializing Fitfolio ML Service in REAL mode (FITFOLIO_MOCK=false)...")
    settings = Settings()
    settings.MOCK = False
    registry.clear()

    app = create_app(settings)
    client = TestClient(app)

    # Verify health endpoint reports real mode
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    print(f"      GET /health response: {health_resp.json()}")

    # -------------------------------------------------------------
    # Test A: POST /score_outfits
    # -------------------------------------------------------------
    print("\n" + "-" * 70)
    print("CALLING ENDPOINT 1: POST /score_outfits")
    print("-" * 70)

    # Form 3 distinct candidate combinations
    # Find items by slot
    tops = [it["id"] for it in wardrobe_items if it["slot"] == "top"]
    bottoms = [it["id"] for it in wardrobe_items if it["slot"] == "bottom"]
    shoes = [it["id"] for it in wardrobe_items if it["slot"] == "shoes"]
    full_bodies = [it["id"] for it in wardrobe_items if it["slot"] == "full_body"]
    outerwears = [it["id"] for it in wardrobe_items if it["slot"] == "outerwear"]
    accessories = [it["id"] for it in wardrobe_items if it["slot"] == "accessory"]

    candidates = [
        [tops[0], bottoms[0], shoes[0]],
        [full_bodies[0], shoes[1], outerwears[0]],
        [tops[1], bottoms[1], shoes[2], outerwears[1], accessories[0]],
    ]

    score_payload = {
        "items": [
            {
                "id": it["id"],
                "slot": it["slot"],
                "embedding": it["embedding"],
                "colors": it["colors"],
            }
            for it in wardrobe_items
        ],
        "candidates": candidates,
    }

    t0_call1 = time.perf_counter()
    score_resp = client.post("/score_outfits", json=score_payload)
    elapsed_score = time.perf_counter() - t0_call1

    assert score_resp.status_code == 200, f"Error {score_resp.status_code}: {score_resp.text}"
    score_data = score_resp.json()

    print(f"POST /score_outfits completed in {elapsed_score * 1000:.2f} ms")
    print(f"Scored {len(candidates)} candidate outfits:")
    item_map = {it["id"]: it for it in wardrobe_items}

    for idx, (cand_ids, score, reasons) in enumerate(
        zip(candidates, score_data["scores"], score_data["reasons"]), 1
    ):
        cats = [f"{iid} ({item_map[iid]['category']}/{item_map[iid]['slot']})" for iid in cand_ids]
        colors = [item_map[iid]["colors"][0] for iid in cand_ids]
        print(f"\n  Candidate #{idx}:")
        print(f"    Item IDs & Categories: {', '.join(cats)}")
        print(f"    Colors:                {', '.join(colors)}")
        print(f"    Compatibility Score:   {score:.4f}")
        print(f"    Generated Reasons:     {reasons}")

    # -------------------------------------------------------------
    # Test B: POST /random_outfit (mode="random")
    # -------------------------------------------------------------
    print("\n" + "-" * 70)
    print("CALLING ENDPOINT 2A: POST /random_outfit (mode='random', seed=42)")
    print("-" * 70)

    rand_payload = {
        "items": wardrobe_items,
        "locked_ids": [tops[0]],  # Lock top[0]
        "mode": "random",
        "n": 3,
        "seed": 42,
    }

    t0_call2a = time.perf_counter()
    rand_resp = client.post("/random_outfit", json=rand_payload)
    elapsed_rand = time.perf_counter() - t0_call2a

    assert rand_resp.status_code == 200, f"Error {rand_resp.status_code}: {rand_resp.text}"
    rand_data = rand_resp.json()

    print(f"POST /random_outfit (mode='random') completed in {elapsed_rand * 1000:.2f} ms")
    print(f"Returned {len(rand_data['outfits'])} outfits (locked ID: {tops[0]}):")

    for idx, outfit in enumerate(rand_data["outfits"], 1):
        cand_ids = outfit["item_ids"]
        cats = [f"{iid} ({item_map[iid]['category']}/{item_map[iid]['slot']})" for iid in cand_ids]
        colors = [item_map[iid]["colors"][0] for iid in cand_ids]
        print(f"\n  Outfit #{idx}:")
        print(f"    Item IDs & Categories: {', '.join(cats)}")
        print(f"    Colors:                {', '.join(colors)}")
        print(f"    Compatibility Score:   {outfit['score']:.4f}")
        print(f"    Generated Reasons:     {outfit['reasons']}")

    # -------------------------------------------------------------
    # Test C: POST /random_outfit (mode="top")
    # -------------------------------------------------------------
    print("\n" + "-" * 70)
    print("CALLING ENDPOINT 2B: POST /random_outfit (mode='top', deterministic)")
    print("-" * 70)

    top_payload = {
        "items": wardrobe_items,
        "locked_ids": [],
        "mode": "top",
        "n": 3,
    }

    t0_call2b = time.perf_counter()
    top_resp = client.post("/random_outfit", json=top_payload)
    elapsed_top = time.perf_counter() - t0_call2b

    assert top_resp.status_code == 200, f"Error {top_resp.status_code}: {top_resp.text}"
    top_data = top_resp.json()

    print(f"POST /random_outfit (mode='top') completed in {elapsed_top * 1000:.2f} ms")
    print(f"Returned top {len(top_data['outfits'])} highest scoring outfits:")

    for idx, outfit in enumerate(top_data["outfits"], 1):
        cand_ids = outfit["item_ids"]
        cats = [f"{iid} ({item_map[iid]['category']}/{item_map[iid]['slot']})" for iid in cand_ids]
        colors = [item_map[iid]["colors"][0] for iid in cand_ids]
        print(f"\n  Top Outfit #{idx}:")
        print(f"    Item IDs & Categories: {', '.join(cats)}")
        print(f"    Colors:                {', '.join(colors)}")
        print(f"    Compatibility Score:   {outfit['score']:.4f}")
        print(f"    Generated Reasons:     {outfit['reasons']}")

    print("\n" + "=" * 70)
    print("ACCEPTANCE VERIFICATION COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
