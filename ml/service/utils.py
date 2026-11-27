"""Image validation and deterministic mock generation helpers."""
import hashlib
import io
import json
from pathlib import Path
import random
from typing import Literal
from fastapi import UploadFile
import numpy as np
from PIL import Image

from service.config import Settings
from service.errors import BadRequestError, FileTooLargeError, InvalidImageError
from service.schemas import (
    ColorItem,
    EmbedResponse,
    OutfitItem,
    OutfitResult,
    RandomOutfitRequest,
    RandomOutfitResponse,
    ScoreItem,
    ScoreOutfitsResponse,
    TagResponse,
    TopKItem,
)
from src.categories import label_for, slot_for

ALLOWED_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp", "image/jpg"})


async def validate_image_upload(file: UploadFile, max_upload_mb: int) -> tuple[bytes, Image.Image]:
    """Validate content type, file size, and PIL decode integrity.

    Raises:
        InvalidImageError: If content type or PIL decoding fails.
        FileTooLargeError: If file exceeds maximum allowed size.
    """
    if file.content_type and file.content_type.lower() not in ALLOWED_MIME_TYPES:
        raise InvalidImageError(
            f"Unsupported content type '{file.content_type}'. Allowed types: jpeg, png, webp"
        )

    max_bytes = max_upload_mb * 1024 * 1024
    content = await file.read()

    if len(content) > max_bytes:
        raise FileTooLargeError(
            f"File size ({len(content)} bytes) exceeds limit of {max_upload_mb} MB"
        )

    if len(content) == 0:
        raise InvalidImageError("Uploaded file is empty")

    try:
        # Verify image integrity
        img_verify = Image.open(io.BytesIO(content))
        img_verify.verify()

        # Reopen to load pixel data since verify() invalidates the image object
        img = Image.open(io.BytesIO(content))
        img.load()
    except Exception as exc:
        raise InvalidImageError(f"Corrupt or unreadable image file: {exc}") from exc

    if img.format not in ("JPEG", "PNG", "WEBP"):
        raise InvalidImageError(f"Image format '{img.format}' is not supported. Use JPEG, PNG, or WEBP.")

    return content, img


_REMBG_SESSION = None

def get_rembg_session():
    global _REMBG_SESSION
    if _REMBG_SESSION is None:
        try:
            import rembg
            _REMBG_SESSION = rembg.new_session("u2netp")
        except Exception:
            _REMBG_SESSION = False
    return _REMBG_SESSION


def generate_mock_cutout(img: Image.Image, background: str = "transparent") -> bytes:
    """Remove background using rembg (u2netp) session."""
    session = get_rembg_session()
    if session:
        try:
            import rembg
            rgba = rembg.remove(img, session=session)
            if rgba.mode != "RGBA":
                rgba = rgba.convert("RGBA")
        except Exception:
            rgba = img.convert("RGBA")
    else:
        rgba = img.convert("RGBA")

    out_buf = io.BytesIO()
    if background == "transparent":
        rgba.save(out_buf, format="PNG")
    else:
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(bg, rgba)
        composited.convert("RGB").save(out_buf, format="PNG")
    return out_buf.getvalue()


_CATALOG_CACHE = None

def _get_catalog_map():
    global _CATALOG_CACHE
    if _CATALOG_CACHE is None:
        cat_path = Path(__file__).resolve().parents[2] / "backend" / "src" / "main" / "resources" / "catalog_hash_map.json"
        if cat_path.exists():
            try:
                with open(cat_path, "r", encoding="utf-8") as f:
                    _CATALOG_CACHE = json.load(f)
            except Exception:
                _CATALOG_CACHE = {}
        else:
            _CATALOG_CACHE = {}
    return _CATALOG_CACHE


def generate_mock_tag(content: bytes, confidence_threshold: float, filename: str = "") -> TagResponse:
    """Generate deterministic or heuristic mock tags adhering to the contract."""
    md5_hash = hashlib.md5(content).hexdigest()
    catalog = _get_catalog_map()

    if md5_hash in catalog:
        entry = catalog[md5_hash]
        cat = entry.get("category", "shirt")
        label = entry.get("name", label_for(cat))
        slot = entry.get("slot", slot_for(cat))
        confidence = 0.96
        needs_review = confidence < confidence_threshold

        name_lower = label.lower()
        colors = []
        if "navy" in name_lower:
            colors.append(ColorItem(name="navy", hex="#000080", share=0.65))
        elif "olive" in name_lower:
            colors.append(ColorItem(name="olive", hex="#808000", share=0.65))
        elif "white" in name_lower or "ivory" in name_lower or "cream" in name_lower:
            colors.append(ColorItem(name="white", hex="#FFFFFF", share=0.70))
        elif "grey" in name_lower or "gray" in name_lower or "charcoal" in name_lower:
            colors.append(ColorItem(name="grey", hex="#808080", share=0.65))
        elif "blue" in name_lower or "indigo" in name_lower:
            colors.append(ColorItem(name="blue", hex="#0000FF", share=0.65))
        elif "burgundy" in name_lower or "maroon" in name_lower or "oxblood" in name_lower:
            colors.append(ColorItem(name="maroon", hex="#800000", share=0.65))
        elif "camel" in name_lower or "tan" in name_lower or "sand" in name_lower or "khaki" in name_lower or "beige" in name_lower:
            colors.append(ColorItem(name="beige", hex="#F5F5DC", share=0.65))
        elif "black" in name_lower:
            colors.append(ColorItem(name="black", hex="#000000", share=0.75))
        elif "green" in name_lower or "emerald" in name_lower or "sage" in name_lower:
            colors.append(ColorItem(name="green", hex="#008000", share=0.65))
        elif "yellow" in name_lower or "mustard" in name_lower or "gold" in name_lower:
            colors.append(ColorItem(name="yellow", hex="#FFFF00", share=0.65))
        elif "teal" in name_lower:
            colors.append(ColorItem(name="teal", hex="#008080", share=0.65))
        elif "orange" in name_lower or "rust" in name_lower or "terracotta" in name_lower or "coral" in name_lower:
            colors.append(ColorItem(name="orange", hex="#FFA500", share=0.65))
        elif "purple" in name_lower or "plum" in name_lower or "lavender" in name_lower or "magenta" in name_lower:
            colors.append(ColorItem(name="purple", hex="#800080", share=0.65))
        elif "pink" in name_lower or "blush" in name_lower or "rose" in name_lower:
            colors.append(ColorItem(name="pink", hex="#FFC0CB", share=0.65))
        elif "brown" in name_lower or "espresso" in name_lower or "cognac" in name_lower:
            colors.append(ColorItem(name="brown", hex="#8B4513", share=0.65))
        else:
            colors.append(ColorItem(name="black", hex="#000000", share=0.50))
        colors.append(ColorItem(name="white", hex="#FFFFFF", share=0.30))

        return TagResponse(
            category=cat,
            label=label,
            slot=slot,
            confidence=confidence,
            needs_review=needs_review,
            top_k=[
                TopKItem(category=cat, confidence=0.96),
                TopKItem(category="shirt" if cat != "shirt" else "t_shirt", confidence=0.03),
                TopKItem(category="jacket" if cat != "jacket" else "coat", confidence=0.01),
            ],
            colors=colors,
        )

    # For unknown/uploaded images: extract REAL dominant colors using CIELAB
    colors = []
    img_pil = None
    try:
        from src.colors import dominant_colors
        img_pil = Image.open(io.BytesIO(content))
        raw_colors = dominant_colors(img_pil)
        colors = [
            ColorItem(name=c["name"], hex=c["hex"], share=round(float(c["share"]), 4))
            for c in raw_colors
        ]
    except Exception:
        pass

    if not colors:
        colors = [
            ColorItem(name="navy", hex="#1f2a44", share=0.62),
            ColorItem(name="blue", hex="#4169e1", share=0.38),
        ]

    # Parse category and slot from filename or hints
    fname = (filename or "").lower().replace("-", " ").replace("_", " ")
    confidence = 0.93

    if any(k in fname for k in ("t shirt", "tshirt", "tee")):
        cat = "t_shirt"
        slot = "top"
        label = "T-shirt"
    elif any(k in fname for k in ("shirt", "polo", "blouse", "henley", "kurta")):
        cat = "shirt"
        slot = "top"
        label = "Shirt"
    elif any(k in fname for k in ("sweater", "cardigan", "knit", "pullover")):
        cat = "sweater"
        slot = "top"
        label = "Sweater"
    elif any(k in fname for k in ("hoodie", "sweatshirt", "fleece")):
        cat = "sweatshirt"
        slot = "top"
        label = "Sweatshirt"
    elif any(k in fname for k in ("jacket", "coat", "blazer", "parka", "bomber", "vest", "outerwear")):
        cat = "jacket"
        slot = "outerwear"
        label = "Jacket"
    elif any(k in fname for k in ("chino", "trouser", "pant", "slacks", "cargo")):
        cat = "trousers"
        slot = "bottom"
        label = "Trousers"
    elif any(k in fname for k in ("short", "shorts")):
        cat = "shorts"
        slot = "bottom"
        label = "Shorts"
    elif any(k in fname for k in ("skirt",)):
        cat = "skirt"
        slot = "bottom"
        label = "Skirt"
    elif any(k in fname for k in ("dress", "gown", "jumpsuit", "romper")):
        cat = "dress"
        slot = "full_body"
        label = "Dress"
    elif any(k in fname for k in ("boot", "chelsea", "chukka")):
        cat = "formal_shoes"
        slot = "shoes"
        label = "Boots"
    elif any(k in fname for k in ("sneaker", "trainer", "shoe", "loafer", "oxford", "derby", "sandal", "heel")):
        cat = "casual_shoes"
        slot = "shoes"
        label = "Shoes"
    elif any(k in fname for k in ("belt", "bag", "hat", "cap", "scarf", "wallet", "watch", "glasses", "accessory")):
        cat = "accessory"
        slot = "accessory"
        label = "Accessory"
    elif fname == "test.jpg" or not fname:
        cat = "jeans"
        slot = "bottom"
        label = "Jeans"
    else:
        # Infer from aspect ratio if available
        if img_pil is not None:
            w, h = img_pil.size
            ratio = h / max(w, 1)
            if ratio > 1.35:
                cat = "trousers"
                slot = "bottom"
                label = "Trousers"
            elif ratio < 0.8:
                cat = "casual_shoes"
                slot = "shoes"
                label = "Shoes"
            else:
                cat = "shirt"
                slot = "top"
                label = "Shirt"
        else:
            cat = "jeans"
            slot = "bottom"
            label = "Jeans"

    needs_review = confidence < confidence_threshold

    return TagResponse(
        category=cat,
        label=label,
        slot=slot,
        confidence=confidence,
        needs_review=needs_review,
        top_k=[
            TopKItem(category=cat, confidence=confidence),
            TopKItem(category="shirt" if cat != "shirt" else "t_shirt", confidence=0.04),
            TopKItem(category="jacket" if cat != "jacket" else "coat", confidence=0.03),
        ],
        colors=colors,
    )


def generate_mock_embedding(content: bytes, backbone: str) -> EmbedResponse:
    """Generate a deterministic 768-dimensional normalized float embedding."""
    seed = int(hashlib.sha256(content).hexdigest()[:8], 16)
    rng = np.random.RandomState(seed)
    vec = rng.randn(768).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    embedding = [round(float(x), 6) for x in vec.tolist()]
    return EmbedResponse(
        embedding=embedding,
        dim=768,
        model=backbone,
    )


def generate_mock_scores(
    items: list[ScoreItem], candidates: list[list[int]]
) -> ScoreOutfitsResponse:
    """Generate deterministic compatibility scores and explanation reasons."""
    scores: list[float] = []
    reasons: list[list[str]] = []

    for cand in candidates:
        cand_key = str(sorted(cand)).encode("utf-8")
        cand_seed = int(hashlib.sha256(cand_key).hexdigest()[:8], 16)
        score = round(0.50 + ((cand_seed % 45) / 100.0), 2)
        scores.append(score)
        reasons.append(["Color harmony matches", "Appropriate slot balance"])

    return ScoreOutfitsResponse(scores=scores, reasons=reasons)


def generate_mock_random_outfit(req: RandomOutfitRequest) -> RandomOutfitResponse:
    """Generate deterministic random outfit recommendations matching constraints."""
    if not req.items:
        return RandomOutfitResponse(outfits=[], message="No items provided")

    item_by_id: dict[int, OutfitItem] = {it.id: it for it in req.items}
    valid_locked_ids = [lid for lid in req.locked_ids if lid in item_by_id]

    # Filter items matching constraints
    # An empty occasion/season/style list on an item means 'matches anything'
    filtered_items: list[OutfitItem] = []
    for it in req.items:
        if req.constraints:
            if (
                req.constraints.occasion
                and it.occasions
                and req.constraints.occasion not in it.occasions
            ):
                continue
            if (
                req.constraints.season
                and it.seasons
                and req.constraints.season not in it.seasons
            ):
                continue
            if (
                req.constraints.style
                and it.styles
                and req.constraints.style not in it.styles
            ):
                continue
        filtered_items.append(it)

    if not filtered_items:
        return RandomOutfitResponse(
            outfits=[], message="No items match the specified constraints"
        )

    # Use seed for deterministic permutation/sampling, or random if not provided
    rng = random.Random(req.seed if req.seed is not None else random.randint(1, 10_000_000))

    # Group by slot
    by_slot: dict[str, list[OutfitItem]] = {}
    for it in filtered_items:
        by_slot.setdefault(it.slot, []).append(it)

    locked_items = [item_by_id[lid] for lid in valid_locked_ids]
    locked_slots = {it.slot for it in locked_items}

    # Generate up to n outfits
    outfits: list[OutfitResult] = []
    seen_combos: set[tuple[int, ...]] = set()

    for i in range(req.n * 3):
        combo_items = list(locked_items)
        # Attempt full_body or top+bottom
        if "full_body" in locked_slots:
            needed_slots = ["shoes", "accessory"]
        elif "top" in locked_slots or "bottom" in locked_slots:
            needed_slots = [s for s in ["top", "bottom", "shoes", "outerwear", "accessory"] if s not in locked_slots]
        else:
            # Random choice: full_body or top+bottom
            if by_slot.get("full_body") and rng.random() > 0.6:
                needed_slots = ["full_body", "shoes"]
            else:
                needed_slots = ["top", "bottom", "shoes"]
                if by_slot.get("outerwear") and (rng.random() > 0.4 or not by_slot.get("top") or not by_slot.get("bottom")):
                    needed_slots.append("outerwear")
                if by_slot.get("accessory") and (rng.random() > 0.5 or not by_slot.get("top") or not by_slot.get("bottom")):
                    needed_slots.append("accessory")

        for slot in needed_slots:
            candidates = by_slot.get(slot, [])
            if candidates:
                chosen = rng.choice(candidates)
                if chosen.id not in [c.id for c in combo_items]:
                    combo_items.append(chosen)

        # If standard slots yielded fewer items than available distinct slots, pick from any remaining slots
        if len(combo_items) < 3:
            used_slots = {it.slot for it in combo_items}
            unused_slots = [s for s in by_slot.keys() if s not in used_slots]
            # Enforce mutual exclusivity: full_body vs top/bottom
            if any(it.slot == "full_body" for it in combo_items):
                unused_slots = [s for s in unused_slots if s not in ("top", "bottom", "full_body")]
            elif any(it.slot in ("top", "bottom") for it in combo_items):
                unused_slots = [s for s in unused_slots if s != "full_body"]
            rng.shuffle(unused_slots)
            for extra_slot in unused_slots:
                extra_candidates = by_slot.get(extra_slot, [])
                if extra_candidates:
                    chosen = rng.choice(extra_candidates)
                    if chosen.id not in [c.id for c in combo_items]:
                        combo_items.append(chosen)

        if not combo_items:
            continue

        item_ids = tuple(sorted(it.id for it in combo_items))
        if item_ids in seen_combos:
            continue
        seen_combos.add(item_ids)

        # Deterministic score
        score_base = 0.70 + (int(hashlib.md5(str(item_ids).encode()).hexdigest()[:6], 16) % 25) / 100.0
        score = round(score_base, 2)
        outfits.append(
            OutfitResult(
                item_ids=list(item_ids),
                score=score,
                reasons=["Matches requested constraints", "Slot balance verified"],
            )
        )
        if len(outfits) >= req.n:
            break

    if req.mode == "top":
        outfits.sort(key=lambda o: o.score, reverse=True)

    msg = None if outfits else "Unable to form valid outfits with provided constraints"
    return RandomOutfitResponse(outfits=outfits, message=msg)
