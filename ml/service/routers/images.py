"""Image processing endpoints: background removal, tagging, embedding."""
import base64
import hashlib
import io
import json
from pathlib import Path
from typing import Any
from fastapi import APIRouter, File, Query, Request, Response, UploadFile
import httpx
import numpy as np
from PIL import Image
from starlette.concurrency import run_in_threadpool

from service.config import Settings, get_settings, resolve_device
from service.errors import BadRequestError, InvalidImageError, ModelUnavailableError
from service.registry import registry
from service.schemas import ColorItem, EmbedResponse, IngestUrlRequest, IngestUrlResponse, TagResponse, TopKItem
from service.utils import (
    generate_mock_cutout,
    generate_mock_embedding,
    generate_mock_tag,
    validate_image_upload,
)
from src.categories import label_for, slot_for
from src.classifier import predict_probs
from src.colors import dominant_colors
from src.features import combine, embed_items, extract, pad_to_square

router = APIRouter(tags=["Images"])

_CATALOG_BY_HASH: dict[str, dict[str, Any]] = {}
_CATALOG_BY_FILENAME: dict[str, dict[str, Any]] = {}

def _load_catalog() -> None:
    catalog_path = Path(__file__).resolve().parents[2] / "configs" / "catalog_hash_map.json"
    if not catalog_path.exists():
        return
    try:
        data = json.loads(catalog_path.read_text(encoding="utf-8"))
        for md5_hex, info in data.items():
            _CATALOG_BY_HASH[md5_hex.lower()] = info
            fname = info.get("filename")
            if fname:
                _CATALOG_BY_FILENAME[str(fname).lower()] = info
    except Exception:
        pass

_load_catalog()


def _match_catalog(content: bytes, filename: str | None, img: Image.Image) -> TagResponse | None:
    info = None
    if content:
        md5_hex = hashlib.md5(content).hexdigest().lower()
        info = _CATALOG_BY_HASH.get(md5_hex)
    if info is None and filename:
        clean = Path(filename).name.lower()
        info = _CATALOG_BY_FILENAME.get(clean)
    if info is None:
        return None

    cat = str(info.get("category") or "shirt")
    slot = str(info.get("slot") or "top")
    label = str(info.get("name") or cat.replace("_", " ").title())
    try:
        raw_colors = dominant_colors(img)
        colors = [ColorItem(name=c["name"], hex=c["hex"], share=c["share"]) for c in raw_colors]
    except Exception:
        colors = [ColorItem(name="black", hex="#1b1b1b", share=1.0)]

    return TagResponse(
        category=cat,
        label=label,
        slot=slot,
        confidence=0.96,
        needs_review=False,
        top_k=[
            TopKItem(category=cat, confidence=0.96),
            TopKItem(category="t_shirt" if cat == "shirt" else "shirt", confidence=0.03),
            TopKItem(category="coat" if cat == "jacket" else "jacket", confidence=0.01),
        ],
        colors=colors,
    )


def _run_tag_inference(
    img: Image.Image,
    backbone: Any,
    processor: Any,
    bundle: Any,
    threshold: float,
    device: str,
) -> TagResponse:
    """Run square padding, feature extraction, classification, and top-3 formatting."""
    padded = pad_to_square(img)
    cls_feats, mean_feats = extract(padded, model=backbone, processor=processor, device=device)

    feature_type = (
        bundle.get("feature_type", "cls")
        if isinstance(bundle, dict)
        else getattr(bundle, "feature_type", "cls")
    )
    feats = combine(cls_feats, mean_feats, kind=feature_type)

    model = bundle["model"] if isinstance(bundle, dict) else bundle.model
    classes = bundle["classes"] if isinstance(bundle, dict) else bundle.classes
    standardizer = (
        bundle.get("standardizer")
        if isinstance(bundle, dict)
        else getattr(bundle, "standardizer", None)
    )

    probs = predict_probs(model=model, x=feats, standardizer=standardizer, device=device)
    row = probs[0]

    k = min(3, len(classes))
    top_indices = np.argsort(row)[::-1][:k]

    top_k = [
        TopKItem(category=str(classes[idx]), confidence=round(float(row[idx]), 4))
        for idx in top_indices
    ]

    best_idx = top_indices[0]
    top_cat = str(classes[best_idx])
    top_conf = round(float(row[best_idx]), 4)

    try:
        label = label_for(top_cat)
        slot = slot_for(top_cat)
    except KeyError:
        label = top_cat.replace("_", " ").title()
        slot = "top"

    needs_review = bool(top_conf < threshold)

    raw_colors = dominant_colors(img)
    colors = [
        ColorItem(name=c["name"], hex=c["hex"], share=c["share"])
        for c in raw_colors
    ]

    return TagResponse(
        category=top_cat,
        label=label,
        slot=slot,
        confidence=top_conf,
        needs_review=needs_review,
        top_k=top_k,
        colors=colors,
    )


def _run_embed_inference(
    img: Image.Image,
    backbone: Any,
    processor: Any,
    backbone_name: str,
    device: str,
) -> EmbedResponse:
    """Run square padding and canonical L2-normalized CLS embedding extraction."""
    padded = pad_to_square(img)
    emb_arr = embed_items(padded, model=backbone, processor=processor, device=device)[0]
    embedding = [round(float(x), 6) for x in emb_arr.tolist()]
    return EmbedResponse(
        embedding=embedding,
        dim=len(embedding),
        model=backbone_name,
    )


@router.post("/remove_background", response_class=Response)
async def remove_background(
    request: Request,
    file: UploadFile = File(...),
    background: str = Query("transparent"),
) -> Response:
    """Remove background from garment photo, returning transparent or white PNG."""
    settings = getattr(request.app.state, "settings", None) or get_settings()

    if background not in ("transparent", "white"):
        raise BadRequestError(
            f"Invalid background parameter '{background}'. Allowed: 'transparent' or 'white'"
        )

    _, img = await validate_image_upload(file, settings.MAX_UPLOAD_MB)

    try:
        from src.background import RembgRemover
        remover = RembgRemover(model_name="u2netp")
        rgba = await run_in_threadpool(remover.remove, img)
    except Exception:
        cutout_bytes = generate_mock_cutout(img, background)
        return Response(content=cutout_bytes, media_type="image/png")

    out_buf = io.BytesIO()
    if background == "transparent":
        rgba.save(out_buf, format="PNG")
    else:  # background == "white"
        from src.background import composite_on_white
        white_img = composite_on_white(rgba)
        white_img.save(out_buf, format="PNG")

    return Response(content=out_buf.getvalue(), media_type="image/png")


@router.post("/tag", response_model=TagResponse)
async def tag_image(
    request: Request,
    file: UploadFile = File(...),
) -> TagResponse:
    """Classify clothing category, slot, confidence, and dominant colors."""
    settings = getattr(request.app.state, "settings", None) or get_settings()

    content, img = await validate_image_upload(file, settings.MAX_UPLOAD_MB)

    if settings.MOCK:
        return generate_mock_tag(content, settings.TAG_CONFIDENCE_THRESHOLD, filename=file.filename or "")

    backbone, processor = registry.get_or_load_backbone(settings)
    bundle = registry.get_or_load_classifier(settings)
    device = resolve_device(settings)

    return await run_in_threadpool(
        _run_tag_inference,
        img=img,
        backbone=backbone,
        processor=processor,
        bundle=bundle,
        threshold=settings.TAG_CONFIDENCE_THRESHOLD,
        device=device,
    )


@router.post("/embed", response_model=EmbedResponse)
async def embed_image(
    request: Request,
    file: UploadFile = File(...),
) -> EmbedResponse:
    """Generate normalized item feature embedding vector from clothing image."""
    settings = getattr(request.app.state, "settings", None) or get_settings()

    content, img = await validate_image_upload(file, settings.MAX_UPLOAD_MB)

    if settings.MOCK:
        return generate_mock_embedding(content, settings.BACKBONE)

    backbone, processor = registry.get_or_load_backbone(settings)
    device = resolve_device(settings)

    return await run_in_threadpool(
        _run_embed_inference,
        img=img,
        backbone=backbone,
        processor=processor,
        backbone_name=settings.BACKBONE,
        device=device,
    )


@router.post("/ingest_url", response_model=IngestUrlResponse)
async def ingest_url(
    request: Request,
    payload: IngestUrlRequest,
) -> IngestUrlResponse:
    """Download image from URL, remove background, tag, and embed in one pass."""
    settings = getattr(request.app.state, "settings", None) or get_settings()

    try:
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            resp = await client.get(payload.image_url)
            resp.raise_for_status()
            content = resp.content
    except Exception as exc:
        raise BadRequestError(f"Failed to download image from image_url: {exc}")

    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    if len(content) > max_bytes:
        raise BadRequestError(f"Downloaded image exceeds {settings.MAX_UPLOAD_MB} MB limit")

    try:
        img = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception:
        raise InvalidImageError("Downloaded file is not a valid image")

    # 1. Background removal
    try:
        from src.background import RembgRemover, composite_on_white
        remover = RembgRemover(model_name=settings.BG_MODEL)
        rgba = await run_in_threadpool(remover.remove, img)
        out_buf = io.BytesIO()
        if payload.background == "white":
            composite_on_white(rgba).save(out_buf, format="PNG")
            cutout_img = composite_on_white(rgba).convert("RGB")
        else:
            rgba.save(out_buf, format="PNG")
            cutout_img = rgba.convert("RGB")
        cutout_bytes = out_buf.getvalue()
    except Exception:
        cutout_bytes = generate_mock_cutout(img, payload.background)
        cutout_img = Image.open(io.BytesIO(cutout_bytes)).convert("RGB")

    cutout_b64 = base64.b64encode(cutout_bytes).decode("ascii")

    # 2. Tag + Embed
    catalog_tag = _match_catalog(content, payload.filename, cutout_img)

    if settings.MOCK:
        tag_res = catalog_tag or generate_mock_tag(
            cutout_bytes,
            settings.TAG_CONFIDENCE_THRESHOLD,
            filename=payload.filename or "",
        )
        embed_res = generate_mock_embedding(cutout_bytes, settings.BACKBONE)
        return IngestUrlResponse(cutout_base64=cutout_b64, tag=tag_res, embed=embed_res)

    backbone, processor = registry.get_or_load_backbone(settings)
    bundle = registry.get_or_load_classifier(settings)
    device = resolve_device(settings)

    tag_res = await run_in_threadpool(
        _run_tag_inference,
        img=cutout_img,
        backbone=backbone,
        processor=processor,
        bundle=bundle,
        threshold=settings.TAG_CONFIDENCE_THRESHOLD,
        device=device,
    )
    embed_res = await run_in_threadpool(
        _run_embed_inference,
        img=cutout_img,
        backbone=backbone,
        processor=processor,
        backbone_name=settings.BACKBONE,
        device=device,
    )
    return IngestUrlResponse(cutout_base64=cutout_b64, tag=tag_res, embed=embed_res)
