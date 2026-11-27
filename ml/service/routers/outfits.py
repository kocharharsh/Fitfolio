"""Outfit scoring and generation endpoints."""
from fastapi import APIRouter, Request

from service.config import get_settings, resolve_device
from service.errors import BadRequestError, ModelUnavailableError
from service.registry import registry
from service.schemas import (
    OutfitResult,
    RandomOutfitRequest,
    RandomOutfitResponse,
    ScoreOutfitsRequest,
    ScoreOutfitsResponse,
)
from service.utils import generate_mock_random_outfit, generate_mock_scores
from src.generator import generate_random_outfit, score_outfit_candidates

router = APIRouter(tags=["Outfits"])


@router.post("/score_outfits", response_model=ScoreOutfitsResponse)
async def score_outfits(
    request: Request,
    body: ScoreOutfitsRequest,
) -> ScoreOutfitsResponse:
    """Score candidate outfits for aesthetic compatibility."""
    settings = getattr(request.app.state, "settings", None) or get_settings()

    # Validate that all candidate item IDs exist in the items list
    item_by_id = {it.id: it for it in body.items}
    for cand in body.candidates:
        for iid in cand:
            if iid not in item_by_id:
                raise BadRequestError(f"Candidate contains unknown item id {iid}")

    if settings.MOCK:
        return generate_mock_scores(body.items, body.candidates)

    model = registry.get_or_load_compatibility(settings)
    device = resolve_device(settings)

    try:
        scores, reasons = score_outfit_candidates(
            items=body.items,
            candidate_id_lists=body.candidates,
            compatibility_model=model,
            device=device,
        )
    except KeyError as exc:
        raise BadRequestError(str(exc)) from exc

    return ScoreOutfitsResponse(scores=scores, reasons=reasons)


@router.post("/random_outfit", response_model=RandomOutfitResponse)
async def random_outfit(
    request: Request,
    body: RandomOutfitRequest,
) -> RandomOutfitResponse:
    """Generate outfit recommendations matching constraints and locked items."""
    settings = getattr(request.app.state, "settings", None) or get_settings()

    if settings.MOCK:
        return generate_mock_random_outfit(body)

    model = registry.get_or_load_compatibility(settings)
    device = resolve_device(settings)

    outfits_data, message = generate_random_outfit(
        items=body.items,
        locked_ids=body.locked_ids,
        constraints=body.constraints,
        compatibility_model=model,
        mode=body.mode,
        n=body.n,
        seed=body.seed,
        device=device,
    )

    outfits = [
        OutfitResult(
            item_ids=o["item_ids"],
            score=o["score"],
            reasons=o["reasons"],
        )
        for o in outfits_data
    ]
    return RandomOutfitResponse(outfits=outfits, message=message)

