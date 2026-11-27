"""Health check endpoint router."""
from fastapi import APIRouter, Request

from service.config import get_settings, resolve_device
from service.registry import registry
from service.schemas import HealthResponse, ModelsStatus

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
async def get_health(request: Request) -> HealthResponse:
    """Return service health, mock mode flag, compute device, and loaded model status."""
    settings = getattr(request.app.state, "settings", None) or get_settings()
    device = resolve_device(settings)
    if settings.MOCK:
        models = ModelsStatus(
            backbone=None,
            classifier=False,
            compatibility=False,
        )
    else:
        models = ModelsStatus(
            backbone=settings.BACKBONE if registry.is_backbone_loaded() else None,
            classifier=registry.is_classifier_loaded(),
            compatibility=registry.is_compatibility_loaded(),
        )
    return HealthResponse(
        status="ok",
        mock=settings.MOCK,
        device=device,
        models=models,
    )
