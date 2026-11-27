"""FastAPI application factory and instance entrypoint."""
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from service.config import Settings, get_settings
from service.errors import register_error_handlers
from service.registry import registry
from service.routers.health import router as health_router
from service.routers.images import router as images_router
from service.routers.outfits import router as outfits_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for startup model preloading and cleanup."""
    settings = getattr(app.state, "settings", None) or get_settings()
    if not settings.MOCK and getattr(settings, "PRELOAD", False):
        registry.preload(settings)
    yield


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the Fitfolio ML FastAPI service."""
    app_settings = settings or get_settings()

    app = FastAPI(
        title="Fitfolio ML Service",
        description="Machine learning service for clothing tagging, background removal, embeddings, and outfit scoring/generation.",
        version="1.0.0",
        lifespan=lifespan,
    )

    # Attach settings to application state
    app.state.settings = app_settings

    # CORS for web frontend / Vercel BFF
    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.CORS_ORIGINS or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Optional API key protection for deployed ML service (skip /health and CORS preflight)
    @app.middleware("http")
    async def api_key_guard(request: Request, call_next):
        if app_settings.API_KEY and request.method != "OPTIONS" and request.url.path != "/health":
            provided = request.headers.get("x-api-key", "").strip()
            if provided != app_settings.API_KEY:
                return JSONResponse(
                    status_code=401,
                    content={"error": {"code": "UNAUTHORIZED", "message": "Invalid or missing X-API-Key"}},
                )
        return await call_next(request)

    # Register error handlers for uniform error format
    register_error_handlers(app)

    # Include endpoint routers
    app.include_router(health_router)
    app.include_router(images_router)
    app.include_router(outfits_router)

    if not app_settings.MOCK and getattr(app_settings, "PRELOAD", False):
        registry.preload(app_settings)

    return app


app = create_app()
