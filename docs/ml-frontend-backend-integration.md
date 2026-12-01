# Integration Between React Frontend and Python ML Backend

## Architecture Overview

Fitfolio uses a three-tier architecture connecting a Next.js (App Router, React, TypeScript) frontend and Backend-for-Frontend (BFF) API routes to Supabase (Auth, Postgres with `pgvector`, and Storage) and the Python FastAPI ML service:

```text
React Client (WardrobeView / OutfitStudioView / GarmentDetailModal)
  ├── Direct Upload ──▶ Supabase Storage (wardrobe-images)
  └── Fetch JSON ─────▶ Next.js API Routes (frontend/src/app/api/*)
                          ├── Supabase Auth + Postgres (items, outfits, outfit_items)
                          └── frontend/src/lib/ml-client.ts (X-API-Key)
                                └── Python FastAPI ML Service (ml/service/main.py)
                                      ├── /health
                                      ├── /ingest_url (/tag, /embed, /remove_background)
                                      ├── /score_outfits
                                      └── /random_outfit
```

## Key Implementation Files

- **Python ML Service**: `ml/service/main.py`, `ml/service/config.py`, `ml/service/registry.py`, `ml/service/schemas.py`, `ml/service/errors.py`, `ml/service/routers/{health,images,outfits}.py`
- **Deployment**: `ml/Dockerfile`, `ml/modal_app.py`
- **Database Schema**: `supabase/schema.sql`
- **Next.js ML Client & Mappers**: `frontend/src/lib/ml-client.ts`, `frontend/src/lib/mappers.ts`, `frontend/src/types/fitfolio.ts`
- **Next.js BFF Routes**: `frontend/src/app/api/health/route.ts`, `frontend/src/app/api/items/ingest/route.ts`, `frontend/src/app/api/outfits/generate/route.ts`, `frontend/src/app/api/outfits/score/route.ts`
- **React UI Consumers**: `frontend/src/components/WardrobeView.tsx`, `frontend/src/components/GarmentDetailModal.tsx`, `frontend/src/components/OutfitStudioView.tsx`

## Python FastAPI ML Service (`ml/service/`)

- **App Factory & Auth (`ml/service/main.py`, `ml/service/config.py`)**:
  - `create_app` configures CORS (`FITFOLIO_CORS_ORIGINS`), uniform JSON error handlers (`{ "error": { "code", "message" } }` in `ml/service/errors.py`), and an `api_key_guard` HTTP middleware enforcing `X-API-Key == FITFOLIO_API_KEY` on all routes except `OPTIONS` preflight and `GET /health`.
  - `Settings` reads `FITFOLIO_MOCK` (default `true`), `FITFOLIO_PRELOAD` (default `false`), `FITFOLIO_DEVICE` (`auto`), `FITFOLIO_BACKBONE` (`facebook/dinov2-base`), `FITFOLIO_CLASSIFIER_PATH`, `FITFOLIO_COMPATIBILITY_PATH`, `FITFOLIO_TAG_CONFIDENCE_THRESHOLD` (`0.6`), `FITFOLIO_BG_MODEL` (`u2netp`), and `FITFOLIO_MAX_UPLOAD_MB` (`10`).
- **Thread-Safe Lazy Model Registry (`ml/service/registry.py`)**:
  - `ModelRegistry` lazily loads `RembgRemover`, the DINOv2 backbone/processor, `ClassifierBundle`, and `OutfitTransformer` behind a `threading.Lock()`, verifies that the classifier checkpoint's `backbone` matches `FITFOLIO_BACKBONE`, and preloads models on startup when `FITFOLIO_MOCK=false` and `FITFOLIO_PRELOAD=true`.
- **Deployment (`ml/Dockerfile`, `ml/modal_app.py`)**:
  - `ml/Dockerfile` builds a `python:3.12-slim` image running `uvicorn service.main:app` on `${PORT:-7860}` with `FITFOLIO_MOCK=false` and `FITFOLIO_PRELOAD=true`.
  - `ml/modal_app.py` exposes `fastapi_app` as a Modal ASGI app (`fitfolio-ml`, Python 3.12, 4096 MB memory, 300s timeout, `fitfolio-ml-secrets`).

## Supabase Persistence Contract (`supabase/schema.sql`)

- **`public.items`**: Stores `category`, `label`, `slot`, `confidence`, `needs_review`, `top_k` (`jsonb`), `dominant_colors` (`jsonb`), `original_image_path`, `cutout_image_path`, `original_image_url`, `cutout_image_url`, and `embedding vector(768)` (via `pgvector`).
- **`public.outfits` & `public.outfit_items`**: Stores `compatibility_score` (`double precision`), `reasons` (`jsonb`), and ordered item memberships (`slot`, `position`).
- **Storage & RLS**: `wardrobe-images` bucket holds `{user_id}/originals/*` and `{user_id}/cutouts/*`; Row Level Security restricts all table rows and storage mutations to `auth.uid()`.

## Next.js BFF & Client Integration

All ML service calls occur server-side from Next.js API routes via `frontend/src/lib/ml-client.ts`, which resolves `ML_SERVICE_URL` (default `http://localhost:8000`) and attaches `X-API-Key` from `ML_API_KEY` so credentials are never exposed to the browser:

1. **Health Check (`GET /api/health` -> `GET /health`)**:
   - `callMlHealth()` checks service reachability, mock status, device, and loaded model flags, returning HTTP `503` (`status: "degraded"`) if unreachable.
2. **Garment Ingestion (`POST /api/items/ingest` -> `POST /ingest_url`)**:
   - `WardrobeView.tsx` uploads raw images (`jpg`/`jpeg`/`png`/`webp`) directly to Supabase Storage under `{userId}/originals/{uuid}.{ext}` and posts `{ storagePath, originalUrl, filename }` to `/api/items/ingest`.
   - `/api/items/ingest` creates a 120-second Supabase signed URL (`fetchUrl`) and calls `callMlIngestUrl({ imageUrl: fetchUrl, filename, background: "transparent" })`.
   - The ML service downloads the image, removes the background, tags it, and extracts the 768-dim DINOv2 embedding in one pass (`IngestUrlResponse`).
   - `/api/items/ingest` decodes `cutout_base64`, uploads the PNG to `{user.id}/cutouts/{uuid}.png`, enriches the fallback display name with the top dominant colour, persists the row with `embedding: JSON.stringify(mlRes.embed.embedding)`, and returns a `GarmentItem` via `mapDbItem`.
   - `WardrobeView.tsx` and `GarmentDetailModal.tsx` render the cutout image, AI confidence meter, `needsReview` badge, and dominant colour swatches/shares, and allow manual name/slot overrides via `PUT /api/items/[id]` (setting `needsReview: false`).
3. **Outfit Generation (`POST /api/outfits/generate` -> `POST /random_outfit`)**:
   - `OutfitStudioView.tsx` posts `{ lockedIds }` to `/api/outfits/generate` (including when `"Style in Studio"` pre-locks an item from the wardrobe).
   - `/api/outfits/generate` loads all user items from Supabase, parses stored embeddings (`parseEmbedding`) and dominant colour names, calls `callMlRandomOutfit`, saves the resulting outfit (`compatibility_score: generated.score ?? generated.compatibility_score ?? 0`, `reasons`) and `outfit_items`, and returns `OutfitData` via `mapDbOutfit`.
   - **Observed Contract Detail**: In `frontend/src/lib/ml-client.ts`, `callMlRandomOutfit` currently serializes `locked_item_ids` and `num_outfits`, whereas `RandomOutfitRequest` in `ml/service/schemas.py` defines `locked_ids` and `n` (so Pydantic defaults `locked_ids=[]` and `n=5` unless aligned).
4. **Custom Outfit Scoring (`POST /api/outfits/score` -> `POST /score_outfits`)**:
   - When a user manually selects or clears items in `OutfitStudioView.tsx`, `/api/outfits/score` fetches the selected rows from `items`, calls `callMlScoreOutfits(mlItems, [itemIds])`, persists the returned score and `reasons` to `outfits` and `outfit_items`, and returns the updated `OutfitData`.
