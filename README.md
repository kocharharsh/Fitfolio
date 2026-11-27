# Fitfolio ML · AI Digital Wardrobe (Web App)

Full-stack web migration of Fitfolio designed for **Vercel + Supabase + FastAPI ML Service**.

## Architecture

- **`frontend/`**: Next.js (App Router, TypeScript, Tailwind CSS) with **Limestone Atelier** (light) and **Espresso Noir** (dark) themes, Wardrobe Catalog, Outfit Studio, and Saved Lookbook.
- **`supabase/schema.sql`**: Postgres + `pgvector` schema (`items`, `outfits`, `outfit_items`, `lookbook_entries`), Row Level Security (RLS), and `wardrobe-images` Storage bucket.
- **`ml/`**: Python FastAPI + PyTorch (`facebook/dinov2-base`, `rembg` background removal, category classifier, compatibility scorer, random outfit generator), including `POST /ingest_url`, `X-API-Key` guard, and `Dockerfile`.

## Setup

### 1. Supabase
1. Create a Supabase project.
2. Run [`supabase/schema.sql`](supabase/schema.sql) in the Supabase SQL Editor.

### 2. ML Service (`ml/`)
```bash
cd ml
pip install -r requirements.txt
# Local mock mode (fast) or real model mode (FITFOLIO_MOCK=false)
FITFOLIO_MOCK=true uvicorn service.main:app --host 0.0.0.0 --port 8000
```
For production deployment (Hugging Face Spaces / Railway / Render), use `ml/Dockerfile` and set `FITFOLIO_API_KEY`.

### 3. Frontend (`frontend/`)
```bash
cd frontend
cp .env.local.example .env.local
# Fill in NEXT_PUBLIC_SUPABASE_URL, NEXT_PUBLIC_SUPABASE_ANON_KEY, ML_SERVICE_URL, ML_API_KEY
npm install
npm run dev
```
Deploy `frontend/` directly to **Vercel** with the same environment variables.
