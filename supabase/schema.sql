-- Fitfolio Web App — Supabase Postgres + pgvector + Storage Schema
-- Run this in your Supabase SQL Editor.

-- 1. Enable pgvector for 768-dim DINOv2 embeddings
create extension if not exists vector;

-- 2. Wardrobe Items
create table if not exists public.items (
  id bigint generated always as identity primary key,
  user_id uuid not null references auth.users(id) on delete cascade,
  name text not null,
  category text not null,
  label text,
  slot text not null,
  confidence double precision not null default 0.85,
  needs_review boolean not null default false,
  top_k jsonb not null default '[]'::jsonb,
  dominant_colors jsonb not null default '[]'::jsonb,
  original_image_path text,
  cutout_image_path text,
  original_image_url text,
  cutout_image_url text,
  embedding vector(768),
  created_at timestamptz not null default now()
);

create index if not exists items_user_slot_idx on public.items (user_id, slot);
create index if not exists items_user_created_idx on public.items (user_id, created_at desc);

-- 3. Outfits (generated or custom-scored)
create table if not exists public.outfits (
  id bigint generated always as identity primary key,
  user_id uuid not null references auth.users(id) on delete cascade,
  compatibility_score double precision not null default 0.0,
  reasons jsonb not null default '[]'::jsonb,
  created_at timestamptz not null default now()
);

create index if not exists outfits_user_created_idx on public.outfits (user_id, created_at desc);

-- 4. Outfit <-> Item join table
create table if not exists public.outfit_items (
  id bigint generated always as identity primary key,
  outfit_id bigint not null references public.outfits(id) on delete cascade,
  item_id bigint not null references public.items(id) on delete cascade,
  slot text not null,
  position integer not null default 0
);

create index if not exists outfit_items_outfit_idx on public.outfit_items (outfit_id);

-- 5. Lookbook Entries
create table if not exists public.lookbook_entries (
  id bigint generated always as identity primary key,
  user_id uuid not null references auth.users(id) on delete cascade,
  outfit_id bigint not null references public.outfits(id) on delete cascade,
  notes text,
  occasion text not null default 'Casual',
  is_favorite boolean not null default false,
  created_at timestamptz not null default now()
);

create index if not exists lookbook_user_created_idx on public.lookbook_entries (user_id, created_at desc);

-- 6. Row Level Security (RLS)
alter table public.items enable row level security;
alter table public.outfits enable row level security;
alter table public.outfit_items enable row level security;
alter table public.lookbook_entries enable row level security;

-- Items policies
create policy "Users manage own items"
  on public.items for all
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

-- Outfits policies
create policy "Users manage own outfits"
  on public.outfits for all
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

-- Outfit items policies (via parent outfit ownership)
create policy "Users manage own outfit_items"
  on public.outfit_items for all
  using (
    exists (
      select 1 from public.outfits o
      where o.id = outfit_id and o.user_id = auth.uid()
    )
  )
  with check (
    exists (
      select 1 from public.outfits o
      where o.id = outfit_id and o.user_id = auth.uid()
    )
  );

-- Lookbook policies
create policy "Users manage own lookbook"
  on public.lookbook_entries for all
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

-- 7. Storage Bucket for Wardrobe Images (originals + cutouts)
insert into storage.buckets (id, name, public)
values ('wardrobe-images', 'wardrobe-images', true)
on conflict (id) do nothing;

create policy "Authenticated users upload own wardrobe images"
  on storage.objects for insert
  to authenticated
  with check (
    bucket_id = 'wardrobe-images'
    and (storage.foldername(name))[1] = auth.uid()::text
  );

create policy "Users update/delete own wardrobe images"
  on storage.objects for delete
  to authenticated
  using (
    bucket_id = 'wardrobe-images'
    and (storage.foldername(name))[1] = auth.uid()::text
  );

create policy "Public read wardrobe images"
  on storage.objects for select
  to public
  using (bucket_id = 'wardrobe-images');
