import type { GarmentItem, LookbookItem, OutfitData, OutfitItemEntry } from "@/types/fitfolio";

/* eslint-disable @typescript-eslint/no-explicit-any */

export function parseEmbedding(raw: unknown): number[] {
  if (Array.isArray(raw)) {
    return raw.map((v) => Number(v));
  }
  if (typeof raw === "string") {
    try {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) return parsed.map((v) => Number(v));
    } catch {
      return [];
    }
  }
  return [];
}

export function mapDbItem(row: any): GarmentItem {
  return {
    id: row.id,
    userId: row.user_id,
    name: row.name,
    category: row.category,
    label: row.label ?? row.category,
    slot: row.slot,
    confidence: Number(row.confidence ?? 0.85),
    needsReview: Boolean(row.needs_review),
    topK: Array.isArray(row.top_k) ? row.top_k : [],
    dominantColors: Array.isArray(row.dominant_colors) ? row.dominant_colors : [],
    originalImageUrl: row.original_image_url ?? null,
    cutoutImageUrl: row.cutout_image_url ?? null,
    createdAt: row.created_at,
  };
}

export function mapDbOutfit(row: any): OutfitData {
  const rawItems = Array.isArray(row.outfit_items) ? row.outfit_items : [];
  const sorted = [...rawItems].sort((a, b) => (a.position ?? 0) - (b.position ?? 0));

  const items: OutfitItemEntry[] = sorted
    .filter((oi) => oi.items)
    .map((oi) => ({
      slot: oi.slot,
      item: mapDbItem(oi.items),
    }));

  return {
    id: row.id,
    compatibilityScore: Number(row.compatibility_score ?? 0),
    reasons: Array.isArray(row.reasons) ? row.reasons : [],
    items,
    createdAt: row.created_at,
  };
}

export function mapDbLookbookEntry(row: any): LookbookItem {
  return {
    id: row.id,
    outfitId: row.outfit_id,
    notes: row.notes ?? null,
    occasion: row.occasion ?? "Casual",
    isFavorite: Boolean(row.is_favorite),
    outfit: row.outfits ? mapDbOutfit(row.outfits) : { id: row.outfit_id, compatibilityScore: 0, reasons: [], items: [] },
    createdAt: row.created_at,
  };
}
