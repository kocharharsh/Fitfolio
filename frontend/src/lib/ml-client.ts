import type { ColorInfo, TopKItem } from "@/types/fitfolio";

function getMlBaseUrl(): string {
  return (process.env.ML_SERVICE_URL || "http://localhost:8000").replace(/\/+$/, "");
}

function getMlHeaders(): Record<string, string> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  };
  const apiKey = process.env.ML_API_KEY?.trim();
  if (apiKey) {
    headers["X-API-Key"] = apiKey;
  }
  return headers;
}

export interface MLIngestUrlResponse {
  cutout_base64: string;
  tag: {
    category: string;
    label: string;
    slot: string;
    confidence: number;
    needs_review: boolean;
    top_k: TopKItem[];
    colors: ColorInfo[];
  };
  embed: {
    embedding: number[];
    dim: number;
    model: string;
  };
}

export async function callMlIngestUrl(params: {
  imageUrl: string;
  filename?: string;
  background?: "transparent" | "white";
}): Promise<MLIngestUrlResponse> {
  const res = await fetch(`${getMlBaseUrl()}/ingest_url`, {
    method: "POST",
    headers: getMlHeaders(),
    body: JSON.stringify({
      image_url: params.imageUrl,
      filename: params.filename,
      background: params.background ?? "transparent",
    }),
  });

  if (!res.ok) {
    const text = await res.text();
    throw new Error(`ML ingest_url failed (${res.status}): ${text}`);
  }
  return res.json();
}

export interface MLScoreItem {
  id: number;
  slot: string;
  embedding: number[];
  colors: string[];
}

export interface MLScoreOutfitsResponse {
  scores: number[];
  reasons: string[][];
}

export async function callMlScoreOutfits(
  items: MLScoreItem[],
  candidates: number[][]
): Promise<MLScoreOutfitsResponse> {
  const res = await fetch(`${getMlBaseUrl()}/score_outfits`, {
    method: "POST",
    headers: getMlHeaders(),
    body: JSON.stringify({ items, candidates }),
  });

  if (!res.ok) {
    const text = await res.text();
    throw new Error(`ML score_outfits failed (${res.status}): ${text}`);
  }
  return res.json();
}

export interface MLRandomOutfitItem {
  id: number;
  category: string;
  slot: string;
  embedding: number[];
  colors: string[];
}

export interface MLRandomOutfitResponse {
  outfits: {
    item_ids: number[];
    slots?: Record<string, number>;
    score?: number;
    compatibility_score?: number;
    reasons: string[];
  }[];
}

export async function callMlRandomOutfit(params: {
  items: MLRandomOutfitItem[];
  locked_item_ids: number[];
  num_outfits?: number;
  constraints?: Record<string, string>;
  seed?: number;
}): Promise<MLRandomOutfitResponse> {
  const res = await fetch(`${getMlBaseUrl()}/random_outfit`, {
    method: "POST",
    headers: getMlHeaders(),
    body: JSON.stringify({
      items: params.items,
      locked_item_ids: params.locked_item_ids,
      num_outfits: params.num_outfits ?? 1,
      constraints: params.constraints ?? {},
      seed: params.seed ?? null,
    }),
  });

  if (!res.ok) {
    const text = await res.text();
    throw new Error(`ML random_outfit failed (${res.status}): ${text}`);
  }
  return res.json();
}

export async function callMlHealth() {
  const res = await fetch(`${getMlBaseUrl()}/health`, {
    method: "GET",
    headers: getMlHeaders(),
    cache: "no-store",
  });
  if (!res.ok) {
    throw new Error(`ML health check failed (${res.status})`);
  }
  return res.json();
}
