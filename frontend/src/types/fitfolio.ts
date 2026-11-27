export interface ColorInfo {
  name: string;
  hex: string;
  share: number;
}

export interface TopKItem {
  category: string;
  confidence: number;
}

export interface GarmentItem {
  id: number;
  userId?: string;
  name: string;
  category: string;
  label?: string;
  slot: string;
  confidence: number;
  needsReview: boolean;
  topK?: TopKItem[];
  dominantColors: ColorInfo[];
  originalImageUrl: string | null;
  cutoutImageUrl: string | null;
  createdAt?: string;
}

export interface OutfitItemEntry {
  slot: string;
  item: GarmentItem;
}

export interface OutfitData {
  id: number;
  compatibilityScore: number;
  reasons: string[];
  items: OutfitItemEntry[];
  createdAt?: string;
}

export interface LookbookItem {
  id: number;
  outfitId: number;
  notes: string | null;
  occasion: string;
  isFavorite: boolean;
  outfit: OutfitData;
  createdAt?: string;
}

export const STANDARD_SLOTS = [
  "top",
  "bottom",
  "full_body",
  "outerwear",
  "shoes",
  "accessory",
] as const;

export const SLOT_LABELS: Record<string, string> = {
  all: "All",
  top: "Top",
  bottom: "Bottom",
  full_body: "Full Body",
  outerwear: "Outerwear",
  shoes: "Shoes",
  accessory: "Accessory",
};

export const OCCASION_OPTIONS = [
  "Casual",
  "Work / Formal",
  "Party / Evening",
  "Weekend",
  "Summer Beach",
] as const;
