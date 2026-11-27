"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { createClient } from "@/lib/supabase/client";
import { GarmentItem, SLOT_LABELS } from "@/types/fitfolio";
import { GarmentDetailModal } from "./GarmentDetailModal";
import ClothingRailHero, { RailGarment } from "./ui/product-rail-gallery";

interface WardrobeViewProps {
  userId: string;
  onStyleInStudio: (item: GarmentItem) => void;
}

const FILTER_SLOTS = ["all", "top", "bottom", "full_body", "outerwear", "shoes", "accessory"];
const HIDDEN_RAIL_STORAGE_KEY = "fitfolio:hidden-rail-ids";

export function WardrobeView({ userId, onStyleInStudio }: WardrobeViewProps) {
  const [items, setItems] = useState<GarmentItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [slotFilter, setSlotFilter] = useState<string>("all");
  const [viewMode, setViewMode] = useState<"hybrid" | "grid">("grid");
  const [hiddenFromRailIds, setHiddenFromRailIds] = useState<Set<number>>(() => {
    if (typeof window === "undefined") return new Set();
    try {
      const raw = window.localStorage.getItem(HIDDEN_RAIL_STORAGE_KEY);
      if (!raw) return new Set();
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed)
        ? new Set(parsed.filter((id): id is number => typeof id === "number"))
        : new Set();
    } catch {
      return new Set();
    }
  });
  const [search, setSearch] = useState("");
  const [selectedItem, setSelectedItem] = useState<GarmentItem | null>(null);
  const [uploadProgress, setUploadProgress] = useState<{ done: number; total: number; label: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadItems = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams();
      if (slotFilter !== "all") params.set("slot", slotFilter);
      if (search.trim()) params.set("search", search.trim());

      const res = await fetch(`/api/items?${params.toString()}`);
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body?.error?.message || "Failed to load wardrobe");
      }
      const data: GarmentItem[] = await res.json();
      setItems(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load wardrobe");
    } finally {
      setLoading(false);
    }
  }, [slotFilter, search]);

  useEffect(() => {
    const timer = setTimeout(() => {
      loadItems();
    }, 150);
    return () => clearTimeout(timer);
  }, [loadItems]);

  const handleUploadFiles = async (fileList: FileList | File[]) => {
    const validFiles = Array.from(fileList).filter((f) =>
      /\.(jpe?g|png|webp)$/i.test(f.name)
    );
    if (validFiles.length === 0) return;

    const supabase = createClient();
    setError(null);
    setUploadProgress({ done: 0, total: validFiles.length, label: validFiles[0].name });

    let completed = 0;
    for (const file of validFiles) {
      setUploadProgress({ done: completed, total: validFiles.length, label: file.name });
      try {
        const ext = file.name.split(".").pop()?.toLowerCase() || "jpg";
        const storagePath = `${userId}/originals/${crypto.randomUUID()}.${ext}`;

        const { error: upErr } = await supabase.storage
          .from("wardrobe-images")
          .upload(storagePath, file, {
            contentType: file.type || "image/jpeg",
            upsert: false,
          });
        if (upErr) throw upErr;

        const { data: pub } = supabase.storage
          .from("wardrobe-images")
          .getPublicUrl(storagePath);

        const ingestRes = await fetch("/api/items/ingest", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            storagePath,
            originalUrl: pub.publicUrl,
            filename: file.name,
          }),
        });

        if (!ingestRes.ok) {
          const errBody = await ingestRes.json().catch(() => ({}));
          throw new Error(errBody?.error?.message || `Failed to ingest ${file.name}`);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : `Upload failed for ${file.name}`);
      }
      completed += 1;
    }

    setUploadProgress(null);
    await loadItems();
  };

  const handleClearWardrobe = async () => {
    if (!window.confirm("Clear your entire wardrobe? This deletes all garments and saved outfits.")) {
      return;
    }
    try {
      const res = await fetch("/api/items", { method: "DELETE" });
      if (!res.ok) throw new Error("Failed to clear wardrobe");
      await loadItems();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clear wardrobe");
    }
  };

  const handleDeleteItem = async (item: GarmentItem) => {
    const res = await fetch(`/api/items/${item.id}`, { method: "DELETE" });
    if (!res.ok) throw new Error("Failed to delete garment");
    setItems((prev) => prev.filter((i) => i.id !== item.id));
  };

  const handleUpdateItem = async (
    item: GarmentItem,
    updates: { name: string; slot: string }
  ) => {
    const res = await fetch(`/api/items/${item.id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...updates, needsReview: false }),
    });
    if (!res.ok) throw new Error("Failed to update garment");
    const updated: GarmentItem = await res.json();
    setItems((prev) => prev.map((i) => (i.id === updated.id ? updated : i)));
  };

  const handleToggleHideFromRail = (item: GarmentItem) => {
    setHiddenFromRailIds((prev) => {
      const next = new Set(prev);
      if (next.has(item.id)) next.delete(item.id);
      else next.add(item.id);
      try {
        window.localStorage.setItem(
          HIDDEN_RAIL_STORAGE_KEY,
          JSON.stringify(Array.from(next))
        );
      } catch {
        // Ignore storage write errors
      }
      return next;
    });
  };

  return (
    <div
      className={`h-full flex flex-col gap-4 p-5 sm:p-6 overflow-hidden transition-colors ${
        isDragging ? "ring-2 ring-inset ring-[var(--accent-color)]" : ""
      }`}
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragging(true);
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setIsDragging(false);
        if (e.dataTransfer.files?.length) {
          handleUploadFiles(e.dataTransfer.files);
        }
      }}
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-[22px] font-bold">Wardrobe Catalog</h2>
          <p className="text-xs" style={{ color: "var(--text-secondary)" }}>
            Digitized garments with AI segmentation and palette tags
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={handleClearWardrobe}
            className="px-3.5 py-2 text-xs font-medium rounded-md border border-rose-500/40 text-rose-500 hover:bg-rose-500/10 cursor-pointer"
          >
            🗑 Clear Wardrobe
          </button>

          <input
            ref={fileInputRef}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            multiple
            className="hidden"
            onChange={(e) => {
              if (e.target.files?.length) {
                handleUploadFiles(e.target.files);
                e.target.value = "";
              }
            }}
          />

          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={Boolean(uploadProgress)}
            className="btn-primary px-5 py-2.5 text-xs cursor-pointer"
          >
            + Add Garment(s)
          </button>
        </div>
      </div>

      {/* Upload Progress Banner */}
      {uploadProgress && (
        <div
          className="garment-card p-3.5 flex items-center gap-4"
          style={{ borderColor: "var(--accent-color)" }}
        >
          <div className="flex-1 space-y-1.5">
            <div className="flex justify-between text-xs font-semibold">
              <span>AI Segmenting & Tagging: {uploadProgress.label}</span>
              <span>
                {uploadProgress.done}/{uploadProgress.total}
              </span>
            </div>
            <div className="h-2 rounded-full overflow-hidden" style={{ backgroundColor: "var(--border-color)" }}>
              <div
                className="h-full rounded-full transition-all"
                style={{
                  width: `${Math.max(8, ((uploadProgress.done + 0.5) / uploadProgress.total) * 100)}%`,
                  backgroundColor: "var(--accent-color)",
                }}
              />
            </div>
          </div>
        </div>
      )}

      {/* Filter Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {FILTER_SLOTS.map((slot) => (
            <button
              key={slot}
              type="button"
              onClick={() => setSlotFilter(slot)}
              className={`chip px-3.5 py-1.5 cursor-pointer ${
                slotFilter === slot ? "active" : ""
              }`}
            >
              {SLOT_LABELS[slot] ?? slot}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2 w-full sm:w-auto">
          <div
            className="inline-flex rounded-[10px] p-0.5 border shrink-0"
            style={{
              backgroundColor: "var(--bg-card)",
              borderColor: "var(--border-color)",
            }}
            role="group"
            aria-label="Wardrobe view mode"
          >
            {(["hybrid", "grid"] as const).map((mode) => (
              <button
                key={mode}
                type="button"
                onClick={() => setViewMode(mode)}
                className="px-2.5 py-1 text-[11px] font-semibold rounded-[8px] capitalize transition-colors cursor-pointer"
                style={{
                  backgroundColor: viewMode === mode ? "var(--chip-active-bg)" : "transparent",
                  color: viewMode === mode ? "var(--chip-active-text)" : "var(--text-secondary)",
                }}
              >
                {mode}
              </button>
            ))}
          </div>

          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search garments..."
            className="w-full sm:w-56 rounded-[10px] px-3 py-1.5 text-xs border outline-none"
            style={{
              backgroundColor: "var(--bg-card)",
              borderColor: "var(--border-color)",
              color: "var(--text-primary)",
            }}
          />
        </div>
      </div>

      {error && (
        <p className="text-xs text-rose-500 font-medium">{error}</p>
      )}

      {/* Garment Cards Grid */}
      <div className="flex-1 overflow-y-auto pr-1 pb-6">
        {loading ? (
          <p className="text-xs py-12 text-center" style={{ color: "var(--text-muted)" }}>
            Loading wardrobe...
          </p>
        ) : items.length === 0 ? (
          <div className="py-16 text-center space-y-2">
            <p className="text-sm font-medium" style={{ color: "var(--text-secondary)" }}>
              No garments found.
            </p>
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>
              Click &quot;+ Add Garment(s)&quot; or drag and drop clothing photos anywhere here.
            </p>
          </div>
        ) : (() => {
          const showTopRail = viewMode === "hybrid" && slotFilter === "top";
          const topItems = showTopRail
            ? items.filter((item) => item.slot === "top" && !hiddenFromRailIds.has(item.id))
            : [];
          const gridItems = items.filter((item) => {
            if (showTopRail && item.slot === "top" && !hiddenFromRailIds.has(item.id)) {
              return false;
            }
            return true;
          });
          const railItems: RailGarment[] = topItems.map((item) => ({
            id: String(item.id),
            name: item.name,
            description: item.category.replace(/_/g, " "),
            image: item.cutoutImageUrl || item.originalImageUrl || undefined,
            color: item.dominantColors?.[0]?.hex,
            tag: item.needsReview ? "Review" : item.dominantColors?.[0]?.name,
          }));

          return (
            <div className="space-y-6">
              {showTopRail && topItems.length > 0 && (
                <div
                  className="rounded-2xl border overflow-hidden"
                  style={{
                    backgroundColor: "var(--bg-card)",
                    borderColor: "var(--border-color)",
                  }}
                >
                  <div className="flex items-center justify-between px-4 pt-3.5">
                    <span
                      className="text-[11px] font-semibold uppercase tracking-[0.16em]"
                      style={{ color: "var(--text-muted)" }}
                    >
                      Tops Rail · {topItems.length}
                    </span>
                    <span className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                      Brush, slide, or click to inspect
                    </span>
                  </div>
                  <ClothingRailHero
                    key={railItems.map((i) => i.id).join("-")}
                    items={railItems}
                    hanger="matte"
                    caption="Hover or slide a top to turn it forward"
                    className="bg-transparent"
                    onSelectItem={(_, index) => {
                      const chosen = topItems[index];
                      if (chosen) setSelectedItem(chosen);
                    }}
                  />
                </div>
              )}

              {gridItems.length > 0 && (
                <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 gap-4">
                  {gridItems.map((item) => {
                    const imgUrl = item.cutoutImageUrl || item.originalImageUrl;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => setSelectedItem(item)}
                        className="garment-card p-3 flex flex-col gap-2 text-left cursor-pointer"
                      >
                        <div className="w-full h-36 flex items-center justify-center overflow-hidden">
                          {imgUrl ? (
                            // eslint-disable-next-line @next/next/no-img-element
                            <img
                              src={imgUrl}
                              alt={item.name}
                              className="max-h-full max-w-full object-contain"
                            />
                          ) : (
                            <span className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                              No image
                            </span>
                          )}
                        </div>

                        <div className="space-y-1 w-full">
                          <p className="text-xs font-bold truncate" title={item.name}>
                            {item.name}
                          </p>

                          <div className="flex items-center justify-between gap-1">
                            <span className={`slot-badge slot-badge-${item.slot.toLowerCase()}`}>
                              {item.slot.replace("_", " ")}
                            </span>

                            <div className="flex items-center gap-1">
                              {(item.dominantColors || []).slice(0, 3).map((c, i) => (
                                <span
                                  key={i}
                                  className="w-2.5 h-2.5 rounded-full border border-black/15"
                                  style={{ backgroundColor: c.hex || "#888" }}
                                  title={c.name}
                                />
                              ))}
                            </div>
                          </div>

                          <div className="flex items-center justify-between">
                            <span className="text-[11px] capitalize truncate" style={{ color: "var(--text-muted)" }}>
                              {item.category.replace(/_/g, " ")}
                            </span>
                            {item.needsReview && (
                              <span
                                className="text-[10px] font-semibold shrink-0"
                                style={{ color: "var(--warning-color)" }}
                              >
                                ⚠ Review
                              </span>
                            )}
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          );
        })()}
      </div>

      {selectedItem && (
        <GarmentDetailModal
          item={selectedItem}
          onClose={() => setSelectedItem(null)}
          onDelete={handleDeleteItem}
          onUpdate={handleUpdateItem}
          onStyleInStudio={onStyleInStudio}
          isHiddenFromRail={hiddenFromRailIds.has(selectedItem.id)}
          onToggleHideFromRail={
            selectedItem.slot === "top" ? handleToggleHideFromRail : undefined
          }
        />
      )}
    </div>
  );
}
