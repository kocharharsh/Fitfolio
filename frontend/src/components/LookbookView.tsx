"use client";

import { useCallback, useEffect, useState } from "react";
import { LookbookItem } from "@/types/fitfolio";

interface LookbookViewProps {
  refreshKey: number;
}

export function LookbookView({ refreshKey }: LookbookViewProps) {
  const [entries, setEntries] = useState<LookbookItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [onlyFavorites, setOnlyFavorites] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadEntries = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/lookbook");
      if (!res.ok) throw new Error("Failed to load lookbook");
      const data: LookbookItem[] = await res.json();
      setEntries(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load lookbook");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadEntries();
  }, [loadEntries, refreshKey]);

  const handleToggleFavorite = async (id: number) => {
    const res = await fetch(`/api/lookbook/${id}/toggle-favorite`, {
      method: "PUT",
    });
    if (res.ok) {
      const updated: LookbookItem = await res.json();
      setEntries((prev) => prev.map((e) => (e.id === id ? updated : e)));
    }
  };

  const handleDelete = async (id: number) => {
    const res = await fetch(`/api/lookbook/${id}`, { method: "DELETE" });
    if (res.ok) {
      setEntries((prev) => prev.filter((e) => e.id !== id));
    }
  };

  const visibleEntries = onlyFavorites
    ? entries.filter((e) => e.isFavorite)
    : entries;

  return (
    <div className="h-full flex flex-col gap-5 p-5 sm:p-6 overflow-hidden">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-[22px] font-bold">Saved Lookbook</h2>
          <p className="text-xs" style={{ color: "var(--text-secondary)" }}>
            Your saved outfit inspirations, notes, and occasion logs
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={() => setOnlyFavorites((v) => !v)}
            className={`chip px-3.5 py-1.5 cursor-pointer ${onlyFavorites ? "active" : ""}`}
          >
            ⭐ Favorites Only
          </button>
          <button
            type="button"
            onClick={loadEntries}
            className="btn-ghost px-4 py-2 text-xs cursor-pointer"
          >
            ↻ Refresh
          </button>
        </div>
      </div>

      {error && <p className="text-xs text-rose-500 font-medium">{error}</p>}

      <div className="flex-1 overflow-y-auto pr-1 pb-6">
        {loading ? (
          <p className="text-xs py-12 text-center" style={{ color: "var(--text-muted)" }}>
            Loading saved lookbook...
          </p>
        ) : visibleEntries.length === 0 ? (
          <div className="py-16 text-center space-y-1.5">
            <p className="text-sm font-medium" style={{ color: "var(--text-secondary)" }}>
              No saved outfits in your lookbook yet.
            </p>
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>
              Visit the Outfit Studio to generate and save a combination.
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-5">
            {visibleEntries.map((entry) => {
              const scorePct = Math.round(
                (entry.outfit?.compatibilityScore ?? 0.85) * 100
              );

              return (
                <div key={entry.id} className="garment-card p-4 flex flex-col gap-3">
                  {/* Top Bar */}
                  <div className="flex items-center gap-2">
                    <span className="slot-badge slot-badge-accessory">
                      {entry.occasion || "Casual"}
                    </span>
                    <span className="ml-auto text-[11px] font-bold">
                      {scorePct}% Match
                    </span>
                    <button
                      type="button"
                      onClick={() => handleToggleFavorite(entry.id)}
                      className="btn-ghost px-2 py-0.5 text-xs cursor-pointer"
                      title="Toggle favorite"
                    >
                      {entry.isFavorite ? "⭐" : "☆"}
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDelete(entry.id)}
                      className="btn-ghost px-2 py-0.5 text-xs text-rose-500 cursor-pointer"
                      title="Remove from lookbook"
                    >
                      ✕
                    </button>
                  </div>

                  {/* Outfit Garments Strip */}
                  <div className="flex gap-2 overflow-x-auto py-1">
                    {(entry.outfit?.items || []).map((oi, idx) => {
                      const imgUrl =
                        oi.item?.cutoutImageUrl || oi.item?.originalImageUrl;
                      return (
                        <div
                          key={`${oi.item?.id}-${idx}`}
                          className="w-20 h-24 rounded-lg border shrink-0 flex flex-col items-center justify-center p-1.5"
                          style={{
                            backgroundColor: "var(--bg-app)",
                            borderColor: "var(--border-color)",
                          }}
                          title={oi.item?.name}
                        >
                          {imgUrl && (
                            // eslint-disable-next-line @next/next/no-img-element
                            <img
                              src={imgUrl}
                              alt={oi.item?.name || "Garment"}
                              className="max-h-16 max-w-full object-contain"
                            />
                          )}
                          <span
                            className="text-[9px] truncate w-full text-center mt-1"
                            style={{ color: "var(--text-muted)" }}
                          >
                            {oi.slot?.replace("_", " ")}
                          </span>
                        </div>
                      );
                    })}
                  </div>

                  {entry.notes && (
                    <p
                      className="text-xs italic border-t pt-2"
                      style={{
                        color: "var(--text-secondary)",
                        borderColor: "var(--border-color)",
                      }}
                    >
                      &ldquo;{entry.notes}&rdquo;
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
