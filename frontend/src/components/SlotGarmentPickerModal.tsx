"use client";

import { useEffect, useState } from "react";
import { GarmentItem } from "@/types/fitfolio";

interface SlotGarmentPickerModalProps {
  slot: string;
  onSelect: (item: GarmentItem) => void;
  onClose: () => void;
}

export function SlotGarmentPickerModal({
  slot,
  onSelect,
  onClose,
}: SlotGarmentPickerModalProps) {
  const [items, setItems] = useState<GarmentItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState("");

  useEffect(() => {
    let cancelled = false;
    (async () => {
      setLoading(true);
      try {
        const res = await fetch(`/api/items?slot=${encodeURIComponent(slot)}`);
        if (!res.ok) throw new Error("Failed to load garments");
        const data: GarmentItem[] = await res.json();
        if (!cancelled) setItems(data);
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [slot]);

  const filtered = items.filter((item) => {
    if (!search.trim()) return true;
    const q = search.toLowerCase();
    return (
      item.name.toLowerCase().includes(q) ||
      item.category.toLowerCase().includes(q)
    );
  });

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        className="dialog-surface w-full max-w-2xl max-h-[80vh] flex flex-col p-6 gap-4"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-bold capitalize">
              Pick {slot.replace("_", " ")} Garment
            </h3>
            <p className="text-xs" style={{ color: "var(--text-secondary)" }}>
              Select an item from your wardrobe for this slot
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="btn-ghost px-2.5 py-1 text-xs cursor-pointer"
          >
            ✕
          </button>
        </div>

        <input
          type="text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search this slot..."
          className="w-full rounded-[10px] px-3 py-2 text-sm border outline-none"
          style={{
            backgroundColor: "var(--bg-app)",
            borderColor: "var(--border-color)",
            color: "var(--text-primary)",
          }}
        />

        <div className="flex-1 overflow-y-auto pr-1">
          {loading ? (
            <p className="text-xs py-8 text-center" style={{ color: "var(--text-muted)" }}>
              Loading {slot.replace("_", " ")} items...
            </p>
          ) : filtered.length === 0 ? (
            <p className="text-xs py-8 text-center" style={{ color: "var(--text-muted)" }}>
              No garments found in this slot.
            </p>
          ) : (
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
              {filtered.map((item) => {
                const imgUrl = item.cutoutImageUrl || item.originalImageUrl;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      onSelect(item);
                      onClose();
                    }}
                    className="garment-card p-3 flex flex-col items-center gap-2 text-left cursor-pointer"
                  >
                    <div className="w-full h-28 flex items-center justify-center">
                      {imgUrl && (
                        // eslint-disable-next-line @next/next/no-img-element
                        <img
                          src={imgUrl}
                          alt={item.name}
                          className="max-h-full max-w-full object-contain"
                        />
                      )}
                    </div>
                    <p className="text-xs font-semibold truncate w-full text-center">
                      {item.name}
                    </p>
                    <span className="text-[10px] capitalize" style={{ color: "var(--text-muted)" }}>
                      {item.category.replace(/_/g, " ")}
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
