"use client";

import { useState } from "react";
import { GarmentItem, STANDARD_SLOTS } from "@/types/fitfolio";

interface GarmentDetailModalProps {
  item: GarmentItem;
  onClose: () => void;
  onDelete: (item: GarmentItem) => Promise<void>;
  onUpdate: (item: GarmentItem, updates: { name: string; slot: string }) => Promise<void>;
  onStyleInStudio: (item: GarmentItem) => void;
  isHiddenFromRail?: boolean;
  onToggleHideFromRail?: (item: GarmentItem) => void;
}

export function GarmentDetailModal({
  item,
  onClose,
  onDelete,
  onUpdate,
  onStyleInStudio,
  isHiddenFromRail = false,
  onToggleHideFromRail,
}: GarmentDetailModalProps) {
  const [name, setName] = useState(item.name);
  const [slot, setSlot] = useState(item.slot);
  const [saving, setSaving] = useState(false);
  const [deleting, setDeleting] = useState(false);

  const imgUrl = item.cutoutImageUrl || item.originalImageUrl;
  const confPct = Math.round((item.confidence ?? 0.85) * 100);
  const isDirty = name.trim() !== item.name || slot !== item.slot;

  const handleSave = async () => {
    if (!name.trim()) return;
    setSaving(true);
    try {
      await onUpdate(item, { name: name.trim(), slot });
      onClose();
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async () => {
    if (!window.confirm(`Delete "${item.name}" from your wardrobe?`)) return;
    setDeleting(true);
    try {
      await onDelete(item);
      onClose();
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        className="dialog-surface w-full max-w-2xl p-6"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex flex-col sm:flex-row gap-6">
          {/* Left: Large Cutout Image */}
          <div
            className="w-full sm:w-56 h-64 rounded-xl flex items-center justify-center p-3 shrink-0 border"
            style={{
              backgroundColor: "var(--bg-app)",
              borderColor: "var(--border-color)",
            }}
          >
            {imgUrl ? (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={imgUrl}
                alt={item.name}
                className="max-h-full max-w-full object-contain"
              />
            ) : (
              <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                No image
              </span>
            )}
          </div>

          {/* Right: Metadata Details */}
          <div className="flex-1 flex flex-col gap-3.5 min-w-0">
            <div className="flex items-start justify-between gap-2">
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                className="text-lg font-extrabold bg-transparent border-b border-transparent focus:border-current outline-none w-full"
                style={{ color: "var(--text-primary)" }}
              />
              <button
                type="button"
                onClick={onClose}
                className="btn-ghost px-2.5 py-1 text-xs cursor-pointer shrink-0"
              >
                ✕
              </button>
            </div>

            {/* Slot & Category badges */}
            <div className="flex flex-wrap items-center gap-2">
              <select
                value={slot}
                onChange={(e) => setSlot(e.target.value)}
                className={`slot-badge slot-badge-${slot.toLowerCase()} cursor-pointer outline-none`}
              >
                {STANDARD_SLOTS.map((s) => (
                  <option key={s} value={s} className="bg-white text-black">
                    {s.replace("_", " ").toUpperCase()}
                  </option>
                ))}
              </select>

              <span className="text-xs capitalize" style={{ color: "var(--text-secondary)" }}>
                {item.category?.replace(/_/g, " ")}
              </span>

              {item.needsReview && (
                <span
                  className="text-[11px] font-semibold"
                  style={{ color: "var(--warning-color)" }}
                >
                  ⚠ Needs review
                </span>
              )}
            </div>

            {/* AI Confidence Meter */}
            <div className="space-y-1">
              <div className="flex justify-between text-[11px] font-semibold" style={{ color: "var(--text-secondary)" }}>
                <span>AI Classification Confidence</span>
                <span>{confPct}%</span>
              </div>
              <div className="h-2 w-full rounded-full overflow-hidden" style={{ backgroundColor: "var(--border-color)" }}>
                <div
                  className="h-full rounded-full transition-all"
                  style={{
                    width: `${confPct}%`,
                    backgroundColor: "var(--accent-color)",
                  }}
                />
              </div>
            </div>

            {/* Dominant Color Palette */}
            <div className="space-y-1.5">
              <p className="text-[11px] font-bold" style={{ color: "var(--text-secondary)" }}>
                Dominant Color Palette:
              </p>
              <div className="flex flex-wrap gap-2">
                {(item.dominantColors || []).map((c, idx) => (
                  <span
                    key={`${c.name}-${idx}`}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px]"
                    style={{ backgroundColor: "var(--border-color)" }}
                  >
                    <span
                      className="w-2.5 h-2.5 rounded-full inline-block border border-black/10"
                      style={{ backgroundColor: c.hex || "#888" }}
                    />
                    <span>
                      {c.name} ({Math.round((c.share ?? 0) * 100)}%)
                    </span>
                  </span>
                ))}
              </div>
            </div>

            {/* Actions */}
            <div className="mt-auto pt-3 flex flex-wrap items-center gap-2.5">
              <button
                type="button"
                onClick={() => {
                  onClose();
                  onStyleInStudio(item);
                }}
                className="btn-primary px-4 py-2 text-xs cursor-pointer"
              >
                ✨ Style in Studio
              </button>

              {onToggleHideFromRail && (
                <button
                  type="button"
                  onClick={() => onToggleHideFromRail(item)}
                  className="btn-ghost px-3 py-2 text-xs cursor-pointer"
                >
                  {isHiddenFromRail ? "Show on Rail" : "Hide from Rail"}
                </button>
              )}

              {isDirty && (
                <button
                  type="button"
                  disabled={saving}
                  onClick={handleSave}
                  className="btn-ghost px-3 py-2 text-xs cursor-pointer font-semibold"
                >
                  {saving ? "Saving..." : "Save Changes"}
                </button>
              )}

              <button
                type="button"
                disabled={deleting}
                onClick={handleDelete}
                className="btn-ghost ml-auto px-3 py-2 text-xs cursor-pointer text-rose-500 border-rose-500/50 hover:bg-rose-500/10"
              >
                {deleting ? "Deleting..." : "🗑 Delete Garment"}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
