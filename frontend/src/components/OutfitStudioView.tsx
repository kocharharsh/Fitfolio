"use client";

import { useCallback, useEffect, useState } from "react";
import {
  GarmentItem,
  OCCASION_OPTIONS,
  OutfitData,
  STANDARD_SLOTS,
} from "@/types/fitfolio";
import { SlotGarmentPickerModal } from "./SlotGarmentPickerModal";

interface OutfitStudioViewProps {
  prelockItem: GarmentItem | null;
  onPrelockConsumed: () => void;
  onSavedToLookbook: () => void;
}

export function OutfitStudioView({
  prelockItem,
  onPrelockConsumed,
  onSavedToLookbook,
}: OutfitStudioViewProps) {
  const [slotItems, setSlotItems] = useState<Record<string, GarmentItem | null>>(() => {
    const init: Record<string, GarmentItem | null> = {};
    STANDARD_SLOTS.forEach((s) => (init[s] = null));
    return init;
  });
  const [lockedIds, setLockedIds] = useState<Set<number>>(new Set());
  const [currentOutfit, setCurrentOutfit] = useState<OutfitData | null>(null);
  const [pickerSlot, setPickerSlot] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [savingLook, setSavingLook] = useState(false);
  const [savedToast, setSavedToast] = useState(false);
  const [occasion, setOccasion] = useState<string>(OCCASION_OPTIONS[0]);
  const [notes, setNotes] = useState("");
  const [error, setError] = useState<string | null>(null);

  const applyOutfitResponse = useCallback((outfit: OutfitData) => {
    const nextSlots: Record<string, GarmentItem | null> = {};
    STANDARD_SLOTS.forEach((s) => (nextSlots[s] = null));
    for (const entry of outfit.items || []) {
      if (entry.item) {
        nextSlots[entry.slot || entry.item.slot] = entry.item;
      }
    }
    setSlotItems(nextSlots);
    setCurrentOutfit(outfit);
  }, []);

  const generateOutfit = useCallback(
    async (overrideLockedIds?: number[]) => {
      setLoading(true);
      setError(null);
      setSavedToast(false);
      try {
        const idsToLock = overrideLockedIds ?? Array.from(lockedIds);
        const res = await fetch("/api/outfits/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ lockedIds: idsToLock }),
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data?.error?.message || "Failed to generate outfit");
        }
        applyOutfitResponse(data);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to generate outfit");
      } finally {
        setLoading(false);
      }
    },
    [lockedIds, applyOutfitResponse]
  );

  // Handle "Style in Studio" from Wardrobe
  useEffect(() => {
    if (!prelockItem) return;
    const slotKey = prelockItem.slot || "top";
    const nextSlots: Record<string, GarmentItem | null> = {};
    STANDARD_SLOTS.forEach((s) => (nextSlots[s] = null));
    nextSlots[slotKey] = prelockItem;

    setSlotItems(nextSlots);
    setLockedIds(new Set([prelockItem.id]));
    onPrelockConsumed();
    generateOutfit([prelockItem.id]);
  }, [prelockItem, onPrelockConsumed, generateOutfit]);

  const scoreSelection = async (nextSlots: Record<string, GarmentItem | null>) => {
    const ids = Object.values(nextSlots)
      .filter((i): i is GarmentItem => Boolean(i))
      .map((i) => i.id);

    if (ids.length === 0) {
      setCurrentOutfit(null);
      return;
    }

    setLoading(true);
    setError(null);
    setSavedToast(false);
    try {
      const res = await fetch("/api/outfits/score", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ itemIds: ids }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data?.error?.message || "Failed to score outfit");
      }
      setCurrentOutfit(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to score outfit");
    } finally {
      setLoading(false);
    }
  };

  const handleSelectSlotItem = (slot: string, item: GarmentItem) => {
    const nextSlots = { ...slotItems, [slot]: item };
    setSlotItems(nextSlots);
    scoreSelection(nextSlots);
  };

  const handleClearSlot = (slot: string) => {
    const item = slotItems[slot];
    if (item) {
      setLockedIds((prev) => {
        const next = new Set(prev);
        next.delete(item.id);
        return next;
      });
    }
    const nextSlots = { ...slotItems, [slot]: null };
    setSlotItems(nextSlots);
    scoreSelection(nextSlots);
  };

  const toggleLock = (itemId: number) => {
    setLockedIds((prev) => {
      const next = new Set(prev);
      if (next.has(itemId)) next.delete(itemId);
      else next.add(itemId);
      return next;
    });
  };

  const handleClearAll = () => {
    const empty: Record<string, GarmentItem | null> = {};
    STANDARD_SLOTS.forEach((s) => (empty[s] = null));
    setSlotItems(empty);
    setLockedIds(new Set());
    setCurrentOutfit(null);
    setError(null);
  };

  const handleSaveLook = async () => {
    if (!currentOutfit) return;
    setSavingLook(true);
    setError(null);
    try {
      const res = await fetch("/api/lookbook", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          outfitId: currentOutfit.id,
          occasion,
          notes: notes.trim() || null,
          isFavorite: false,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data?.error?.message || "Failed to save look");
      setNotes("");
      setSavedToast(true);
      onSavedToLookbook();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save look");
    } finally {
      setSavingLook(false);
    }
  };

  const hasAnyItem = Object.values(slotItems).some(Boolean);
  const lockedCount = lockedIds.size;
  const scorePct = currentOutfit
    ? Math.round((currentOutfit.compatibilityScore ?? 0) * 100)
    : null;

  return (
    <div className="h-full flex flex-col gap-5 p-5 sm:p-6 overflow-y-auto">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-[22px] font-bold">Outfit Studio</h2>
          <p className="text-xs" style={{ color: "var(--text-secondary)" }}>
            Manual garment locking &amp; AI aesthetic matching
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            disabled={lockedCount === 0}
            onClick={() => setLockedIds(new Set())}
            className="btn-ghost px-3.5 py-2 text-xs cursor-pointer"
          >
            🔓 Unlock All
          </button>

          <button
            type="button"
            disabled={!hasAnyItem && lockedCount === 0}
            onClick={handleClearAll}
            className="btn-ghost px-3.5 py-2 text-xs cursor-pointer"
          >
            🗑 Clear All
          </button>

          <button
            type="button"
            disabled={loading}
            onClick={() => generateOutfit()}
            className="btn-primary px-5 py-2.5 text-xs cursor-pointer"
          >
            {loading
              ? "Matching..."
              : lockedCount === 0
              ? "✨ Generate Full Look"
              : `✨ Match Rest with AI (${lockedCount} locked)`}
          </button>
        </div>
      </div>

      {error && <p className="text-xs text-rose-500 font-medium">{error}</p>}

      {/* Main Content */}
      <div className="flex flex-col lg:flex-row gap-6 items-start">
        {/* Left: Mannequin Slot Strip */}
        <div className="dialog-surface flex-1 w-full p-4 min-h-[360px] flex items-center overflow-x-auto">
          <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-6 gap-3.5 w-full">
            {STANDARD_SLOTS.map((slot) => {
              const item = slotItems[slot];
              const isLocked = Boolean(item && lockedIds.has(item.id));
              const imgUrl = item?.cutoutImageUrl || item?.originalImageUrl;

              return (
                <div
                  key={slot}
                  className="garment-card p-2.5 flex flex-col items-center gap-2 min-h-[290px]"
                  style={
                    isLocked
                      ? { borderColor: "#E2A153", borderWidth: "2px" }
                      : undefined
                  }
                >
                  <div className="w-full flex items-center justify-between gap-1">
                    <span className={`slot-badge slot-badge-${slot.toLowerCase()}`}>
                      {slot.replace("_", " ")}
                    </span>
                    {item && (
                      <button
                        type="button"
                        onClick={() => toggleLock(item.id)}
                        title={isLocked ? "Unlock item" : "Lock item"}
                        className="text-xs px-1.5 py-0.5 rounded hover:bg-black/10 cursor-pointer"
                      >
                        {isLocked ? "🔒" : "🔓"}
                      </button>
                    )}
                  </div>

                  {item ? (
                    <>
                      <div className="flex-1 w-full flex items-center justify-center py-2">
                        {imgUrl && (
                          // eslint-disable-next-line @next/next/no-img-element
                          <img
                            src={imgUrl}
                            alt={item.name}
                            className="max-h-36 max-w-full object-contain"
                          />
                        )}
                      </div>
                      <p className="text-xs font-semibold truncate w-full text-center" title={item.name}>
                        {item.name}
                      </p>
                      <div className="flex items-center gap-1.5 w-full">
                        <button
                          type="button"
                          onClick={() => setPickerSlot(slot)}
                          className="btn-ghost flex-1 py-1 text-[11px] cursor-pointer"
                        >
                          Swap
                        </button>
                        <button
                          type="button"
                          onClick={() => handleClearSlot(slot)}
                          className="btn-ghost px-2 py-1 text-[11px] text-rose-500 cursor-pointer"
                          title="Remove from slot"
                        >
                          ✕
                        </button>
                      </div>
                    </>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setPickerSlot(slot)}
                      className="flex-1 w-full rounded-xl border border-dashed flex flex-col items-center justify-center gap-1.5 cursor-pointer hover:opacity-80"
                      style={{
                        borderColor: "var(--border-color)",
                        color: "var(--text-muted)",
                      }}
                    >
                      <span className="text-lg">+</span>
                      <span className="text-[11px] font-medium">Pick {slot.replace("_", " ")}</span>
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        {/* Right Panel: AI Scoring & Save to Lookbook */}
        <div className="w-full lg:w-80 shrink-0 flex flex-col gap-4">
          <div className="garment-card p-4 space-y-3">
            <h3 className="text-sm font-bold">AI Aesthetic Analysis</h3>
            <p className="text-lg font-bold">
              Compatibility: {scorePct !== null ? `${scorePct}%` : "--%"}
            </p>
            <div className="h-2 w-full rounded-full overflow-hidden" style={{ backgroundColor: "var(--border-color)" }}>
              <div
                className="h-full rounded-full transition-all"
                style={{
                  width: `${scorePct ?? 0}%`,
                  backgroundColor: "var(--accent-color)",
                }}
              />
            </div>

            <div className="space-y-1.5 pt-1">
              <p className="text-xs font-semibold" style={{ color: "var(--text-secondary)" }}>
                Key Factors:
              </p>
              {currentOutfit?.reasons?.length ? (
                <ul className="space-y-1 text-xs" style={{ color: "var(--text-secondary)" }}>
                  {currentOutfit.reasons.map((r, i) => (
                    <li key={i} className="flex gap-1.5">
                      <span>•</span>
                      <span>{r}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                  Pick items or click &apos;Generate&apos; to compute match.
                </p>
              )}
            </div>
          </div>

          <div className="garment-card p-4 space-y-3">
            <h3 className="text-sm font-bold">Save Look</h3>

            <select
              value={occasion}
              onChange={(e) => setOccasion(e.target.value)}
              className="w-full rounded-[10px] px-3 py-2 text-xs border outline-none"
              style={{
                backgroundColor: "var(--bg-card)",
                borderColor: "var(--border-color)",
                color: "var(--text-primary)",
              }}
            >
              {OCCASION_OPTIONS.map((occ) => (
                <option key={occ} value={occ}>
                  {occ}
                </option>
              ))}
            </select>

            <input
              type="text"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Optional notes (e.g. Presentation day fit)"
              className="w-full rounded-[10px] px-3 py-2 text-xs border outline-none"
              style={{
                backgroundColor: "var(--bg-card)",
                borderColor: "var(--border-color)",
                color: "var(--text-primary)",
              }}
            />

            <button
              type="button"
              disabled={!currentOutfit || savingLook}
              onClick={handleSaveLook}
              className="btn-ghost w-full py-2 text-xs font-semibold cursor-pointer"
            >
              {savingLook ? "Saving..." : "⭐ Save to Lookbook"}
            </button>

            {savedToast && (
              <p className="text-[11px] font-medium" style={{ color: "var(--accent-color)" }}>
                Saved to Lookbook!
              </p>
            )}
          </div>
        </div>
      </div>

      {pickerSlot && (
        <SlotGarmentPickerModal
          slot={pickerSlot}
          onSelect={(item) => handleSelectSlotItem(pickerSlot, item)}
          onClose={() => setPickerSlot(null)}
        />
      )}
    </div>
  );
}
