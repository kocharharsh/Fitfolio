import { NextRequest, NextResponse } from "next/server";
import { createServerSupabase } from "@/lib/supabase/server";
import { callMlScoreOutfits } from "@/lib/ml-client";
import { mapDbOutfit, parseEmbedding } from "@/lib/mappers";
import type { ColorInfo } from "@/types/fitfolio";

export async function POST(request: NextRequest) {
  const supabase = await createServerSupabase();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (!user) {
    return NextResponse.json({ error: { code: "UNAUTHORIZED", message: "Please sign in" } }, { status: 401 });
  }

  try {
    const body = await request.json();
    const itemIds: number[] = Array.isArray(body?.itemIds) ? body.itemIds : [];

    if (itemIds.length === 0) {
      return NextResponse.json(
        { error: { code: "BAD_REQUEST", message: "Must provide itemIds to score an outfit" } },
        { status: 400 }
      );
    }

    const { data: rows, error: dbErr } = await supabase
      .from("items")
      .select("*")
      .eq("user_id", user.id)
      .in("id", itemIds);

    if (dbErr) throw new Error(dbErr.message);
    if (!rows || rows.length === 0) {
      return NextResponse.json(
        { error: { code: "NOT_FOUND", message: "Selected items not found" } },
        { status: 404 }
      );
    }

    const mlItems = rows.map((r) => ({
      id: r.id as number,
      slot: String(r.slot || "top"),
      embedding: parseEmbedding(r.embedding),
      colors: Array.isArray(r.dominant_colors)
        ? (r.dominant_colors as ColorInfo[]).map((c) => c.name)
        : [],
    }));

    const mlRes = await callMlScoreOutfits(mlItems, [itemIds]);
    const score = mlRes.scores?.[0] ?? 0.5;
    const reasons = mlRes.reasons?.[0] ?? [];

    const { data: outfitRow, error: outfitErr } = await supabase
      .from("outfits")
      .insert({
        user_id: user.id,
        compatibility_score: score,
        reasons,
      })
      .select("*")
      .single();

    if (outfitErr || !outfitRow) {
      throw new Error(outfitErr?.message || "Failed to save scored outfit");
    }

    const itemById = new Map(rows.map((r) => [r.id as number, r]));
    const outfitItemsPayload = itemIds
      .filter((id) => itemById.has(id))
      .map((itemId, idx) => ({
        outfit_id: outfitRow.id,
        item_id: itemId,
        slot: String(itemById.get(itemId)?.slot || "top"),
        position: idx,
      }));

    const { error: joinErr } = await supabase.from("outfit_items").insert(outfitItemsPayload);
    if (joinErr) throw new Error(joinErr.message);

    const { data: fullOutfit, error: fetchErr } = await supabase
      .from("outfits")
      .select("*, outfit_items(*, items(*))")
      .eq("id", outfitRow.id)
      .single();

    if (fetchErr || !fullOutfit) {
      throw new Error(fetchErr?.message || "Failed to fetch scored outfit");
    }

    return NextResponse.json(mapDbOutfit(fullOutfit), { status: 201 });
  } catch (err) {
    return NextResponse.json(
      {
        error: {
          code: "SCORE_FAILED",
          message: err instanceof Error ? err.message : "Failed to score outfit",
        },
      },
      { status: 500 }
    );
  }
}
