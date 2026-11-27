import { NextRequest, NextResponse } from "next/server";
import { createServerSupabase } from "@/lib/supabase/server";
import { callMlRandomOutfit } from "@/lib/ml-client";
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
    const body = await request.json().catch(() => ({}));
    const lockedIds: number[] = Array.isArray(body?.lockedIds) ? body.lockedIds : [];
    const constraints: Record<string, string> = body?.constraints ?? {};
    const seed: number | undefined = typeof body?.seed === "number" ? body.seed : undefined;

    const { data: rows, error: dbErr } = await supabase
      .from("items")
      .select("*")
      .eq("user_id", user.id);

    if (dbErr) {
      throw new Error(dbErr.message);
    }
    if (!rows || rows.length === 0) {
      return NextResponse.json(
        { error: { code: "EMPTY_WARDROBE", message: "Add some garments to your wardrobe first" } },
        { status: 400 }
      );
    }

    const mlItems = rows.map((r) => ({
      id: r.id as number,
      category: String(r.category || "clothing"),
      slot: String(r.slot || "top"),
      embedding: parseEmbedding(r.embedding),
      colors: Array.isArray(r.dominant_colors)
        ? (r.dominant_colors as ColorInfo[]).map((c) => c.name)
        : [],
    }));

    const mlRes = await callMlRandomOutfit({
      items: mlItems,
      locked_item_ids: lockedIds,
      num_outfits: 1,
      constraints,
      seed,
    });

    const generated = mlRes.outfits?.[0];
    if (!generated || !generated.item_ids?.length) {
      return NextResponse.json(
        { error: { code: "NO_OUTFIT", message: "Could not generate an outfit from current wardrobe items" } },
        { status: 400 }
      );
    }

    // Save outfit
    const { data: outfitRow, error: outfitErr } = await supabase
      .from("outfits")
      .insert({
        user_id: user.id,
        compatibility_score: generated.score ?? generated.compatibility_score ?? 0,
        reasons: generated.reasons ?? [],
      })
      .select("*")
      .single();

    if (outfitErr || !outfitRow) {
      throw new Error(outfitErr?.message || "Failed to save generated outfit");
    }

    const itemById = new Map(rows.map((r) => [r.id as number, r]));
    const outfitItemsPayload = generated.item_ids.map((itemId, idx) => {
      const item = itemById.get(itemId);
      return {
        outfit_id: outfitRow.id,
        item_id: itemId,
        slot: String(item?.slot || "top"),
        position: idx,
      };
    });

    const { error: joinErr } = await supabase.from("outfit_items").insert(outfitItemsPayload);
    if (joinErr) {
      throw new Error(joinErr.message);
    }

    const { data: fullOutfit, error: fetchErr } = await supabase
      .from("outfits")
      .select("*, outfit_items(*, items(*))")
      .eq("id", outfitRow.id)
      .single();

    if (fetchErr || !fullOutfit) {
      throw new Error(fetchErr?.message || "Failed to fetch created outfit");
    }

    return NextResponse.json(mapDbOutfit(fullOutfit), { status: 201 });
  } catch (err) {
    return NextResponse.json(
      {
        error: {
          code: "GENERATE_FAILED",
          message: err instanceof Error ? err.message : "Failed to generate outfit",
        },
      },
      { status: 500 }
    );
  }
}
