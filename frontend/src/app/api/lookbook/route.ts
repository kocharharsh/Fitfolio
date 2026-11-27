import { NextRequest, NextResponse } from "next/server";
import { createServerSupabase } from "@/lib/supabase/server";
import { mapDbLookbookEntry } from "@/lib/mappers";

export async function GET() {
  const supabase = await createServerSupabase();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (!user) {
    return NextResponse.json({ error: { code: "UNAUTHORIZED", message: "Please sign in" } }, { status: 401 });
  }

  const { data, error } = await supabase
    .from("lookbook_entries")
    .select("*, outfits(*, outfit_items(*, items(*)))")
    .eq("user_id", user.id)
    .order("created_at", { ascending: false });

  if (error) {
    return NextResponse.json({ error: { code: "DB_ERROR", message: error.message } }, { status: 500 });
  }

  return NextResponse.json((data || []).map(mapDbLookbookEntry));
}

export async function POST(request: NextRequest) {
  const supabase = await createServerSupabase();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (!user) {
    return NextResponse.json({ error: { code: "UNAUTHORIZED", message: "Please sign in" } }, { status: 401 });
  }

  const body = await request.json();
  if (!body?.outfitId) {
    return NextResponse.json(
      { error: { code: "BAD_REQUEST", message: "outfitId is required" } },
      { status: 400 }
    );
  }

  const { data: inserted, error: insErr } = await supabase
    .from("lookbook_entries")
    .insert({
      user_id: user.id,
      outfit_id: body.outfitId,
      notes: body.notes ?? null,
      occasion: body.occasion ?? "Casual",
      is_favorite: Boolean(body.isFavorite),
    })
    .select("*, outfits(*, outfit_items(*, items(*)))")
    .single();

  if (insErr || !inserted) {
    return NextResponse.json(
      { error: { code: "DB_ERROR", message: insErr?.message || "Failed to save lookbook entry" } },
      { status: 500 }
    );
  }

  return NextResponse.json(mapDbLookbookEntry(inserted), { status: 201 });
}
