import { NextRequest, NextResponse } from "next/server";
import { createServerSupabase } from "@/lib/supabase/server";
import { mapDbLookbookEntry } from "@/lib/mappers";

export async function PUT(
  _request: NextRequest,
  context: { params: Promise<{ id: string }> }
) {
  const { id } = await context.params;
  const supabase = await createServerSupabase();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (!user) {
    return NextResponse.json({ error: { code: "UNAUTHORIZED", message: "Please sign in" } }, { status: 401 });
  }

  const { data: existing, error: fetchErr } = await supabase
    .from("lookbook_entries")
    .select("is_favorite")
    .eq("id", id)
    .eq("user_id", user.id)
    .single();

  if (fetchErr || !existing) {
    return NextResponse.json({ error: { code: "NOT_FOUND", message: "Lookbook entry not found" } }, { status: 404 });
  }

  const { data: updated, error: updErr } = await supabase
    .from("lookbook_entries")
    .update({ is_favorite: !existing.is_favorite })
    .eq("id", id)
    .eq("user_id", user.id)
    .select("*, outfits(*, outfit_items(*, items(*)))")
    .single();

  if (updErr || !updated) {
    return NextResponse.json({ error: { code: "DB_ERROR", message: updErr?.message } }, { status: 500 });
  }

  return NextResponse.json(mapDbLookbookEntry(updated));
}
