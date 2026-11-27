import { NextRequest, NextResponse } from "next/server";
import { createServerSupabase } from "@/lib/supabase/server";
import { mapDbItem } from "@/lib/mappers";

export async function GET(request: NextRequest) {
  const supabase = await createServerSupabase();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (!user) {
    return NextResponse.json({ error: { code: "UNAUTHORIZED", message: "Please sign in" } }, { status: 401 });
  }

  const { searchParams } = new URL(request.url);
  const slot = searchParams.get("slot")?.trim().toLowerCase();
  const category = searchParams.get("category")?.trim().toLowerCase();
  const search = searchParams.get("search")?.trim().toLowerCase();

  let query = supabase
    .from("items")
    .select("*")
    .eq("user_id", user.id)
    .order("created_at", { ascending: false });

  if (slot && slot !== "all") {
    query = query.eq("slot", slot);
  }
  if (category) {
    query = query.eq("category", category);
  }

  const { data, error } = await query;
  if (error) {
    return NextResponse.json({ error: { code: "DB_ERROR", message: error.message } }, { status: 500 });
  }

  let items = (data || []).map(mapDbItem);
  if (search) {
    items = items.filter(
      (item) =>
        item.name.toLowerCase().includes(search) ||
        item.category.toLowerCase().includes(search) ||
        item.slot.toLowerCase().includes(search)
    );
  }

  return NextResponse.json(items);
}

export async function DELETE() {
  const supabase = await createServerSupabase();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (!user) {
    return NextResponse.json({ error: { code: "UNAUTHORIZED", message: "Please sign in" } }, { status: 401 });
  }

  const { data: existing } = await supabase
    .from("items")
    .select("original_image_path, cutout_image_path")
    .eq("user_id", user.id);

  const paths = (existing || [])
    .flatMap((row) => [row.original_image_path, row.cutout_image_path])
    .filter((p): p is string => Boolean(p));

  if (paths.length > 0) {
    await supabase.storage.from("wardrobe-images").remove(paths);
  }

  const { error } = await supabase.from("items").delete().eq("user_id", user.id);
  if (error) {
    return NextResponse.json({ error: { code: "DB_ERROR", message: error.message } }, { status: 500 });
  }

  return new NextResponse(null, { status: 204 });
}
