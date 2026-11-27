import { NextRequest, NextResponse } from "next/server";
import { createServerSupabase } from "@/lib/supabase/server";
import { mapDbItem } from "@/lib/mappers";

export async function GET(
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

  const { data, error } = await supabase
    .from("items")
    .select("*")
    .eq("id", id)
    .eq("user_id", user.id)
    .single();

  if (error || !data) {
    return NextResponse.json({ error: { code: "NOT_FOUND", message: "Item not found" } }, { status: 404 });
  }

  return NextResponse.json(mapDbItem(data));
}

export async function PUT(
  request: NextRequest,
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

  const body = await request.json();
  const updates: Record<string, unknown> = {};
  if (typeof body.name === "string" && body.name.trim()) updates.name = body.name.trim();
  if (typeof body.category === "string" && body.category.trim()) updates.category = body.category.trim();
  if (typeof body.slot === "string" && body.slot.trim()) updates.slot = body.slot.trim();
  if (typeof body.needsReview === "boolean") updates.needs_review = body.needsReview;

  const { data, error } = await supabase
    .from("items")
    .update(updates)
    .eq("id", id)
    .eq("user_id", user.id)
    .select("*")
    .single();

  if (error || !data) {
    return NextResponse.json(
      { error: { code: "UPDATE_FAILED", message: error?.message || "Item not found" } },
      { status: error ? 500 : 404 }
    );
  }

  return NextResponse.json(mapDbItem(data));
}

export async function DELETE(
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

  const { data: existing } = await supabase
    .from("items")
    .select("original_image_path, cutout_image_path")
    .eq("id", id)
    .eq("user_id", user.id)
    .single();

  if (existing) {
    const paths = [existing.original_image_path, existing.cutout_image_path].filter(
      (p): p is string => Boolean(p)
    );
    if (paths.length > 0) {
      await supabase.storage.from("wardrobe-images").remove(paths);
    }
  }

  const { error } = await supabase
    .from("items")
    .delete()
    .eq("id", id)
    .eq("user_id", user.id);

  if (error) {
    return NextResponse.json({ error: { code: "DELETE_FAILED", message: error.message } }, { status: 500 });
  }

  return new NextResponse(null, { status: 204 });
}
