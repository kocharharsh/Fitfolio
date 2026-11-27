import { NextRequest, NextResponse } from "next/server";
import { createServerSupabase } from "@/lib/supabase/server";
import { callMlIngestUrl } from "@/lib/ml-client";
import { mapDbItem } from "@/lib/mappers";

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
    const storagePath: string | undefined = body.storagePath;
    const originalUrl: string | undefined = body.originalUrl;
    const customName: string | undefined = body.name;
    const filename: string | undefined = body.filename;

    if (!storagePath || !originalUrl) {
      return NextResponse.json(
        { error: { code: "BAD_REQUEST", message: "storagePath and originalUrl are required" } },
        { status: 400 }
      );
    }

    // Generate a short-lived signed URL so the ML service can fetch even if the bucket becomes private
    const { data: signed } = await supabase.storage
      .from("wardrobe-images")
      .createSignedUrl(storagePath, 120);

    const fetchUrl = signed?.signedUrl || originalUrl;
    const mlRes = await callMlIngestUrl({
      imageUrl: fetchUrl,
      filename: filename || customName,
      background: "transparent",
    });

    // Upload cutout PNG to Supabase Storage
    const cutoutBuffer = Buffer.from(mlRes.cutout_base64, "base64");
    const cutoutPath = `${user.id}/cutouts/${crypto.randomUUID()}.png`;

    const { error: uploadErr } = await supabase.storage
      .from("wardrobe-images")
      .upload(cutoutPath, cutoutBuffer, {
        contentType: "image/png",
        upsert: false,
      });

    if (uploadErr) {
      throw new Error(`Failed to store cutout image: ${uploadErr.message}`);
    }

    const { data: cutoutPublic } = supabase.storage
      .from("wardrobe-images")
      .getPublicUrl(cutoutPath);

    const autoLabel =
      mlRes.tag.label ||
      mlRes.tag.category.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
    const topColor = mlRes.tag.colors?.[0]?.name;
    const enrichedAutoName =
      topColor && !autoLabel.toLowerCase().includes(topColor.toLowerCase()) && autoLabel.split(" ").length <= 2
        ? `${topColor.replace(/\b\w/g, (c) => c.toUpperCase())} ${autoLabel}`
        : autoLabel;

    const fallbackName =
      (customName && customName.trim()) ? customName.trim() : enrichedAutoName;

    const { data: inserted, error: insertErr } = await supabase
      .from("items")
      .insert({
        user_id: user.id,
        name: fallbackName,
        category: mlRes.tag.category,
        label: mlRes.tag.label,
        slot: mlRes.tag.slot,
        confidence: mlRes.tag.confidence,
        needs_review: mlRes.tag.needs_review,
        top_k: mlRes.tag.top_k,
        dominant_colors: mlRes.tag.colors,
        original_image_path: storagePath,
        cutout_image_path: cutoutPath,
        original_image_url: originalUrl,
        cutout_image_url: cutoutPublic.publicUrl,
        embedding: JSON.stringify(mlRes.embed.embedding),
      })
      .select("*")
      .single();

    if (insertErr) {
      throw new Error(`Database insert failed: ${insertErr.message}`);
    }

    return NextResponse.json(mapDbItem(inserted), { status: 201 });
  } catch (err) {
    return NextResponse.json(
      {
        error: {
          code: "INGEST_FAILED",
          message: err instanceof Error ? err.message : "Failed to ingest garment",
        },
      },
      { status: 500 }
    );
  }
}
