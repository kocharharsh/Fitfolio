import { NextResponse } from "next/server";
import { callMlHealth } from "@/lib/ml-client";

export async function GET() {
  try {
    const ml = await callMlHealth();
    return NextResponse.json({ status: "ok", ml });
  } catch (err) {
    return NextResponse.json(
      {
        status: "degraded",
        error: err instanceof Error ? err.message : "ML service unreachable",
      },
      { status: 503 }
    );
  }
}
