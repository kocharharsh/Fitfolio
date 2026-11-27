"""Acceptance script: test background removal on garments pasted onto busy synthetic noise."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image

from src.background import RembgRemover, composite_on_white
from src.data import resolve_data_dir


def generate_busy_background(width: int, height: int, seed: int = 42) -> Image.Image:
    """Generate a busy synthetic background with colorful high-frequency noise and patterns."""
    rng = np.random.RandomState(seed)
    # Generate random colored noise
    noise = rng.randint(0, 256, (height, width, 3), dtype=np.uint8)
    bg = Image.fromarray(noise, mode="RGB")
    return bg


def isolate_garment(img: Image.Image, remover: RembgRemover) -> Image.Image:
    """Isolate garment from clean studio image to get an RGBA cutout."""
    return remover.remove(img)


def create_noisy_input(garment_rgba: Image.Image, seed: int = 42) -> Image.Image:
    """Paste RGBA garment cutout onto a busy synthetic colored noise background."""
    w, h = garment_rgba.size
    bg = generate_busy_background(w, h, seed=seed)
    # Paste garment using its alpha channel as mask
    bg.paste(garment_rgba, (0, 0), garment_rgba)
    return bg


def compute_alpha_coverage(rgba_img: Image.Image) -> tuple[int, int, float]:
    """Compute (non_transparent_pixels, total_pixels, percentage_coverage)."""
    alpha = np.array(rgba_img.split()[-1])
    total = alpha.size
    non_transparent = int(np.count_nonzero(alpha > 0))
    coverage_pct = float(non_transparent / total * 100.0)
    return non_transparent, total, coverage_pct


def run_acceptance() -> dict:
    data_dir = resolve_data_dir()
    images_dir = data_dir / "images"
    styles_csv = data_dir / "styles.csv"

    output_dir = Path("results/bg_samples")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Pick 3 target image IDs representing diverse wardrobe garments
    # 15970: Shirts, 39386: Jeans, 53759: Tshirts
    target_ids = [15970, 39386, 53759]

    # Verify or fallback
    selected_files = []
    for tid in target_ids:
        img_path = images_dir / f"{tid}.jpg"
        if img_path.exists():
            selected_files.append((tid, img_path))
        else:
            # Fallback to any available images
            cand = next(images_dir.glob("*.jpg"))
            selected_files.append((int(cand.stem), cand))

    print(f"Dataset images directory: {images_dir}")
    print(f"Output directory: {output_dir.resolve()}")

    # Initialize RembgRemover with default model (isnet-general-use)
    print("Initializing RembgRemover (isnet-general-use)...")
    remover = RembgRemover(model_name="isnet-general-use")

    results = []

    for idx, (img_id, img_path) in enumerate(selected_files, start=1):
        print(f"\n--- Sample {idx}: Image ID {img_id} ({img_path.name}) ---")
        orig_img = Image.open(img_path).convert("RGB")
        w, h = orig_img.size
        print(f"Original size: {w}x{h}")

        # Step A: Get clean garment cutout from studio background
        clean_cutout = isolate_garment(orig_img, remover)

        # Step B: Paste onto busy synthetic noise background
        seed = 100 + idx * 37
        noisy_input = create_noisy_input(clean_cutout, seed=seed)
        input_filename = f"sample_{idx}_id_{img_id}_input_noisy.png"
        input_path = output_dir / input_filename
        noisy_input.save(input_path, format="PNG")
        print(f"Saved noisy synthetic input: {input_path}")

        # Step C: Run real remover on the noisy input image and time it
        start_time = time.perf_counter()
        output_rgba = remover.remove(noisy_input)
        elapsed_sec = time.perf_counter() - start_time
        print(f"Inference elapsed time: {elapsed_sec:.4f} seconds")

        # Step D: Save output pairs (transparent PNG and composite on white)
        output_trans_filename = f"sample_{idx}_id_{img_id}_output_cutout.png"
        output_trans_path = output_dir / output_trans_filename
        output_rgba.save(output_trans_path, format="PNG")

        output_white = composite_on_white(output_rgba)
        output_white_filename = f"sample_{idx}_id_{img_id}_output_white.png"
        output_white_path = output_dir / output_white_filename
        output_white.save(output_white_path, format="PNG")
        print(f"Saved transparent cutout: {output_trans_path}")
        print(f"Saved white composite: {output_white_path}")

        # Step E: Compute alpha coverage
        non_transparent, total, coverage_pct = compute_alpha_coverage(output_rgba)
        print(f"Alpha coverage: {non_transparent}/{total} pixels ({coverage_pct:.2f}%)")

        results.append({
            "sample_index": idx,
            "image_id": img_id,
            "filename": img_path.name,
            "dimensions": f"{w}x{h}",
            "elapsed_seconds": round(elapsed_sec, 4),
            "non_transparent_pixels": non_transparent,
            "total_pixels": total,
            "alpha_coverage_pct": round(coverage_pct, 2),
            "input_noisy_file": input_filename,
            "output_cutout_file": output_trans_filename,
            "output_white_file": output_white_filename,
        })

    # Save metrics JSON
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Write report Markdown
    report_path = output_dir / "report.md"
    report_lines = [
        "# Background Removal Acceptance Report",
        "",
        "## Configuration",
        "- **Model**: `isnet-general-use` (selectable via `FITFOLIO_BG_MODEL`)",
        "- **Backend Engine**: `rembg` (ONNX Runtime, CPU provider)",
        f"- **Timestamp**: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Performance & Alpha Coverage Results",
        "",
        "| Sample | Image ID | Dimensions | Elapsed Time (s) | Non-transparent Pixels | Total Pixels | Alpha Coverage |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        report_lines.append(
            f"| {r['sample_index']} | {r['image_id']} | {r['dimensions']} | {r['elapsed_seconds']}s | "
            f"{r['non_transparent_pixels']} | {r['total_pixels']} | **{r['alpha_coverage_pct']}%** |"
        )

    avg_time = sum(r["elapsed_seconds"] for r in results) / len(results)
    avg_cov = sum(r["alpha_coverage_pct"] for r in results) / len(results)

    report_lines.extend([
        "",
        f"- **Average Processing Time**: {avg_time:.4f} seconds per image",
        f"- **Average Alpha Coverage**: {avg_cov:.2f}%",
        "",
        "## Important Evaluation Note",
        "> [!IMPORTANT]",
        "> The classifier was trained only on clean studio images, so the cutout-on-white step in the upload flow is untested on real phone photos.",
        "",
        "## Generated Sample Artifacts",
        "The following input/output image pairs were generated and saved in `results/bg_samples/`:",
    ])

    for r in results:
        report_lines.append(
            f"- **Sample {r['sample_index']} (ID {r['image_id']})**:\n"
            f"  - Noisy Synthetic Input: `{r['input_noisy_file']}`\n"
            f"  - Isolated Transparent Cutout: `{r['output_cutout_file']}`\n"
            f"  - Cutout Composited on White: `{r['output_white_file']}`"
        )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    print(f"\nReport generated at {report_path}")
    print("\n" + "=" * 60)
    print("ACCEPTANCE SUMMARY:")
    for r in results:
        print(f"Sample {r['sample_index']} (ID {r['image_id']}): {r['alpha_coverage_pct']}% alpha coverage, {r['elapsed_seconds']}s")
    print(f"Average seconds per image: {avg_time:.4f}s")
    print("Note: The classifier was trained only on clean studio images, so the cutout-on-white step in the upload flow is untested on real phone photos.")
    print("=" * 60)

    return results


if __name__ == "__main__":
    run_acceptance()
