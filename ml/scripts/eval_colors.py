"""Evaluation script comparing CIELAB extracted garment colors against styles.csv baseColour."""

from collections import Counter
import os
from pathlib import Path
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.colors import PALETTE_NAMES, dominant_colors

# Explicit mapping from styles.csv baseColour strings to the 16 palette color names.
# Unmapped values (e.g. Silver, Gold, Multi, Steel, Metallic) are skipped and counted.
BASE_COLOUR_TO_PALETTE: dict[str, str] = {
    # Direct 1-to-1 matches
    "Black": "black",
    "White": "white",
    "Blue": "blue",
    "Brown": "brown",
    "Grey": "grey",
    "Red": "red",
    "Green": "green",
    "Pink": "pink",
    "Navy Blue": "navy",
    "Purple": "purple",
    "Yellow": "yellow",
    "Beige": "beige",
    "Maroon": "maroon",
    "Orange": "orange",
    "Olive": "olive",
    "Teal": "teal",
    # Close variants and fashion synonyms
    "Off White": "white",
    "Cream": "beige",
    "Khaki": "beige",
    "Tan": "brown",
    "Coffee Brown": "brown",
    "Mushroom Brown": "brown",
    "Grey Melange": "grey",
    "Charcoal": "grey",
    "Burgundy": "maroon",
    "Mustard": "yellow",
    "Peach": "pink",
    "Rose": "pink",
    "Lavender": "purple",
    "Magenta": "purple",
    "Mauve": "purple",
    "Turquoise Blue": "teal",
    "Sea Green": "green",
    "Lime Green": "green",
    "Fluorescent Green": "green",
    "Rust": "brown",
}


def run_evaluation(
    splits_path: str = "data/splits.csv",
    styles_path: str = "data/FashionProductImagesSmall/styles.csv",
    images_dir: str = "data/FashionProductImagesSmall/images",
    output_report_path: str = "results/colors_report.md",
    sample_size: int = 2000,
    seed: int = 42,
) -> None:
    """Evaluate dominant color extraction against catalog baseColour on 2000 random samples."""
    print(f"Loading data from {splits_path} and {styles_path}...")
    splits_df = pd.read_csv(splits_path)
    styles_df = pd.read_csv(styles_path, on_bad_lines="skip")

    # Sample 2000 random rows from splits.csv using fixed seed
    sample_splits = splits_df.sample(n=sample_size, random_state=seed)
    sample_merged = sample_splits.merge(
        styles_df[["id", "productDisplayName", "articleType", "baseColour"]],
        on="id",
        how="left",
    )

    total_sampled = len(sample_merged)
    skipped_count = 0
    skipped_colors_counter: Counter[str] = Counter()

    evaluated_records: list[dict] = []
    per_color_stats: dict[str, dict[str, int]] = {
        name: {"samples": 0, "agreed": 0} for name in PALETTE_NAMES
    }
    disagreement_counter: Counter[tuple[str, str]] = Counter()

    print(f"Evaluating {total_sampled} sampled images...")
    for _, row in tqdm(sample_merged.iterrows(), total=total_sampled, desc="Evaluating colors"):
        raw_color = row["baseColour"]
        if pd.isna(raw_color) or raw_color not in BASE_COLOUR_TO_PALETTE:
            skipped_count += 1
            skipped_colors_counter[str(raw_color)] += 1
            continue

        target_palette_color = BASE_COLOUR_TO_PALETTE[raw_color]
        img_id = row["id"]
        img_path = os.path.join(images_dir, f"{img_id}.jpg")

        if not os.path.exists(img_path):
            skipped_count += 1
            skipped_colors_counter[f"Missing file {img_id}"] += 1
            continue

        with Image.open(img_path) as img:
            preds = dominant_colors(img)

        top1_name = preds[0]["name"] if preds else "none"
        is_agreed = top1_name == target_palette_color

        per_color_stats[target_palette_color]["samples"] += 1
        if is_agreed:
            per_color_stats[target_palette_color]["agreed"] += 1
        else:
            disagreement_counter[(target_palette_color, top1_name)] += 1

        evaluated_records.append(
            {
                "id": img_id,
                "productDisplayName": str(row["productDisplayName"]),
                "baseColour": raw_color,
                "target": target_palette_color,
                "predicted_top1": top1_name,
                "predictions": preds,
                "agreed": is_agreed,
            }
        )

    evaluated_count = len(evaluated_records)
    total_agreed = sum(s["agreed"] for s in per_color_stats.values())
    overall_agreement_rate = (total_agreed / evaluated_count * 100.0) if evaluated_count > 0 else 0.0

    # Top 10 most common disagreements
    top_10_disagreements = disagreement_counter.most_common(10)

    # 6 Sample images for demonstration
    sample_examples = evaluated_records[:6]

    # Build markdown report
    os.makedirs(os.path.dirname(output_report_path), exist_ok=True)
    report_lines = [
        "# Garment Color Extraction Evaluation Report",
        "",
        "> [!IMPORTANT]",
        "> **Note on Label Noise vs Accuracy**: Agreement with `baseColour` is **NOT** an accuracy metric.",
        "> The catalog `baseColour` labels in `styles.csv` are inherently noisy and subjective: they assign",
        "> only a single categorical tag per product even for multi-colored garments (e.g., footwear with thick white",
        "> soles and stripes, graphic tees, multi-toned prints), frequently conflate adjacent tones (e.g., denim labeled",
        "> as 'Blue' that is light washed grey/white, or dark burgundy labeled as 'Red'), and include items photographed",
        "> on human models where skin tones are prominent. Therefore, disagreement between extracted dominant colors and",
        "> the catalog tag often highlights label coarseness rather than failure of CIELAB K-means extraction.",
        "",
        "## 1. Summary Statistics",
        f"- **Total Samples Drawn**: {total_sampled}",
        f"- **Evaluated Images**: {evaluated_count}",
        f"- **Skipped Images**: {skipped_count} (unmapped colors: {dict(skipped_colors_counter)})",
        f"- **Overall Agreement**: {total_agreed} / {evaluated_count} (**{overall_agreement_rate:.2f}%**)",
        "",
        "## 2. Agreement Rate Per Colour",
        "| Palette Colour | Evaluated Samples | Agreed Count | Agreement Rate |",
        "| :--- | :--- | :--- | :--- |",
    ]

    for name in PALETTE_NAMES:
        st = per_color_stats[name]
        samples = st["samples"]
        agreed = st["agreed"]
        rate_str = f"{(agreed / samples * 100.0):.1f}%" if samples > 0 else "N/A (0 samples)"
        report_lines.append(f"| **{name}** | {samples} | {agreed} | {rate_str} |")

    report_lines.extend(
        [
            "",
            "## 3. Top 10 Most Common Disagreements",
            "| Rank | Catalog Target (`baseColour`) | Predicted Top-1 Colour | Count | Share of Disagreements |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )

    total_disagreements = sum(disagreement_counter.values())
    for rank, ((target, pred), count) in enumerate(top_10_disagreements, start=1):
        share_str = f"{(count / total_disagreements * 100.0):.1f}%" if total_disagreements > 0 else "0.0%"
        report_lines.append(f"| {rank} | `{target}` | `{pred}` | {count} | {share_str} |")

    report_lines.extend(
        [
            "",
            "## 4. Sample Predictions (First 6 Images)",
            "| Image ID | Product Name | Catalog Colour | Target Palette | Predicted Dominant Colours | Agreed |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )

    for ex in sample_examples:
        preds_fmt = ", ".join(f"{c['name']} ({c['share']*100:.1f}%)" for c in ex["predictions"])
        agreed_icon = "Yes" if ex["agreed"] else "No"
        report_lines.append(
            f"| `{ex['id']}` | {ex['productDisplayName']} | {ex['baseColour']} | `{ex['target']}` | {preds_fmt} | {agreed_icon} |"
        )

    with open(output_report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    print(f"\nReport written successfully to {output_report_path}\n")

    # Console output for acceptance display
    print("=" * 65)
    print("AGREEMENT TABLE PER COLOUR")
    print("=" * 65)
    print(f"{'Palette Colour':<16} | {'Samples':<10} | {'Agreed':<10} | {'Agreement Rate'}")
    print("-" * 65)
    for name in PALETTE_NAMES:
        st = per_color_stats[name]
        samples = st["samples"]
        agreed = st["agreed"]
        rate_str = f"{(agreed / samples * 100.0):.1f}%" if samples > 0 else "N/A"
        print(f"{name:<16} | {samples:<10} | {agreed:<10} | {rate_str}")
    print("-" * 65)
    print(f"{'OVERALL':<16} | {evaluated_count:<10} | {total_agreed:<10} | {overall_agreement_rate:.2f}%")
    print(f"Skipped count: {skipped_count}")
    print("=" * 65)

    print("\n" + "=" * 65)
    print("TOP 10 MOST COMMON DISAGREEMENTS")
    print("=" * 65)
    for rank, ((target, pred), count) in enumerate(top_10_disagreements, start=1):
        print(f"{rank:2d}. Expected '{target}' -> Predicted '{pred}': {count} occurrences")
    print("=" * 65)

    print("\n" + "=" * 65)
    print("6 SAMPLE IMAGES WITH PREDICTED COLOURS")
    print("=" * 65)
    for i, ex in enumerate(sample_examples, start=1):
        preds_str = ", ".join(f"{c['name']} ({c['hex']}, {c['share']*100:.1f}%)" for c in ex["predictions"])
        print(f"Sample {i} [ID {ex['id']}]:")
        print(f"  Product: {ex['productDisplayName']}")
        print(f"  Catalog baseColour: {ex['baseColour']} (Mapped target: '{ex['target']}')")
        print(f"  Predicted Colors: [{preds_str}]")
        print(f"  Agreement: {'YES' if ex['agreed'] else 'NO'}")
    print("=" * 65)


if __name__ == "__main__":
    run_evaluation()
