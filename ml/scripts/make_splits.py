"""Generate stratified train/val/test splits and data summary report for category classifier."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

from src.categories import get_categories
from src.data import (
    apply_label_map,
    get_dropped_article_types,
    load_styles,
    make_splits,
    resolve_data_dir,
)


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Build stratified train/val/test splits for the category classifier."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to Fashion Product Images dataset directory containing styles.csv and images/",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output path for splits.csv (default: data/splits.csv or ml/data/splits.csv)",
    )
    parser.add_argument(
        "--summary-out",
        type=str,
        default=None,
        help="Output path for data_summary.md (default: results/data_summary.md)",
    )
    parser.add_argument(
        "--min-per-class",
        type=int,
        default=200,
        help="Minimum samples required to keep a category (default: 200)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified splitting (default: 42)",
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=0.1,
        help="Validation split fraction (default: 0.1)",
    )
    parser.add_argument(
        "--test-frac",
        type=float,
        default=0.1,
        help="Test split fraction (default: 0.1)",
    )
    return parser.parse_args(args)


def resolve_output_path(out_arg: str | None, default_filename: str, default_folder: str) -> Path:
    """Resolve an output path, taking into account current working directory."""
    if out_arg is not None:
        p = Path(out_arg)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    if Path(default_folder).exists():
        p = Path(default_folder) / default_filename
    else:
        p = Path("ml") / default_folder / default_filename

    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def build_summary_markdown(
    splits_df: pd.DataFrame,
    dropped_articles: pd.Series,
    dropped_classes: dict[str, int],
    total_raw: int,
    dropped_missing_images: int,
) -> str:
    """Build the markdown content for results/data_summary.md."""
    # Compute counts per category and per split
    splits_pivot = (
        pd.crosstab(
            index=[splits_df["category"], splits_df["slot"]],
            columns=splits_df["split"],
        )
        .reindex(columns=["train", "val", "test"], fill_value=0)
    )
    splits_pivot["total"] = splits_pivot["train"] + splits_pivot["val"] + splits_pivot["test"]
    splits_pivot = splits_pivot.sort_values(by="total", ascending=False)

    total_kept = len(splits_df)
    total_train = int((splits_df["split"] == "train").sum())
    total_val = int((splits_df["split"] == "val").sum())
    total_test = int((splits_df["split"] == "test").sum())

    lines: list[str] = [
        "# Dataset Summary & Class Splits Report",
        "",
        "## Overview",
        f"- **Raw styles in styles.csv**: {total_raw:,}",
        f"- **Dropped due to missing image file**: {dropped_missing_images:,}",
        f"- **Unmapped article types dropped**: {int(dropped_articles.sum()):,} items across {len(dropped_articles)} article types",
        f"- **Classes dropped (< min_per_class)**: {sum(dropped_classes.values()):,} items across {len(dropped_classes)} class(es)",
        f"- **Total images kept in dataset**: {total_kept:,}",
        f"- **Train split**: {total_train:,} ({total_train / total_kept:.1%})",
        f"- **Validation split**: {total_val:,} ({total_val / total_kept:.1%})",
        f"- **Test split**: {total_test:,} ({total_test / total_kept:.1%})",
        "",
        "## Category Distribution Across Splits",
        "",
        "| Category | Slot | Train | Val | Test | Total | % of Kept |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for (cat, slot), row in splits_pivot.iterrows():
        pct = (row["total"] / total_kept) * 100
        lines.append(
            f"| `{cat}` | {slot} | {row['train']:,} | {row['val']:,} | {row['test']:,} | {row['total']:,} | {pct:.1f}% |"
        )

    lines.append(
        f"| **Total** | - | **{total_train:,}** | **{total_val:,}** | **{total_test:,}** | **{total_kept:,}** | **100.0%** |"
    )

    # Categories with fewer than 500 images
    small_categories = splits_pivot[splits_pivot["total"] < 500]
    lines.extend(
        [
            "",
            "## Categories with Fewer than 500 Images",
            "",
            "Analysis and recommendations for low-sample categories in the dataset:",
            "",
            "| Category | Slot | Total Images | Status | Recommendation |",
            "| :--- | :--- | ---: | :--- | :--- |",
        ]
    )

    recommendations: dict[str, str] = {
        "dress": "Keep separate. Essential for the `full_body` slot; merging into `top` or `bottom` breaks outfit slot semantics.",
        "track_pants": "Consider merging into `trousers` if classifier accuracy suffers, though keeping separate preserves athletic/casual distinction.",
        "cap_hat": "Keep separate. Represents distinct headwear items in the `accessory` slot.",
        "sweatshirt": "Candidate for merge with `sweater` into a unified knitwear/pullover category if top-1 confusion is high.",
        "sweater": "Candidate for merge with `sweatshirt` into a unified knitwear/pullover category if top-1 confusion is high.",
        "jacket": "Keep separate. The sole representative for the `outerwear` slot; merging into `top` would eliminate the slot.",
        "skirt": "Dropped (< 200 samples). Recommend merging into `bottom` or collecting more skirt samples for future iterations.",
    }

    for (cat, slot), row in small_categories.iterrows():
        rec = recommendations.get(str(cat), "Monitor classification metrics.")
        lines.append(f"| `{cat}` | {slot} | {row['total']:,} | Kept | {rec} |")

    # Add any dropped classes to low-sample report
    for cat, count in dropped_classes.items():
        rec = recommendations.get(cat, "Collect more data or merge into related class.")
        lines.append(f"| `{cat}` | - | {count:,} | Dropped (< 200) | {rec} |")

    # Dropped classes section
    lines.extend(
        [
            "",
            "## Dropped Classes (< min_per_class)",
            "",
        ]
    )
    if dropped_classes:
        lines.append("| Category | Dropped Samples | Reason |")
        lines.append("| :--- | ---: | :--- |")
        for cat, count in dropped_classes.items():
            lines.append(f"| `{cat}` | {count:,} | Sample count below minimum threshold |")
    else:
        lines.append("No classes were dropped.")

    # Dropped article types section
    lines.extend(
        [
            "",
            "## Dropped Article Types (Unmapped)",
            "",
            "The following article types exist in the dataset but are not mapped in `configs/categories.yaml`:",
            "",
            "| Article Type | Count |",
            "| :--- | ---: |",
        ]
    )
    for art, count in dropped_articles.items():
        lines.append(f"| {art} | {count:,} |")

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Run data preparation pipeline and output splits and summary."""
    args = parse_args(argv)

    data_dir = resolve_data_dir(args.data_dir)
    out_path = resolve_output_path(args.out, "splits.csv", "data")
    summary_path = resolve_output_path(args.summary_out, "data_summary.md", "results")

    print(f"Loading data from: {data_dir}")
    # Inspect raw count for report
    styles_csv = data_dir / "styles.csv"
    raw_df = pd.read_csv(styles_csv, on_bad_lines="skip")
    total_raw = len(raw_df)

    # 1. Load styles with path, dropping missing images
    styles_df = load_styles(data_dir)
    dropped_missing_images = total_raw - len(styles_df)

    # 2. Get category config and unmapped article types
    categories = get_categories()
    dropped_articles = get_dropped_article_types(styles_df, categories=categories)

    # 3. Apply label map
    mapped_df = apply_label_map(styles_df, categories=categories)

    # 4. Create stratified splits
    splits_df = make_splits(
        mapped_df,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        min_per_class=args.min_per_class,
        seed=args.seed,
    )
    dropped_classes: dict[str, int] = splits_df.attrs.get("dropped_classes", {})

    # 5. Save splits.csv with required columns: id, articleType, category, slot, split
    output_columns = ["id", "articleType", "category", "slot", "split"]
    splits_out_df = splits_df[output_columns].copy()
    splits_out_df.to_csv(out_path, index=False)
    print(f"Saved {len(splits_out_df):,} split records to: {out_path}")

    # 6. Generate and save results/data_summary.md
    summary_md = build_summary_markdown(
        splits_df=splits_df,
        dropped_articles=dropped_articles,
        dropped_classes=dropped_classes,
        total_raw=total_raw,
        dropped_missing_images=dropped_missing_images,
    )
    summary_path.write_text(summary_md, encoding="utf-8")
    print(f"Saved summary report to: {summary_path}")

    # 7. Print summary table to console
    print("\n" + "=" * 60)
    print("CATEGORY SPLITS SUMMARY TABLE")
    print("=" * 60)
    pivot = (
        pd.crosstab(
            index=[splits_df["category"], splits_df["slot"]],
            columns=splits_df["split"],
        )
        .reindex(columns=["train", "val", "test"], fill_value=0)
    )
    pivot["total"] = pivot["train"] + pivot["val"] + pivot["test"]
    pivot = pivot.sort_values(by="total", ascending=False)
    print(pivot.to_string())
    print("-" * 60)
    print(
        f"TOTAL KEPT: {len(splits_df):,} (Train: {(splits_df['split']=='train').sum():,}, "
        f"Val: {(splits_df['split']=='val').sum():,}, Test: {(splits_df['split']=='test').sum():,})"
    )
    if dropped_classes:
        print(f"DROPPED CLASSES (< {args.min_per_class}): {dropped_classes}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
