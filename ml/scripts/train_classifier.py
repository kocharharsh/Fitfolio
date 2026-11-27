"""Train and evaluate category classifier on cached backbone features."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.neighbors import KNeighborsClassifier
import torch
import torch.nn as nn

# Ensure workspace root and ml are in sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
ML_DIR = SCRIPT_DIR.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from src.categories import get_categories, label_for, slot_for
from src.classifier import (
    ClassifierBundle,
    LinearHead,
    Standardizer,
    load_head,
    predict_probs,
    save_head,
    train_head,
)
from src.features import combine


def set_seed(seed: int = 42) -> None:
    """Set random seeds across libraries for strict reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate category classifier on cached features."
    )
    parser.add_argument(
        "--features-dir",
        type=str,
        default="features",
        help="Path to cached features directory containing <tag>_cls.npy, <tag>_mean.npy, ids.npy",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default="data/splits.csv",
        help="Path to splits.csv dataset metadata",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("FITFOLIO_BACKBONE", "facebook/dinov2-base"),
        help="Backbone model identifier (default: facebook/dinov2-base)",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Output directory for reports and metrics (default: results)",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=str,
        default="checkpoints",
        help="Output directory for saved model checkpoints (default: checkpoints)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="Number of epochs per linear head run (default: 25)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Mini-batch size for training (default: 128)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use ('cuda' or 'cpu'). Defaults to cuda if available.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    return parser.parse_args(args)


def resolve_path(p: str | Path, base: Path) -> Path:
    """Resolve relative path against base or ML_DIR."""
    path = Path(p)
    if path.is_absolute():
        return path
    if (base / path).exists() or path.exists():
        return (base / path).resolve() if (base / path).exists() else path.resolve()
    # Check ML_DIR
    if (ML_DIR / path).exists():
        return (ML_DIR / path).resolve()
    return (base / path).resolve()


def main(args: argparse.Namespace) -> None:
    """Main execution routine for classifier training and evaluation."""
    set_seed(args.seed)

    base_dir = Path.cwd()
    features_dir = resolve_path(args.features_dir, base_dir)
    splits_path = resolve_path(args.splits, base_dir)
    results_dir = resolve_path(args.results_dir, base_dir)
    checkpoints_dir = resolve_path(args.checkpoints_dir, base_dir)

    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    tag = args.model.rstrip("/").split("/")[-1]
    cls_file = features_dir / f"{tag}_cls.npy"
    mean_file = features_dir / f"{tag}_mean.npy"
    ids_file = features_dir / "ids.npy"

    print("================================================================")
    print("Fitfolio Category Classifier Training & Evaluation")
    print("================================================================")
    print(f"Features directory : {features_dir}")
    print(f"Splits path        : {splits_path}")
    print(f"Backbone model     : {args.model} (tag: {tag})")
    print(f"Results directory  : {results_dir}")
    print(f"Checkpoints dir    : {checkpoints_dir}")

    # Verify input files exist
    for f in (cls_file, mean_file, ids_file, splits_path):
        if not f.exists():
            raise FileNotFoundError(f"Required input file missing: {f}")

    # Load splits CSV and features
    print(f"Loading splits from {splits_path}...")
    df = pd.read_csv(splits_path)

    print(f"Loading cached features: cls={cls_file.name}, mean={mean_file.name}, ids={ids_file.name}...")
    ids_np = np.load(ids_file)
    cls_raw = np.load(cls_file).astype(np.float32)
    mean_raw = np.load(mean_file).astype(np.float32)

    # Assert row order and sample IDs match exactly
    assert len(ids_np) == len(df), f"Row count mismatch: ids {len(ids_np)} vs splits {len(df)}"
    assert (ids_np == df["id"].values).all(), "Sample IDs in ids.npy do not match splits.csv row order!"
    print(f"Verified input integrity: {len(df)} samples, matching row order.")

    # Target class definitions
    classes = sorted(df["category"].unique().tolist())
    num_classes = len(classes)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_all = df["category"].map(class_to_idx).values.astype(np.int64)

    # Split masks
    train_mask = (df["split"] == "train").values
    val_mask = (df["split"] == "val").values
    test_mask = (df["split"] == "test").values

    y_train = y_all[train_mask]
    y_val = y_all[val_mask]
    y_test = y_all[test_mask]

    n_train, n_val, n_test = int(train_mask.sum()), int(val_mask.sum()), int(test_mask.sum())
    print(f"Dataset split counts: train={n_train}, val={n_val}, test={n_test}, classes={num_classes}")

    # Check for validation classes with fewer than 50 images
    val_counts = df[df["split"] == "val"]["category"].value_counts()
    under_50 = val_counts[val_counts < 50]
    warning_classes_under_50: list[dict[str, Any]] = []
    if len(under_50) > 0:
        print("\n" + "!" * 70)
        print("WARNING: The following class(es) have fewer than 50 validation images:")
        for cat, count in under_50.items():
            print(f"  - {cat} ({label_for(cat)}): {count} validation images")
            warning_classes_under_50.append({"category": cat, "label": label_for(cat), "val_count": int(count)})
        print("!" * 70 + "\n")

    # Resolve device
    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Compute device: {device}")

    # -------------------------------------------------------------------------
    # 1. Baselines on the validation split
    # -------------------------------------------------------------------------
    print("\n--- Step 1: Evaluating Baselines on Validation Split (CLS Features) ---")
    cls_train = cls_raw[train_mask]
    cls_val = cls_raw[val_mask]

    # Standardize CLS on train only for Logistic Regression
    std_cls_baseline = Standardizer().fit(cls_train)
    X_train_lr = std_cls_baseline.transform(cls_train)
    X_val_lr = std_cls_baseline.transform(cls_val)

    print("Fitting Logistic Regression (class_weight='balanced', max_iter=1000)...")
    lr_model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=args.seed,
    )
    lr_model.fit(X_train_lr, y_train)
    lr_val_preds = lr_model.predict(X_val_lr)
    lr_acc = float(accuracy_score(y_val, lr_val_preds))
    lr_macro_f1 = float(f1_score(y_val, lr_val_preds, average="macro", zero_division=0))
    print(f"Logistic Regression Validation -> Accuracy: {lr_acc:.4f}, Macro-F1: {lr_macro_f1:.4f}")

    print("Evaluating kNN (k=5, metric='cosine')...")
    knn_model = KNeighborsClassifier(n_neighbors=5, metric="cosine", n_jobs=-1)
    knn_model.fit(cls_train, y_train)
    knn_val_preds = knn_model.predict(cls_val)
    knn_acc = float(accuracy_score(y_val, knn_val_preds))
    knn_macro_f1 = float(f1_score(y_val, knn_val_preds, average="macro", zero_division=0))
    print(f"kNN (k=5, cosine) Validation   -> Accuracy: {knn_acc:.4f}, Macro-F1: {knn_macro_f1:.4f}")

    baselines_results = {
        "logistic_regression": {
            "feature_kind": "cls",
            "val_acc": lr_acc,
            "val_macro_f1": lr_macro_f1,
            "details": "class_weight='balanced', Standardizer fit on train",
        },
        "knn": {
            "feature_kind": "cls",
            "val_acc": knn_acc,
            "val_macro_f1": knn_macro_f1,
            "details": "k=5, metric='cosine'",
        },
    }

    # -------------------------------------------------------------------------
    # 2. Linear head grid search across feature kinds
    # -------------------------------------------------------------------------
    feature_kinds = ["cls", "mean", "cls+mean"]
    lr_grid = [1e-3, 3e-4]
    wd_grid = [1e-2, 1e-4]

    print("\n--- Step 2: Linear Head Grid Search on Validation Split ---")
    print(f"Feature kinds: {feature_kinds}")
    print(f"Learning rates: {lr_grid}, Weight decays: {wd_grid}")
    print(f"Total configurations to evaluate: {len(feature_kinds) * len(lr_grid) * len(wd_grid)}")

    grid_results: list[dict[str, Any]] = []
    trained_heads_cache: dict[str, tuple[LinearHead, Standardizer, dict[str, Any]]] = {}

    for kind in feature_kinds:
        print(f"\n>> Preparing feature representation: '{kind}'")
        raw_combined = combine(cls_raw, mean_raw, kind=kind)
        in_dim = raw_combined.shape[1]

        # Standardizer fit strictly on train split
        std = Standardizer().fit(raw_combined[train_mask])
        X_train_std = std.transform(raw_combined[train_mask])
        X_val_std = std.transform(raw_combined[val_mask])

        for lr in lr_grid:
            for wd in wd_grid:
                config_name = f"{kind}_lr{lr}_wd{wd}"
                print(f"  Training head: {config_name} (in_dim={in_dim}, epochs={args.epochs})...")

                head = LinearHead(in_features=in_dim, num_classes=num_classes)
                trained_head, history = train_head(
                    model=head,
                    X_train=X_train_std,
                    y_train=y_train,
                    X_val=X_val_std,
                    y_val=y_val,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=lr,
                    weight_decay=wd,
                    device=device,
                    seed=args.seed,
                )

                best_epoch = int(history["best_epoch"])
                best_val_f1 = float(history["best_val_macro_f1"])
                best_val_acc = float(history["best_val_acc"])
                val_loss = float(history["val_loss"][best_epoch - 1]) if best_epoch > 0 else 0.0

                print(
                    f"    Result -> Best Epoch: {best_epoch:02d}, "
                    f"Val Loss: {val_loss:.4f}, Val Acc: {best_val_acc:.4f}, "
                    f"Val Macro-F1: {best_val_f1:.4f}"
                )

                res = {
                    "config_name": config_name,
                    "feature_type": kind,
                    "in_dim": in_dim,
                    "lr": lr,
                    "weight_decay": wd,
                    "epochs": args.epochs,
                    "best_epoch": best_epoch,
                    "val_loss": val_loss,
                    "val_acc": best_val_acc,
                    "val_macro_f1": best_val_f1,
                }
                grid_results.append(res)
                trained_heads_cache[config_name] = (trained_head, std, history)

    # Select best configuration by validation macro-F1
    best_config = max(grid_results, key=lambda x: x["val_macro_f1"])
    print("\n" + "=" * 70)
    print(f"BEST CONFIGURATION SELECTED: {best_config['config_name']}")
    print(f"  Feature kind     : {best_config['feature_type']}")
    print(f"  Learning rate    : {best_config['lr']}")
    print(f"  Weight decay     : {best_config['weight_decay']}")
    print(f"  Best epoch       : {best_config['best_epoch']}")
    print(f"  Val Macro-F1     : {best_config['val_macro_f1']:.4f}")
    print(f"  Val Accuracy     : {best_config['val_acc']:.4f}")
    print("=" * 70)

    best_head, best_standardizer, best_history = trained_heads_cache[best_config["config_name"]]

    # -------------------------------------------------------------------------
    # 3. Save Checkpoint & Verify Round-trip
    # -------------------------------------------------------------------------
    checkpoint_file = checkpoints_dir / "classifier.pt"
    print(f"\nSaving best classifier checkpoint to {checkpoint_file}...")
    save_head(
        path=checkpoint_file,
        model=best_head,
        standardizer=best_standardizer,
        classes=classes,
        backbone=args.model,
        feature_type=best_config["feature_type"],
        meta={
            "selected_config": best_config,
            "seed": args.seed,
            "date": datetime.now(timezone.utc).isoformat(),
        },
    )

    print("Verifying checkpoint loading via load_head (weights_only=True)...")
    loaded_bundle = load_head(checkpoint_file, device=device)

    # Verify that load_head reproduces the validation macro-F1 within 1e-4
    raw_val_features = combine(cls_raw[val_mask], mean_raw[val_mask], kind=best_config["feature_type"])
    val_probs = predict_probs(
        model=loaded_bundle.model,
        x=raw_val_features,
        standardizer=loaded_bundle.standardizer,
        device=device,
    )
    val_preds_loaded = val_probs.argmax(axis=1)
    reproduced_val_macro_f1 = float(f1_score(y_val, val_preds_loaded, average="macro", zero_division=0))
    reproduced_val_acc = float(accuracy_score(y_val, val_preds_loaded))

    f1_diff = abs(reproduced_val_macro_f1 - best_config["val_macro_f1"])
    print(f"Loaded checkpoint Validation Macro-F1: {reproduced_val_macro_f1:.6f} (Original: {best_config['val_macro_f1']:.6f})")
    print(f"Difference: {f1_diff:.2e}")
    assert f1_diff < 1e-4, f"Checkpoint validation macro-F1 mismatch: diff={f1_diff} >= 1e-4"
    print("Verification PASSED: Checkpoint reproduces validation macro-F1 within 1e-4.")

    # -------------------------------------------------------------------------
    # 4. Generate Misclassified Validation Samples CSV
    # -------------------------------------------------------------------------
    misclassified_csv_path = results_dir / "misclassified_val.csv"
    val_ids = df.loc[val_mask, "id"].values
    val_true_cats = df.loc[val_mask, "category"].values
    val_pred_cats = [classes[idx] for idx in val_preds_loaded]
    val_confidences = [float(val_probs[i, val_preds_loaded[i]]) for i in range(len(val_ids))]

    misclassified_rows = []
    for item_id, true_c, pred_c, conf in zip(val_ids, val_true_cats, val_pred_cats, val_confidences):
        if true_c != pred_c:
            misclassified_rows.append(
                {
                    "id": item_id,
                    "true": true_c,
                    "predicted": pred_c,
                    "confidence": round(conf, 5),
                }
            )

    misclassified_df = pd.DataFrame(misclassified_rows)
    misclassified_df = misclassified_df.sort_values(by="confidence", ascending=False)
    misclassified_df.to_csv(misclassified_csv_path, index=False)
    print(f"Saved misclassified validation samples ({len(misclassified_df)} rows) to {misclassified_csv_path}")

    # -------------------------------------------------------------------------
    # 5. Evaluate ONCE on the test split
    # -------------------------------------------------------------------------
    print("\n--- Step 3: Single Final Evaluation on Test Split ---")
    raw_test_features = combine(cls_raw[test_mask], mean_raw[test_mask], kind=best_config["feature_type"])
    test_probs = predict_probs(
        model=loaded_bundle.model,
        x=raw_test_features,
        standardizer=loaded_bundle.standardizer,
        device=device,
    )
    test_preds = test_probs.argmax(axis=1)

    test_acc = float(accuracy_score(y_test, test_preds))
    test_macro_f1 = float(f1_score(y_test, test_preds, average="macro", zero_division=0))

    # Test loss using criterion with training class weights
    # Recreate weighted criterion
    train_class_counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    train_class_counts = np.maximum(train_class_counts, 1.0)
    inv_freq = 1.0 / train_class_counts
    norm_w = (inv_freq / inv_freq.sum()) * num_classes
    criterion_test = nn.CrossEntropyLoss(weight=torch.tensor(norm_w, dtype=torch.float32, device=device))

    with torch.no_grad():
        test_feat_std = loaded_bundle.standardizer.transform(raw_test_features)
        test_logits = loaded_bundle.model(torch.from_numpy(test_feat_std).float().to(device))
        test_loss = float(criterion_test(test_logits, torch.from_numpy(y_test).long().to(device)).item())

    print(f"Test Accuracy : {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print(f"Test Macro-F1 : {test_macro_f1:.4f}")
    print(f"Test Loss     : {test_loss:.4f}")

    # Check for test vs val generalization gap
    f1_gap = best_config["val_macro_f1"] - test_macro_f1
    print(f"Val vs Test Macro-F1 Gap: {f1_gap:+.4f}")
    if f1_gap > 0.05:
        print("WARNING: Test macro-F1 is noticeably lower than validation macro-F1. Review potential distribution shifts.")

    # Per-class classification metrics on test split
    report_dict = classification_report(
        y_test,
        test_preds,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    per_class_table: list[dict[str, Any]] = []
    for cat in classes:
        metrics = report_dict[cat]
        per_class_table.append(
            {
                "category": cat,
                "label": label_for(cat),
                "slot": slot_for(cat),
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "f1_score": float(metrics["f1-score"]),
                "support": int(metrics["support"]),
            }
        )

    # 10 Most confused class pairs on the test split
    test_confused_pairs: dict[tuple[str, str], int] = {}
    test_true_cats = df.loc[test_mask, "category"].values
    test_pred_cats = [classes[idx] for idx in test_preds]

    for true_c, pred_c in zip(test_true_cats, test_pred_cats):
        if true_c != pred_c:
            pair = (true_c, pred_c)
            test_confused_pairs[pair] = test_confused_pairs.get(pair, 0) + 1

    sorted_confused = sorted(test_confused_pairs.items(), key=lambda x: x[1], reverse=True)[:10]
    top_10_confused = [
        {
            "true_category": pair[0],
            "true_label": label_for(pair[0]),
            "predicted_category": pair[1],
            "predicted_label": label_for(pair[1]),
            "count": count,
        }
        for pair, count in sorted_confused
    ]

    print("\nTop Confused Pairs on Test Set:")
    for rank, item in enumerate(top_10_confused, start=1):
        print(f"  {rank:2d}. {item['true_category']} -> {item['predicted_category']}: {item['count']} instances")

    # -------------------------------------------------------------------------
    # 6. Confusion Matrix Plot (Row-normalized)
    # -------------------------------------------------------------------------
    cm_path = results_dir / "confusion_matrix.png"
    print(f"\nGenerating row-normalized confusion matrix plot: {cm_path}...")
    cm_raw = confusion_matrix(y_test, test_preds, labels=list(range(num_classes)))
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    row_sums = np.maximum(row_sums, 1)
    cm_norm = (cm_raw / row_sums).astype(np.float32)

    plt.figure(figsize=(14, 12))
    plt.imshow(cm_norm, interpolation="nearest", cmap="Blues")
    plt.title(
        f"Row-Normalized Confusion Matrix (Test Split)\n"
        f"Model: {best_config['feature_type'].upper()} Head (Acc: {test_acc:.2%}, Macro-F1: {test_macro_f1:.4f})",
        fontsize=14,
        pad=15,
    )
    plt.colorbar(fraction=0.046, pad=0.04)
    tick_marks = np.arange(num_classes)
    class_labels = [f"{label_for(c)} ({c})" for c in classes]
    plt.xticks(tick_marks, class_labels, rotation=90, fontsize=9)
    plt.yticks(tick_marks, class_labels, fontsize=9)
    plt.ylabel("True Category", fontsize=12)
    plt.xlabel("Predicted Category", fontsize=12)
    plt.grid(False)
    plt.tight_layout()
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrix plot to {cm_path}")

    # -------------------------------------------------------------------------
    # 7. Write results/classifier_metrics.json
    # -------------------------------------------------------------------------
    metrics_json_path = results_dir / "classifier_metrics.json"
    full_metrics = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "backbone": args.model,
        "sample_counts": {
            "total": len(df),
            "train": n_train,
            "val": n_val,
            "test": n_test,
        },
        "baselines": baselines_results,
        "grid_search": grid_results,
        "selected_config": best_config,
        "checkpoint_file": str(checkpoint_file.relative_to(base_dir) if checkpoint_file.is_relative_to(base_dir) else checkpoint_file),
        "test_metrics": {
            "accuracy": test_acc,
            "macro_f1": test_macro_f1,
            "loss": test_loss,
            "per_class": per_class_table,
            "macro_avg": {
                "precision": float(report_dict["macro avg"]["precision"]),
                "recall": float(report_dict["macro avg"]["recall"]),
                "f1_score": float(report_dict["macro avg"]["f1-score"]),
            },
            "weighted_avg": {
                "precision": float(report_dict["weighted avg"]["precision"]),
                "recall": float(report_dict["weighted avg"]["recall"]),
                "f1_score": float(report_dict["weighted avg"]["f1-score"]),
            },
            "top_confused_pairs": top_10_confused,
        },
        "warning_classes_under_50_val": warning_classes_under_50,
    }

    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(full_metrics, f, indent=2)
    print(f"Saved full metrics JSON to {metrics_json_path}")

    # -------------------------------------------------------------------------
    # 8. Write results/classifier_report.md
    # -------------------------------------------------------------------------
    report_md_path = results_dir / "classifier_report.md"
    print(f"Writing comprehensive classifier report to {report_md_path}...")

    # Sort grid results for clean markdown presentation
    sorted_grid = sorted(grid_results, key=lambda x: x["val_macro_f1"], reverse=True)

    report_content = f"""# Fitfolio Category Classifier Report

**Date:** {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")}  
**Backbone:** `{args.model}` (cached features)  
**Total Samples:** {len(df):,} (Train: {n_train:,}, Val: {n_val:,}, Test: {n_test:,})  
**Categories:** {num_classes} classes  

---

## 1. Validation Class Distribution Warning

"""
    if warning_classes_under_50:
        report_content += "> [!WARNING]\n"
        report_content += "> The following categories have fewer than 50 validation samples in `data/splits.csv`:\n>\n"
        for item in warning_classes_under_50:
            report_content += f"> - **{item['category']}** (`{item['label']}`): {item['val_count']} validation images\n"
        report_content += "\n"
    else:
        report_content += "All categories have at least 50 validation samples.\n\n"

    report_content += f"""---

## 2. Validation Split Results & Model Selection

### Baselines (CLS features)
| Model | Feature Kind | Details | Val Accuracy | Val Macro-F1 |
| :--- | :--- | :--- | :---: | :---: |
| **Logistic Regression** | `cls` | balanced class weights, Standardizer | {lr_acc:.4f} ({lr_acc * 100:.2f}%) | {lr_macro_f1:.4f} |
| **kNN (k=5)** | `cls` | cosine metric | {knn_acc:.4f} ({knn_acc * 100:.2f}%) | {knn_macro_f1:.4f} |

### Linear Head Grid Search (All Validation Runs)
Criterion for selection: **Validation Macro-F1**.

| Rank | Config Name | Features | In Dim | LR | Weight Decay | Best Epoch | Val Loss | Val Acc | Val Macro-F1 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for rank, row in enumerate(sorted_grid, start=1):
        is_selected = " **(Selected)**" if row["config_name"] == best_config["config_name"] else ""
        report_content += (
            f"| {rank} | `{row['config_name']}`{is_selected} | `{row['feature_type']}` | {row['in_dim']} | "
            f"{row['lr']:.0e} | {row['weight_decay']:.0e} | {row['best_epoch']:02d} | "
            f"{row['val_loss']:.4f} | {row['val_acc']:.4f} | **{row['val_macro_f1']:.4f}** |\n"
        )

    report_content += f"""
### Selected Model Configuration
- **Configuration:** `{best_config['config_name']}`
- **Feature Kind:** `{best_config['feature_type']}` (input dimension: {best_config['in_dim']})
- **Hyperparameters:** `lr={best_config['lr']}`, `weight_decay={best_config['weight_decay']}`, `batch_size={args.batch_size}`
- **Optimization:** AdamW + Cosine Annealing Schedule + Inverse Frequency Class Weighting
- **Checkpoint Path:** `checkpoints/classifier.pt`
- **Validation Macro-F1:** `{best_config['val_macro_f1']:.4f}` (Acc: `{best_config['val_acc']:.4f}`)
- **Reproducibility Check:** `load_head` reproduces validation macro-F1 within `{f1_diff:.2e}` (< 1e-4 requirement satisfied).

---

## 3. Final Test Split Evaluation

The selected model (`{best_config['config_name']}`) was evaluated **exactly once** on the held-out test split.

| Metric | Score | Percentage |
| :--- | :---: | :---: |
| **Test Accuracy** | `{test_acc:.4f}` | **{test_acc * 100:.2f}%** |
| **Test Macro-F1** | `{test_macro_f1:.4f}` | **{test_macro_f1 * 100:.2f}%** |
| **Test Loss** | `{test_loss:.4f}` | - |
| **Val-to-Test Macro-F1 Gap** | `{f1_gap:+.4f}` | {"Minimal generalization gap; no evidence of data leakage." if abs(f1_gap) < 0.03 else "Noticeable gap, inspect distribution."} |

### Per-Class Performance on Test Set
| Category | Label | Slot | Support | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
"""
    for row in per_class_table:
        report_content += (
            f"| `{row['category']}` | {row['label']} | `{row['slot']}` | {row['support']} | "
            f"{row['precision']:.4f} | {row['recall']:.4f} | **{row['f1_score']:.4f}** |\n"
        )

    report_content += (
        f"| **Macro Average** | - | - | {n_test} | "
        f"{report_dict['macro avg']['precision']:.4f} | {report_dict['macro avg']['recall']:.4f} | "
        f"**{report_dict['macro avg']['f1-score']:.4f}** |\n"
        f"| **Weighted Average** | - | - | {n_test} | "
        f"{report_dict['weighted avg']['precision']:.4f} | {report_dict['weighted avg']['recall']:.4f} | "
        f"**{report_dict['weighted avg']['f1-score']:.4f}** |\n"
    )

    report_content += """
---

## 4. Top 10 Most Confused Class Pairs (Test Set)

| Rank | True Category | Predicted Category | Error Count |
| :---: | :--- | :--- | :---: |
"""
    for rank, row in enumerate(top_10_confused, start=1):
        report_content += f"| {rank} | `{row['true_category']}` ({row['true_label']}) | `{row['predicted_category']}` ({row['predicted_label']}) | **{row['count']}** |\n"

    report_content += f"""
---

## 5. Artifacts Generated
- **Checkpoint:** `checkpoints/classifier.pt` (plain weights, class list, preprocessing stats, backbone metadata)
- **Metrics Summary:** `results/classifier_metrics.json`
- **Validation Errors:** `results/misclassified_val.csv` ({len(misclassified_df)} misclassified validation items)
- **Confusion Matrix:** `results/confusion_matrix.png` (row-normalized heatmap)
"""

    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"Saved classifier report to {report_md_path}")
    print("\nTraining and evaluation pipeline completed successfully!")


if __name__ == "__main__":
    main(parse_args())
