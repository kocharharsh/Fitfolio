"""Category classifier head, training, serialization, and inference utilities."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
import numpy as np
from PIL import Image
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import combine, extract


class Standardizer:
    """Standardizes feature matrices to zero mean and unit variance.

    Fitted strictly on training features to prevent data leakage.
    Provides methods to export and import parameters as plain serializable structures.
    """

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, x: np.ndarray | torch.Tensor) -> Standardizer:
        """Compute mean and standard deviation from training features."""
        if isinstance(x, torch.Tensor):
            x_np = x.detach().cpu().numpy()
        else:
            x_np = np.asarray(x)

        if x_np.ndim != 2:
            raise ValueError(f"Expected 2D input array (N, D), got shape {x_np.shape}")

        self.mean = np.mean(x_np, axis=0, dtype=np.float64).astype(np.float32)
        std = np.std(x_np, axis=0, dtype=np.float64).astype(np.float32)
        self.scale = np.where(std < self.eps, 1.0, std).astype(np.float32)
        return self

    def transform(self, x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """Apply standardization using fitted mean and scale."""
        if self.mean is None or self.scale is None:
            raise RuntimeError("Standardizer must be fitted on training data before transform.")

        if isinstance(x, torch.Tensor):
            mean_t = torch.from_numpy(self.mean).to(device=x.device, dtype=x.dtype)
            scale_t = torch.from_numpy(self.scale).to(device=x.device, dtype=x.dtype)
            return (x - mean_t) / scale_t

        x_np = np.asarray(x)
        return ((x_np - self.mean) / self.scale).astype(x_np.dtype)

    def fit_transform(self, x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """Fit to data, then transform it."""
        return self.fit(x).transform(x)

    def to_dict(self) -> dict[str, list[float]]:
        """Serialize parameters to a dictionary of plain float lists."""
        if self.mean is None or self.scale is None:
            return {}
        return {
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Standardizer:
        """Create and populate a Standardizer from serialized dictionary."""
        inst = cls()
        if "mean" in data and "scale" in data:
            inst.mean = np.array(data["mean"], dtype=np.float32)
            inst.scale = np.array(data["scale"], dtype=np.float32)
        return inst


class LinearHead(nn.Module):
    """Linear classification head projecting backbone features to category logits."""

    def __init__(self, in_features: int, num_classes: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.linear = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class ClassifierBundle(dict):
    """Bundle dictionary container for loaded classifier checkpoint components."""

    @property
    def model(self) -> LinearHead:
        return self["model"]

    @property
    def standardizer(self) -> Standardizer | None:
        return self.get("standardizer")

    @property
    def classes(self) -> list[str]:
        return self["classes"]

    @property
    def backbone(self) -> str:
        return self.get("backbone", "facebook/dinov2-base")

    @property
    def feature_type(self) -> str:
        return self.get("feature_type", "cls")

    @property
    def meta(self) -> dict[str, Any]:
        return self.get("meta", {})


def train_head(
    model: LinearHead,
    X_train: np.ndarray | torch.Tensor,
    y_train: np.ndarray | torch.Tensor,
    X_val: np.ndarray | torch.Tensor,
    y_val: np.ndarray | torch.Tensor,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    device: str | torch.device | None = None,
    seed: int = 42,
) -> tuple[LinearHead, dict[str, Any]]:
    """Train linear classifier head using AdamW and cosine annealing schedule.

    Uses class-weighted cross-entropy (inverse frequency computed on training split).
    Monitors validation macro-F1 after every epoch and restores the weights from the best epoch.

    Args:
        model: LinearHead instance to train.
        X_train: Training features array or tensor (N_train, D).
        y_train: Training labels array or tensor of integer class indices (N_train,).
        X_val: Validation features array or tensor (N_val, D).
        y_val: Validation labels array or tensor of integer class indices (N_val,).
        epochs: Number of training epochs (default: 25).
        batch_size: Mini-batch size (default: 128).
        lr: Initial learning rate for AdamW (default: 1e-3).
        weight_decay: L2 regularization penalty for AdamW (default: 1e-2).
        device: Execution device (e.g. 'cuda' or 'cpu'). Defaults to cuda if available.
        seed: Random seed for reproducibility (default: 42).

    Returns:
        Tuple of (best_model, history_dict).
    """
    # Fix seeds
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    model = model.to(dev)

    # Convert inputs to torch tensors
    if isinstance(X_train, np.ndarray):
        X_train_t = torch.from_numpy(X_train).float()
    else:
        X_train_t = X_train.float()

    if isinstance(y_train, np.ndarray):
        y_train_t = torch.from_numpy(y_train).long()
        y_train_np = y_train
    else:
        y_train_t = y_train.long()
        y_train_np = y_train.cpu().numpy()

    if isinstance(X_val, np.ndarray):
        X_val_t = torch.from_numpy(X_val).float()
    else:
        X_val_t = X_val.float()

    if isinstance(y_val, np.ndarray):
        y_val_t = torch.from_numpy(y_val).long()
        y_val_np = y_val
    else:
        y_val_t = y_val.long()
        y_val_np = y_val.cpu().numpy()

    # Compute inverse frequency class weights on train split only
    num_classes = model.num_classes
    classes, counts = np.unique(y_train_np, return_counts=True)
    class_counts = np.zeros(num_classes, dtype=np.float32)
    for c, cnt in zip(classes, counts):
        if c < num_classes:
            class_counts[c] = cnt
    class_counts = np.maximum(class_counts, 1.0)
    inv_freq = 1.0 / class_counts
    # Normalize weights so their mean is 1.0
    norm_weights = (inv_freq / inv_freq.sum()) * num_classes
    weights_t = torch.tensor(norm_weights, dtype=torch.float32, device=dev)
    criterion = nn.CrossEntropyLoss(weight=weights_t)

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    history: dict[str, Any] = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "lr": [],
        "best_epoch": 0,
        "best_val_macro_f1": -1.0,
        "best_val_acc": 0.0,
    }

    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_val_acc = 0.0

    X_val_dev = X_val_t.to(dev)
    y_val_dev = y_val_t.to(dev)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(dev)
            batch_y = batch_y.to(dev)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(batch_x)
            n_samples += len(batch_x)

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        epoch_train_loss = running_loss / max(n_samples, 1)

        # Validation evaluation
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_dev)
            val_loss = float(criterion(val_logits, y_val_dev).item())
            val_preds = val_logits.argmax(dim=-1).cpu().numpy()

        val_macro_f1 = float(f1_score(y_val_np, val_preds, average="macro", zero_division=0))
        val_acc = float((val_preds == y_val_np).mean())

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_macro_f1)
        history["lr"].append(current_lr)

        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_epoch = epoch
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Restore the model weights corresponding to the best validation macro-F1
    if best_state is not None:
        model.load_state_dict(best_state)

    history["best_epoch"] = best_epoch
    history["best_val_macro_f1"] = best_val_f1
    history["best_val_acc"] = best_val_acc

    return model, history


def predict_probs(
    model: LinearHead,
    x: np.ndarray | torch.Tensor,
    standardizer: Standardizer | None = None,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Predict category probability distributions for input features.

    Args:
        model: Trained LinearHead module.
        x: Feature representations (N, D).
        standardizer: Optional fitted Standardizer instance.
        device: Execution device.

    Returns:
        Numpy array of probabilities with shape (N, num_classes).
    """
    if standardizer is not None:
        x = standardizer.transform(x)

    if device is not None:
        dev = torch.device(device)
    else:
        dev = next(model.parameters()).device

    model.eval()
    model = model.to(dev)

    if isinstance(x, np.ndarray):
        x_t = torch.from_numpy(x).float()
    else:
        x_t = x.float()

    x_t = x_t.to(dev)

    with torch.no_grad():
        logits = model(x_t)
        probs = torch.softmax(logits, dim=-1)

    return probs.cpu().numpy()


def save_head(
    path: str | Path,
    model: LinearHead,
    standardizer: Standardizer | None,
    classes: Sequence[str],
    backbone: str = "facebook/dinov2-base",
    feature_type: str = "cls",
    meta: dict[str, Any] | None = None,
) -> None:
    """Save classifier checkpoint containing plain tensors, lists, and strings.

    Compatible with torch.load(..., weights_only=True).

    Args:
        path: Destination checkpoint file path.
        model: LinearHead model to save.
        standardizer: Optional fitted Standardizer.
        classes: Ordered list of category label strings.
        backbone: Backbone model name identifier.
        feature_type: Feature kind ('cls', 'mean', or 'cls+mean').
        meta: Optional additional metadata dictionary.
    """
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    class_list = [str(c) for c in classes]
    stats = standardizer.to_dict() if standardizer is not None else {}

    payload: dict[str, Any] = {
        "weights": weights,
        "class_list": class_list,
        "preprocessing_stats": stats,
        "backbone_name": str(backbone),
        "feature_type": str(feature_type),
        "created_date": datetime.now(timezone.utc).isoformat(),
        "in_features": int(model.in_features),
        "num_classes": int(model.num_classes),
    }

    if meta is not None:
        payload["meta"] = meta

    torch.save(payload, target_path)


def load_head(
    path: str | Path,
    device: str | torch.device | None = None,
) -> ClassifierBundle:
    """Load classifier checkpoint using torch.load(..., weights_only=True).

    Args:
        path: Path to classifier checkpoint (.pt).
        device: Device to place the loaded LinearHead on.

    Returns:
        ClassifierBundle dictionary containing model, standardizer, classes,
        backbone, and feature_type.
    """
    target_path = Path(path)
    if not target_path.exists():
        raise FileNotFoundError(f"Classifier checkpoint not found at {target_path}")

    checkpoint = torch.load(target_path, map_location="cpu", weights_only=True)

    required_keys = {"weights", "class_list", "feature_type"}
    missing = required_keys - set(checkpoint.keys())
    if missing:
        raise ValueError(f"Checkpoint at {target_path} is missing required fields: {sorted(missing)}")

    weights = checkpoint["weights"]
    classes = [str(c) for c in checkpoint["class_list"]]

    in_features = checkpoint.get("in_features")
    if in_features is None:
        weight_tensor = weights.get("linear.weight")
        if weight_tensor is None:
            raise ValueError("Unable to determine in_features: linear.weight missing from weights.")
        in_features = int(weight_tensor.shape[1])

    num_classes = checkpoint.get("num_classes", len(classes))

    head = LinearHead(in_features=int(in_features), num_classes=int(num_classes))
    head.load_state_dict(weights)
    head.eval()

    if device is not None:
        head = head.to(torch.device(device))

    prep_stats = checkpoint.get("preprocessing_stats")
    standardizer = Standardizer.from_dict(prep_stats) if prep_stats else None

    bundle = ClassifierBundle(
        {
            "model": head,
            "standardizer": standardizer,
            "classes": classes,
            "backbone": str(checkpoint.get("backbone_name", "facebook/dinov2-base")),
            "feature_type": str(checkpoint.get("feature_type", "cls")),
            "created_date": checkpoint.get("created_date"),
            "meta": checkpoint.get("meta", {}),
        }
    )

    return bundle


def classify(
    images: Sequence[Image.Image] | Image.Image,
    backbone: torch.nn.Module,
    processor: Any,
    bundle: dict[str, Any] | ClassifierBundle,
    device: str | torch.device,
) -> list[tuple[str, float]]:
    """Classify input clothing images into category and confidence scores.

    Args:
        images: Single PIL Image or sequence of PIL Images.
        backbone: Loaded vision backbone model.
        processor: Backbone image processor.
        bundle: Classifier bundle from load_head (or dict with model, classes, standardizer, feature_type).
        device: Device on which inference is performed.

    Returns:
        List of tuples: [(category, confidence), ...].
    """
    if isinstance(images, Image.Image):
        images_list = [images]
    else:
        images_list = list(images)

    if not images_list:
        return []

    feature_type = bundle.get("feature_type", "cls")
    model = bundle["model"]
    classes = bundle["classes"]
    standardizer = bundle.get("standardizer")

    cls_feats, mean_feats = extract(images_list, model=backbone, processor=processor, device=device)
    feats = combine(cls_feats, mean_feats, kind=feature_type)

    probs = predict_probs(model=model, x=feats, standardizer=standardizer, device=device)

    results: list[tuple[str, float]] = []
    for row in probs:
        best_idx = int(np.argmax(row))
        conf = float(row[best_idx])
        cat = str(classes[best_idx])
        results.append((cat, conf))

    return results
