"""Unit tests for category classifier (Standardizer, LinearHead, train_head, save/load, classify)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

from src.classifier import (
    ClassifierBundle,
    LinearHead,
    Standardizer,
    classify,
    load_head,
    predict_probs,
    save_head,
    train_head,
)


class FakeBackbone(nn.Module):
    """Tiny fake vision backbone for testing without downloading real models."""

    def __init__(self, hidden_dim: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_dim,
            num_register_tokens=0,
            patch_size=14,
        )
        self.hidden_dim = hidden_dim
        self.dummy_param = nn.Parameter(torch.zeros(1))

    def forward(self, pixel_values: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
        b = pixel_values.shape[0]
        # 1 CLS token + 16 patch tokens
        tokens = torch.ones(b, 17, self.hidden_dim, dtype=torch.float32)
        return SimpleNamespace(last_hidden_state=tokens)


class FakeProcessor:
    """Tiny fake processor returning dummy pixel values tensor."""

    def __call__(
        self,
        images: list[Image.Image] | Image.Image,
        return_tensors: str = "pt",
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        if isinstance(images, list):
            n = len(images)
        else:
            n = 1
        return {"pixel_values": torch.zeros(n, 3, 224, 224, dtype=torch.float32)}


def test_standardizer_fits_on_train_only() -> None:
    """Verify Standardizer is fitted strictly on training data and rejects unfitted transforms."""
    std = Standardizer()

    # Transforming before fitting must fail
    with pytest.raises(RuntimeError, match="must be fitted"):
        std.transform(np.zeros((5, 4)))

    train_data = np.array(
        [[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]], dtype=np.float32
    )  # mean = [3.0, 20.0], std = [1.6329932, 8.164966]
    val_data = np.array([[100.0, 200.0]], dtype=np.float32)

    std.fit(train_data)

    np.testing.assert_allclose(std.mean, [3.0, 20.0], rtol=1e-5)
    expected_std = np.std(train_data, axis=0)
    np.testing.assert_allclose(std.scale, expected_std, rtol=1e-5)

    # Transform val_data using train stats
    transformed_val = std.transform(val_data)
    expected_val = (val_data - std.mean) / std.scale
    np.testing.assert_allclose(transformed_val, expected_val, rtol=1e-5)

    # Serialization round trip
    data_dict = std.to_dict()
    assert "mean" in data_dict and "scale" in data_dict
    reconstructed = Standardizer.from_dict(data_dict)
    np.testing.assert_allclose(reconstructed.mean, std.mean)
    np.testing.assert_allclose(reconstructed.scale, std.scale)


def test_standardizer_handles_torch_tensors() -> None:
    """Verify Standardizer can transform torch.Tensor objects correctly."""
    train_data = np.array([[2.0, 4.0], [4.0, 8.0]], dtype=np.float32)
    std = Standardizer().fit(train_data)

    tensor_input = torch.tensor([[3.0, 6.0]], dtype=torch.float32)
    tensor_out = std.transform(tensor_input)

    assert isinstance(tensor_out, torch.Tensor)
    np.testing.assert_allclose(tensor_out.numpy(), [[0.0, 0.0]], atol=1e-6)


def test_linear_head_forward() -> None:
    """Test LinearHead forward pass shape and outputs."""
    head = LinearHead(in_features=8, num_classes=3)
    x = torch.randn(4, 8)
    out = head(x)
    assert out.shape == (4, 3)
    assert head.in_features == 8
    assert head.num_classes == 3


def test_synthetic_separable_accuracy_and_training() -> None:
    """Test that training a LinearHead on linearly separable synthetic features reaches >95% val accuracy."""
    rng = np.random.default_rng(42)

    # Generate 3 well-separated clusters in 16-D space
    n_per_class = 150
    dim = 16
    n_classes = 3

    centers = np.array(
        [
            [5.0] * dim,
            [-5.0] * dim,
            [0.0] * (dim // 2) + [10.0] * (dim // 2),
        ]
    )

    X_list = []
    y_list = []
    for c in range(n_classes):
        cluster = centers[c] + rng.normal(scale=0.5, size=(n_per_class, dim))
        X_list.append(cluster)
        y_list.append(np.full(n_per_class, c, dtype=np.int64))

    X = np.vstack(X_list).astype(np.float32)
    y = np.concatenate(y_list).astype(np.int64)

    # Stratified 80/20 train/val split
    indices = rng.permutation(len(X))
    X = X[indices]
    y = y[indices]

    split_idx = int(0.8 * len(X))
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    # Standardizer fit on train only
    std = Standardizer().fit(X_train)
    X_train_s = std.transform(X_train)
    X_val_s = std.transform(X_val)

    head = LinearHead(in_features=dim, num_classes=n_classes)
    trained_model, history = train_head(
        model=head,
        X_train=X_train_s,
        y_train=y_train,
        X_val=X_val_s,
        y_val=y_val,
        epochs=15,
        batch_size=32,
        lr=1e-2,
        weight_decay=1e-4,
        device="cpu",
        seed=42,
    )

    assert history["best_val_acc"] >= 0.95, f"Expected val accuracy >= 0.95, got {history['best_val_acc']}"
    assert history["best_val_macro_f1"] >= 0.95, f"Expected val macro-F1 >= 0.95, got {history['best_val_macro_f1']}"

    # Verify predict_probs
    probs = predict_probs(trained_model, X_val_s, device="cpu")
    assert probs.shape == (len(X_val), n_classes)
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(X_val)), rtol=1e-5)
    preds = probs.argmax(axis=1)
    acc = (preds == y_val).mean()
    assert acc >= 0.95


def test_save_and_load_head_round_trip(tmp_path: Path) -> None:
    """Test save_head and load_head round trip produces identical predictions and preserves metadata."""
    ckpt_path = tmp_path / "checkpoints" / "test_classifier.pt"
    classes = ["t_shirt", "jeans", "casual_shoes"]

    dim = 8
    num_classes = len(classes)
    head = LinearHead(in_features=dim, num_classes=num_classes)

    # Initialize with non-zero weights
    torch.manual_seed(123)
    nn.init.normal_(head.linear.weight)
    nn.init.zeros_(head.linear.bias)

    # Standardizer with mock stats
    std = Standardizer()
    std.mean = np.linspace(0.1, 0.8, dim, dtype=np.float32)
    std.scale = np.linspace(1.0, 2.0, dim, dtype=np.float32)

    save_head(
        path=ckpt_path,
        model=head,
        standardizer=std,
        classes=classes,
        backbone="facebook/dinov2-base",
        feature_type="cls",
        meta={"experiment": "test_run"},
    )

    assert ckpt_path.exists()

    bundle = load_head(ckpt_path, device="cpu")
    assert isinstance(bundle, ClassifierBundle)
    assert bundle.classes == classes
    assert bundle.backbone == "facebook/dinov2-base"
    assert bundle.feature_type == "cls"
    assert bundle.meta == {"experiment": "test_run"}
    assert bundle.standardizer is not None
    np.testing.assert_allclose(bundle.standardizer.mean, std.mean)
    np.testing.assert_allclose(bundle.standardizer.scale, std.scale)

    # Predictions must match identically
    x_test = np.random.default_rng(99).normal(size=(10, dim)).astype(np.float32)
    orig_probs = predict_probs(head, x_test, standardizer=std, device="cpu")
    loaded_probs = predict_probs(bundle.model, x_test, standardizer=bundle.standardizer, device="cpu")

    np.testing.assert_allclose(orig_probs, loaded_probs, atol=1e-6)


def test_classify_with_fake_backbone() -> None:
    """Test classify end-to-end inference using fake backbone and fake processor."""
    dim = 16
    classes = ["shirt", "jeans"]
    head = LinearHead(in_features=dim, num_classes=len(classes))
    # Give shirt higher logits for ones input
    with torch.no_grad():
        head.linear.weight.zero_()
        head.linear.bias.zero_()
        head.linear.weight[0, :] = 1.0  # shirt

    bundle = ClassifierBundle(
        {
            "model": head,
            "classes": classes,
            "standardizer": None,
            "feature_type": "cls",
            "backbone": "test-backbone",
        }
    )

    fake_backbone = FakeBackbone(hidden_dim=dim)
    fake_processor = FakeProcessor()

    img1 = Image.new("RGB", (100, 100), color="red")
    img2 = Image.new("RGB", (200, 150), color="blue")

    results = classify([img1, img2], fake_backbone, fake_processor, bundle, device="cpu")
    assert len(results) == 2
    for cat, conf in results:
        assert cat in classes
        assert 0.0 <= conf <= 1.0

    # Single image input test
    single_res = classify(img1, fake_backbone, fake_processor, bundle, device="cpu")
    assert len(single_res) == 1
    assert single_res[0][0] in classes
