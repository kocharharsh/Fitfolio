"""Unit tests for OutfitTransformer, baselines, and synthetic compatibility learning."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.optim as optim

from src.compatibility import (
    MeanPairwiseCosineBaseline,
    MLPCompatibilityBaseline,
    OutfitTransformer,
    load_checkpoint,
    save_checkpoint,
)


def test_padding_invariance() -> None:
    """Test (1): Adding padded rows does not change the compatibility score (to 1e-5)."""
    torch.manual_seed(42)
    dim_in = 64
    d_model = 32
    model = OutfitTransformer(
        dim_in=dim_in,
        d_model=d_model,
        nhead=2,
        num_layers=2,
        dropout=0.0,
    )
    model.eval()

    # Valid outfit with 3 items
    num_valid = 3
    valid_items = torch.randn(1, num_valid, dim_in)
    valid_slots = torch.tensor([[0, 1, 2]], dtype=torch.long)
    valid_mask = torch.zeros(1, num_valid, dtype=torch.bool)

    # Score on unpadded outfit
    score_unpadded = model.score(valid_items, slots=valid_slots, padding_mask=valid_mask)

    # Now pad to length 7 with 4 padded rows (zeros or arbitrary noise)
    padded_len = 7
    padded_items = torch.zeros(1, padded_len, dim_in)
    padded_items[:, :num_valid, :] = valid_items
    padded_items[:, num_valid:, :] = torch.randn(1, padded_len - num_valid, dim_in)  # even with noise!

    padded_slots = torch.zeros(1, padded_len, dtype=torch.long)
    padded_slots[:, :num_valid] = valid_slots
    padded_slots[:, num_valid:] = 7  # PAD_SLOT_ID

    padding_mask = torch.zeros(1, padded_len, dtype=torch.bool)
    padding_mask[:, num_valid:] = True

    score_padded = model.score(padded_items, slots=padded_slots, padding_mask=padding_mask)

    diff = torch.abs(score_unpadded - score_padded).item()
    assert diff < 1e-5, f"Padding invariance violated! Difference: {diff:.8f} >= 1e-5"


def test_permutation_invariance() -> None:
    """Test (2): Shuffling the item order does not change the compatibility score (to 1e-5)."""
    torch.manual_seed(42)
    dim_in = 64
    d_model = 32
    model = OutfitTransformer(
        dim_in=dim_in,
        d_model=d_model,
        nhead=2,
        num_layers=2,
        dropout=0.0,
    )
    model.eval()

    # Outfit with 5 items
    num_items = 5
    items = torch.randn(1, num_items, dim_in)
    slots = torch.tensor([[0, 1, 2, 4, 5]], dtype=torch.long)

    base_score = model.score(items, slots=slots).item()

    # Test multiple random permutations
    for perm_seed in (101, 202, 303, 404):
        g = torch.Generator().manual_seed(perm_seed)
        perm = torch.randperm(num_items, generator=g)

        perm_items = items[:, perm, :]
        perm_slots = slots[:, perm]

        perm_score = model.score(perm_items, slots=perm_slots).item()
        diff = abs(base_score - perm_score)
        assert diff < 1e-5, f"Permutation invariance violated for perm {perm}! Diff: {diff:.8f} >= 1e-5"


def test_learns_synthetic_cluster_rule() -> None:
    """Test (3): OutfitTransformer learns synthetic cluster rule to >90% AUC.

    Outfits whose items come from the same cluster are compatible (label 1);
    outfits whose items come from different clusters are incompatible (label 0).
    """
    torch.manual_seed(42)
    np.random.seed(42)

    dim_in = 32
    d_model = 32
    num_clusters = 3
    # Distinct well-separated cluster centers
    cluster_centers = torch.eye(num_clusters, dim_in) * 4.0

    def generate_outfit(is_positive: bool, outfit_len: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
        if is_positive:
            # All items from the same cluster
            c = np.random.randint(0, num_clusters)
            items = cluster_centers[c] + 0.2 * torch.randn(outfit_len, dim_in)
        else:
            # Items chosen from different clusters
            clusters = np.random.choice(num_clusters, size=outfit_len, replace=True)
            # Ensure at least two distinct clusters
            if len(set(clusters)) == 1:
                clusters[0] = (clusters[0] + 1) % num_clusters
            items = cluster_centers[clusters] + 0.2 * torch.randn(outfit_len, dim_in)
        slots = torch.randint(0, 6, (outfit_len,))
        return items, slots

    # Generate 400 train outfits (200 pos, 200 neg)
    train_x, train_slots, train_y = [], [], []
    for _ in range(200):
        pos_x, pos_s = generate_outfit(True)
        neg_x, neg_s = generate_outfit(False)
        train_x.extend([pos_x, neg_x])
        train_slots.extend([pos_s, neg_s])
        train_y.extend([1.0, 0.0])

    train_x_tensor = torch.stack(train_x)  # (400, 4, 32)
    train_slots_tensor = torch.stack(train_slots)  # (400, 4)
    train_y_tensor = torch.tensor(train_y, dtype=torch.float32)

    # Generate 200 test outfits (100 pos, 100 neg)
    test_x, test_slots, test_y = [], [], []
    for _ in range(100):
        pos_x, pos_s = generate_outfit(True)
        neg_x, neg_s = generate_outfit(False)
        test_x.extend([pos_x, neg_x])
        test_slots.extend([pos_s, neg_s])
        test_y.extend([1.0, 0.0])

    test_x_tensor = torch.stack(test_x)
    test_slots_tensor = torch.stack(test_slots)
    test_y_array = np.array(test_y)

    model = OutfitTransformer(
        dim_in=dim_in,
        d_model=d_model,
        nhead=2,
        num_layers=2,
        dropout=0.0,
    )
    optimizer = optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    # Train for 20 epochs
    model.train()
    batch_size = 64
    n_train = len(train_y)
    for epoch in range(20):
        perm = torch.randperm(n_train)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            b_x = train_x_tensor[idx]
            b_s = train_slots_tensor[idx]
            b_y = train_y_tensor[idx]

            optimizer.zero_grad()
            logits = model(b_x, slots=b_s)
            loss = criterion(logits, b_y)
            loss.backward()
            optimizer.step()

    # Evaluate test AUC
    model.eval()
    with torch.no_grad():
        test_preds = model.score(test_x_tensor, slots=test_slots_tensor).cpu().numpy()

    test_auc = roc_auc_score(test_y_array, test_preds)
    assert test_auc > 0.90, f"Synthetic rule learning failed to reach 90% AUC! Got {test_auc:.4f}"


def test_save_load_round_trip(tmp_path: Path) -> None:
    """Test (4): Save and load round trip with weights_only=True."""
    torch.manual_seed(42)
    dim_in = 64
    d_model = 32
    orig_model = OutfitTransformer(
        dim_in=dim_in,
        d_model=d_model,
        nhead=2,
        num_layers=2,
        dropout=0.1,
    )
    orig_model.eval()

    test_items = torch.randn(2, 4, dim_in)
    test_slots = torch.randint(0, 6, (2, 4))
    test_mask = torch.tensor([[False, False, False, False], [False, False, True, True]])

    with torch.no_grad():
        orig_scores = orig_model.score(test_items, slots=test_slots, padding_mask=test_mask)

    ckpt_file = tmp_path / "compatibility_test.pt"
    save_checkpoint(ckpt_file, orig_model, backbone="test_backbone")

    assert ckpt_file.exists()

    loaded_model = load_checkpoint(ckpt_file, device="cpu")
    assert loaded_model.dim_in == orig_model.dim_in
    assert loaded_model.d_model == orig_model.d_model
    assert loaded_model.num_layers == orig_model.num_layers

    with torch.no_grad():
        loaded_scores = loaded_model.score(test_items, slots=test_slots, padding_mask=test_mask)

    assert torch.allclose(orig_scores, loaded_scores, atol=1e-6)


def test_score_candidates_batching() -> None:
    """Test batch scoring of candidate outfits."""
    torch.manual_seed(42)
    dim_in = 32
    model = OutfitTransformer(dim_in=dim_in, d_model=16, nhead=2, num_layers=1)
    candidates = torch.randn(15, 3, dim_in)

    scores_all = model.score_candidates(candidates, batch_size=4)
    scores_single = model.score(candidates)

    assert scores_all.shape == (15,)
    assert torch.allclose(scores_all, scores_single, atol=1e-5)


def test_baselines_cosine_and_mlp() -> None:
    """Test baseline models (MeanPairwiseCosine and MLP)."""
    torch.manual_seed(42)
    dim_in = 32
    items = torch.randn(2, 3, dim_in)
    mask = torch.tensor([[False, False, False], [False, False, True]])

    # Cosine baseline
    cos_baseline = MeanPairwiseCosineBaseline()
    cos_scores = cos_baseline.score(items, padding_mask=mask)
    assert cos_scores.shape == (2,)
    assert torch.all(cos_scores >= -1.0001) and torch.all(cos_scores <= 1.0001)

    # MLP baseline
    mlp_baseline = MLPCompatibilityBaseline(dim_in=dim_in, hidden_dim=16)
    mlp_scores = mlp_baseline.score(items, padding_mask=mask)
    assert mlp_scores.shape == (2,)
    assert torch.all(mlp_scores >= 0.0) and torch.all(mlp_scores <= 1.0)
