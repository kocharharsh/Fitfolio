"""Outfit compatibility model (transformer over item embeddings) and baselines."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Standard Polyvore slots from configs/polyvore_slots.yaml
# Index 0..5: valid slots, index 6: unknown/unmapped slot, index 7: padding slot
SLOT_VOCAB: list[str] = [
    "top",
    "bottom",
    "outerwear",
    "full_body",
    "shoes",
    "accessory",
    "unknown",
    "pad",
]
SLOT_TO_ID: dict[str, int] = {slot: idx for idx, slot in enumerate(SLOT_VOCAB)}
UNKNOWN_SLOT_ID: int = SLOT_TO_ID["unknown"]
PAD_SLOT_ID: int = SLOT_TO_ID["pad"]


def slot_to_id(slot: str | None) -> int:
    """Convert slot name to integer ID."""
    if slot is None:
        return UNKNOWN_SLOT_ID
    return SLOT_TO_ID.get(slot, UNKNOWN_SLOT_ID)


class OutfitTransformer(nn.Module):
    """Transformer encoder for outfit compatibility scoring over unordered item sets.

    Item embeddings (dim D) -> Linear to d_model (256) + learned slot embedding.
    A learnable CLS token is prepended to the sequence.
    TransformerEncoder (norm_first=True, batch_first=True) with key-padding mask.
    No positional encoding (items are an unordered set).
    Output: a single logit predicted from the CLS token output representation.
    """

    def __init__(
        self,
        dim_in: int = 768,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
        use_slot_embeddings: bool = True,
        num_slots: int = len(SLOT_VOCAB),
    ) -> None:
        super().__init__()
        self.dim_in = dim_in
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward or (4 * d_model)
        self.dropout = dropout
        self.use_slot_embeddings = use_slot_embeddings
        self.num_slots = num_slots

        # Item projection: D -> d_model
        self.input_proj = nn.Linear(dim_in, d_model)

        # Optional learned slot embeddings
        if self.use_slot_embeddings:
            self.slot_embedding = nn.Embedding(num_slots, d_model)
        else:
            self.slot_embedding = None

        # Learnable CLS token prepended at position 0
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=dropout,
            activation="relu",
            norm_first=True,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Prediction head: outputs a single logit from the CLS output token
        self.head = nn.Linear(d_model, 1)

    def forward(
        self,
        item_embeddings: torch.Tensor,
        slots: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute compatibility logits for a batch of outfits.

        Args:
            item_embeddings: Tensor of shape (B, S, dim_in).
            slots: Optional integer Tensor of shape (B, S) containing slot IDs.
            padding_mask: Optional boolean Tensor of shape (B, S) where True indicates
                padded / dummy item positions that should be ignored.

        Returns:
            Logits Tensor of shape (B,).
        """
        b, s, _ = item_embeddings.shape

        # 1. Project item embeddings to d_model
        x = self.input_proj(item_embeddings)  # (B, S, d_model)

        # 2. Add slot embeddings if enabled and provided
        if self.use_slot_embeddings and self.slot_embedding is not None and slots is not None:
            x = x + self.slot_embedding(slots)

        # 3. Prepend CLS token
        cls_tokens = self.cls_token.expand(b, -1, -1)  # (B, 1, d_model)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, 1 + S, d_model)

        # 4. Construct key padding mask including CLS token (never masked)
        if padding_mask is not None:
            cls_mask = torch.zeros((b, 1), dtype=torch.bool, device=x.device)
            full_mask = torch.cat([cls_mask, padding_mask.to(dtype=torch.bool)], dim=1)  # (B, 1 + S)
        else:
            full_mask = None

        # 5. Transformer encoder pass
        out = self.encoder(x, src_key_padding_mask=full_mask)  # (B, 1 + S, d_model)

        # 6. Extract CLS representation and project to logit
        cls_out = out[:, 0, :]  # (B, d_model)
        logits = self.head(cls_out).squeeze(-1)  # (B,)
        return logits

    @torch.no_grad()
    def score(
        self,
        item_embeddings: torch.Tensor,
        slots: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute compatibility probabilities for one or more outfits.

        Args:
            item_embeddings: (B, S, dim_in) or (S, dim_in).
            slots: Optional slot IDs matching item_embeddings dimensions.
            padding_mask: Optional boolean padding mask.

        Returns:
            Probability Tensor of shape (B,) or (1,).
        """
        was_training = self.training
        self.eval()
        try:
            if item_embeddings.ndim == 2:
                item_embeddings = item_embeddings.unsqueeze(0)
                if slots is not None and slots.ndim == 1:
                    slots = slots.unsqueeze(0)
                if padding_mask is not None and padding_mask.ndim == 1:
                    padding_mask = padding_mask.unsqueeze(0)

            logits = self.forward(item_embeddings, slots=slots, padding_mask=padding_mask)
            return torch.sigmoid(logits)
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def score_candidates(
        self,
        candidate_item_embeddings: torch.Tensor,
        candidate_slots: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        batch_size: int = 256,
    ) -> torch.Tensor:
        """Batch scoring for many candidate outfits.

        Args:
            candidate_item_embeddings: (N, S, dim_in).
            candidate_slots: Optional (N, S) slot IDs.
            padding_mask: Optional (N, S) boolean mask.
            batch_size: Inference mini-batch size.

        Returns:
            Probability Tensor of shape (N,).
        """
        was_training = self.training
        self.eval()
        try:
            n = candidate_item_embeddings.shape[0]
            scores: list[torch.Tensor] = []

            for i in range(0, n, batch_size):
                b_embs = candidate_item_embeddings[i : i + batch_size]
                b_slots = candidate_slots[i : i + batch_size] if candidate_slots is not None else None
                b_mask = padding_mask[i : i + batch_size] if padding_mask is not None else None

                logits = self.forward(b_embs, slots=b_slots, padding_mask=b_mask)
                scores.append(torch.sigmoid(logits))

            return torch.cat(scores, dim=0) if scores else torch.empty(0, device=candidate_item_embeddings.device)
        finally:
            if was_training:
                self.train()


class MeanPairwiseCosineBaseline(nn.Module):
    """Zero-parameter baseline: mean pairwise cosine similarity between outfit items."""

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        item_embeddings: torch.Tensor,
        slots: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute mean pairwise cosine similarity for each outfit in batch.

        Assumes item embeddings are L2-normalized or computes cosine directly.
        Returns similarity scores in [-1, 1] mapped to probabilities or raw scores.
        """
        # Normalize items along embedding dimension
        normed = F.normalize(item_embeddings, p=2, dim=-1)  # (B, S, D)
        b, s, _ = normed.shape

        sim_matrix = torch.bmm(normed, normed.transpose(1, 2))  # (B, S, S)

        # Exclude self-similarity diagonal
        eye = torch.eye(s, device=item_embeddings.device, dtype=torch.bool).unsqueeze(0).expand(b, -1, -1)
        valid_pairs = ~eye

        if padding_mask is not None:
            # Mask out any pair where either item is padded
            # padding_mask is (B, S), True means padded
            item_valid = ~padding_mask.to(dtype=torch.bool)  # True = valid item
            pair_valid = item_valid.unsqueeze(2) & item_valid.unsqueeze(1)  # (B, S, S)
            valid_pairs = valid_pairs & pair_valid

        # Mask similarity matrix
        sim_matrix = sim_matrix * valid_pairs.float()
        pair_counts = valid_pairs.sum(dim=(1, 2)).clamp(min=1)  # (B,)
        mean_sim = sim_matrix.sum(dim=(1, 2)) / pair_counts  # (B,)
        return mean_sim

    @torch.no_grad()
    def score(
        self,
        item_embeddings: torch.Tensor,
        slots: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return cosine similarity scores (higher = more compatible)."""
        if item_embeddings.ndim == 2:
            item_embeddings = item_embeddings.unsqueeze(0)
            if padding_mask is not None and padding_mask.ndim == 1:
                padding_mask = padding_mask.unsqueeze(0)
        return self.forward(item_embeddings, slots=slots, padding_mask=padding_mask)

    @torch.no_grad()
    def score_candidates(
        self,
        candidate_item_embeddings: torch.Tensor,
        candidate_slots: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        batch_size: int = 512,
    ) -> torch.Tensor:
        """Batch score candidates."""
        n = candidate_item_embeddings.shape[0]
        scores: list[torch.Tensor] = []
        for i in range(0, n, batch_size):
            b_embs = candidate_item_embeddings[i : i + batch_size]
            b_mask = padding_mask[i : i + batch_size] if padding_mask is not None else None
            scores.append(self.forward(b_embs, padding_mask=b_mask))
        return torch.cat(scores, dim=0) if scores else torch.empty(0, device=candidate_item_embeddings.device)


class MLPCompatibilityBaseline(nn.Module):
    """MLP baseline on mean-pooled item embeddings."""

    def __init__(self, dim_in: int = 768, hidden_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.dim_in = dim_in
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(dim_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        item_embeddings: torch.Tensor,
        slots: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mean pool valid items and predict logit."""
        if padding_mask is not None:
            mask = (~padding_mask.to(dtype=torch.bool)).unsqueeze(-1).float()  # (B, S, 1)
            sum_emb = (item_embeddings * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1.0)
            mean_emb = sum_emb / counts
        else:
            mean_emb = item_embeddings.mean(dim=1)

        logits = self.net(mean_emb).squeeze(-1)
        return logits

    @torch.no_grad()
    def score(
        self,
        item_embeddings: torch.Tensor,
        slots: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return compatibility probabilities."""
        was_training = self.training
        self.eval()
        try:
            if item_embeddings.ndim == 2:
                item_embeddings = item_embeddings.unsqueeze(0)
                if padding_mask is not None and padding_mask.ndim == 1:
                    padding_mask = padding_mask.unsqueeze(0)
            return torch.sigmoid(self.forward(item_embeddings, slots=slots, padding_mask=padding_mask))
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def score_candidates(
        self,
        candidate_item_embeddings: torch.Tensor,
        candidate_slots: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        batch_size: int = 512,
    ) -> torch.Tensor:
        """Batch score candidates."""
        was_training = self.training
        self.eval()
        try:
            n = candidate_item_embeddings.shape[0]
            scores: list[torch.Tensor] = []
            for i in range(0, n, batch_size):
                b_embs = candidate_item_embeddings[i : i + batch_size]
                b_mask = padding_mask[i : i + batch_size] if padding_mask is not None else None
                logits = self.forward(b_embs, padding_mask=b_mask)
                scores.append(torch.sigmoid(logits))
            return torch.cat(scores, dim=0) if scores else torch.empty(0, device=candidate_item_embeddings.device)
        finally:
            if was_training:
                self.train()


def save_checkpoint(
    checkpoint_path: str | Path,
    model: OutfitTransformer,
    backbone: str = "facebook/dinov2-base",
    slot_vocab: Sequence[str] = SLOT_VOCAB,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    """Save model checkpoint with weights_only=True compatible contents."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint: dict[str, Any] = {
        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "config": {
            "dim_in": model.dim_in,
            "d_model": model.d_model,
            "nhead": model.nhead,
            "num_layers": model.num_layers,
            "dim_feedforward": model.dim_feedforward,
            "dropout": model.dropout,
            "use_slot_embeddings": model.use_slot_embeddings,
            "num_slots": model.num_slots,
        },
        "backbone": backbone,
        "feature_type": "cls",
        "slot_vocab": list(slot_vocab),
        "created_date": datetime.now(timezone.utc).isoformat(),
    }
    if extra_meta:
        checkpoint.update(extra_meta)

    torch.save(checkpoint, path)
    logger.info("Saved compatibility model checkpoint to %s", path)


def load_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
) -> OutfitTransformer:
    """Load OutfitTransformer from checkpoint using weights_only=True."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {path}")

    if device is None:
        device_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device_obj = torch.device(device)

    raw = torch.load(path, map_location=device_obj, weights_only=True)
    cfg = raw.get("config", {})

    model = OutfitTransformer(
        dim_in=cfg.get("dim_in", 768),
        d_model=cfg.get("d_model", 256),
        nhead=cfg.get("nhead", 4),
        num_layers=cfg.get("num_layers", 4),
        dim_feedforward=cfg.get("dim_feedforward", 1024),
        dropout=cfg.get("dropout", 0.1),
        use_slot_embeddings=cfg.get("use_slot_embeddings", True),
        num_slots=cfg.get("num_slots", len(SLOT_VOCAB)),
    )
    model.load_state_dict(raw["model_state_dict"])
    model.to(device_obj)
    model.eval()
    return model
