"""Test suite for Fitfolio ML FastAPI service."""
import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

from service.config import Settings
from service.main import create_app
from service.registry import registry
from service.schemas import (
    EmbedResponse,
    HealthResponse,
    RandomOutfitResponse,
    ScoreOutfitsResponse,
    TagResponse,
)
from src.classifier import ClassifierBundle, LinearHead, save_head


class FakeBackbone(nn.Module):
    """Tiny fake vision backbone for testing without downloading real models."""

    def __init__(self, hidden_dim: int = 16, num_register_tokens: int = 0) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_dim,
            num_register_tokens=num_register_tokens,
            patch_size=14,
        )
        self.hidden_dim = hidden_dim
        self.num_register_tokens = num_register_tokens
        self.dummy_param = nn.Parameter(torch.zeros(1))

    def forward(self, pixel_values: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
        b = pixel_values.shape[0]
        num_patches = 16
        seq_len = 1 + self.num_register_tokens + num_patches
        tokens = torch.zeros(b, seq_len, self.hidden_dim, dtype=torch.float32)
        tokens[:, 0, :] = 1.0
        if self.num_register_tokens > 0:
            tokens[:, 1 : 1 + self.num_register_tokens, :] = 99.0
        tokens[:, 1 + self.num_register_tokens :, :] = 2.0
        return SimpleNamespace(last_hidden_state=tokens)


class FakeProcessor:
    """Tiny fake processor returning dummy pixel values tensor."""

    def __call__(
        self,
        images: list[Image.Image] | Image.Image,
        return_tensors: str = "pt",
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        b = len(images) if isinstance(images, list) else 1
        return {"pixel_values": torch.zeros(b, 3, 224, 224, dtype=torch.float32)}


@pytest.fixture(autouse=True)
def isolate_registry(monkeypatch: pytest.MonkeyPatch):
    """Ensure registry and environment isolation before and after every test."""
    registry.clear()
    monkeypatch.setenv("FITFOLIO_PRELOAD", "false")
    yield
    registry.clear()


@pytest.fixture
def mock_client() -> TestClient:
    """FastAPI TestClient in default mock mode."""
    settings = Settings()
    settings.MOCK = True
    app = create_app(settings)
    return TestClient(app)


@pytest.fixture
def real_client_no_models(tmp_path: Path) -> TestClient:
    """FastAPI TestClient in real mode with no models loaded."""
    settings = Settings()
    settings.MOCK = False
    settings.PRELOAD = False
    settings.CHECKPOINT_DIR = str(tmp_path)
    settings.CLASSIFIER_PATH = str(tmp_path / "nonexistent_classifier.pt")
    settings.COMPATIBILITY_PATH = str(tmp_path / "nonexistent_compat.pt")
    settings.BACKBONE = str(tmp_path / "nonexistent_backbone")
    settings.BG_MODEL = "nonexistent_bg_model"
    app = create_app(settings)
    return TestClient(app)


@pytest.fixture
def sample_image_bytes() -> bytes:
    """Create a valid PNG image in memory."""
    buf = io.BytesIO()
    img = Image.new("RGBA", (100, 100), (255, 0, 0, 255))
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def sample_jpeg_bytes() -> bytes:
    """Create a valid JPEG image in memory."""
    buf = io.BytesIO()
    img = Image.new("RGB", (100, 100), (0, 255, 0))
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def fake_classifier_bundle() -> ClassifierBundle:
    """Create a fake ClassifierBundle with 5 categories from categories.yaml."""
    classes = ["t_shirt", "jeans", "casual_shoes", "dress", "jacket"]
    in_features = 32  # 16 cls + 16 mean
    head = LinearHead(in_features=in_features, num_classes=len(classes))
    with torch.no_grad():
        head.linear.weight.zero_()
        # Biases ensure class 0 (t_shirt) is top, class 1 (jeans) second, class 2 (casual_shoes) third
        head.linear.bias.copy_(torch.tensor([5.0, 3.0, 1.0, 0.0, -1.0]))
    head.eval()

    return ClassifierBundle(
        {
            "model": head,
            "standardizer": None,
            "classes": classes,
            "backbone": "facebook/dinov2-base",
            "feature_type": "cls+mean",
            "meta": {},
        }
    )


# ---------------------------------------------------------
# GET /health
# ---------------------------------------------------------
def test_health_mock_mode(mock_client: TestClient):
    """GET /health returns 200 with status=ok, mock=True, and valid device."""
    resp = mock_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    validated = HealthResponse.model_validate(data)
    assert validated.status == "ok"
    assert validated.mock is True
    assert validated.device in ("cuda", "cpu")
    assert validated.models.classifier is False
    assert validated.models.compatibility is False


def test_health_real_mode_reports_loaded_state(fake_classifier_bundle: ClassifierBundle):
    """GET /health reports actual loaded state of models in real mode."""
    settings = Settings()
    settings.MOCK = False
    settings.PRELOAD = False
    app = create_app(settings)
    client = TestClient(app)

    # Initially empty
    resp1 = client.get("/health")
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert data1["mock"] is False
    assert data1["models"]["backbone"] is None
    assert data1["models"]["classifier"] is False

    # Inject fakes
    registry.set_backbone(FakeBackbone(hidden_dim=16), FakeProcessor())
    registry.set_classifier(fake_classifier_bundle)

    resp2 = client.get("/health")
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["models"]["backbone"] == settings.BACKBONE
    assert data2["models"]["classifier"] is True

    registry.clear()


# ---------------------------------------------------------
# POST /remove_background
# ---------------------------------------------------------
class FakeRemover:
    """Fake remover implementation for service endpoint testing."""

    def remove(self, pil_image: Image.Image) -> Image.Image:
        out = Image.new("RGBA", pil_image.size, (0, 0, 0, 0))
        w, h = pil_image.size
        # Center half is opaque red, outer border is transparent
        center = Image.new("RGBA", (w // 2, h // 2), (255, 0, 0, 255))
        out.paste(center, (w // 4, h // 4))
        return out


def test_remove_background_happy_path(mock_client: TestClient, sample_image_bytes: bytes, sample_jpeg_bytes: bytes):
    """POST /remove_background in mock mode returns the input image as a PNG."""
    # Transparent
    resp = mock_client.post(
        "/remove_background?background=transparent",
        files={"file": ("garment.png", sample_image_bytes, "image/png")},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    img = Image.open(io.BytesIO(resp.content))
    assert img.format == "PNG"

    # White
    resp_white = mock_client.post(
        "/remove_background?background=white",
        files={"file": ("garment.png", sample_image_bytes, "image/png")},
    )
    assert resp_white.status_code == 200
    assert resp_white.headers["content-type"] == "image/png"
    img_white = Image.open(io.BytesIO(resp_white.content))
    assert img_white.format == "PNG"

    # Input JPEG is returned converted to PNG in mock mode
    resp_jpeg = mock_client.post(
        "/remove_background?background=transparent",
        files={"file": ("garment.jpg", sample_jpeg_bytes, "image/jpeg")},
    )
    assert resp_jpeg.status_code == 200
    assert resp_jpeg.headers["content-type"] == "image/png"
    img_from_jpeg = Image.open(io.BytesIO(resp_jpeg.content))
    assert img_from_jpeg.format == "PNG"


def test_remove_background_real_with_fake_remover(sample_image_bytes: bytes):
    """POST /remove_background with injected fake Remover in real mode (MOCK=False)."""
    settings = Settings()
    settings.MOCK = False
    settings.PRELOAD = False
    registry.set_bg_remover(FakeRemover())

    app = create_app(settings)
    client = TestClient(app)

    # background=transparent -> returns PNG with alpha channel
    resp_trans = client.post(
        "/remove_background?background=transparent",
        files={"file": ("test.png", sample_image_bytes, "image/png")},
    )
    assert resp_trans.status_code == 200
    assert resp_trans.headers["content-type"] == "image/png"
    img_trans = Image.open(io.BytesIO(resp_trans.content))
    assert img_trans.format == "PNG"
    assert img_trans.mode == "RGBA"
    # Corner pixel is transparent (alpha = 0)
    assert img_trans.getpixel((0, 0))[3] == 0
    # Center pixel is opaque red (alpha = 255)
    w, h = img_trans.size
    assert img_trans.getpixel((w // 2, h // 2)) == (255, 0, 0, 255)

    # background=white -> returns PNG composited on white
    resp_white = client.post(
        "/remove_background?background=white",
        files={"file": ("test.png", sample_image_bytes, "image/png")},
    )
    assert resp_white.status_code == 200
    assert resp_white.headers["content-type"] == "image/png"
    img_white = Image.open(io.BytesIO(resp_white.content))
    assert img_white.format == "PNG"
    # Corner pixel is now pure white
    assert img_white.getpixel((0, 0))[:3] == (255, 255, 255)
    # Center pixel is unchanged red
    assert img_white.getpixel((w // 2, h // 2))[:3] == (255, 0, 0)

    registry.clear()


def test_remove_background_invalid_query_param(mock_client: TestClient, sample_image_bytes: bytes):
    """Invalid background query param returns 400 BAD_REQUEST."""
    resp = mock_client.post(
        "/remove_background?background=neon_pink",
        files={"file": ("garment.png", sample_image_bytes, "image/png")},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "BAD_REQUEST"


# ---------------------------------------------------------
# POST /tag (Mock & Real)
# ---------------------------------------------------------
def test_tag_happy_path(mock_client: TestClient, sample_jpeg_bytes: bytes):
    """POST /tag in mock mode returns deterministic tags conforming to schema."""
    resp = mock_client.post(
        "/tag",
        files={"file": ("test.jpg", sample_jpeg_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    data = resp.json()
    validated = TagResponse.model_validate(data)
    assert validated.category == "jeans"
    assert validated.label == "Jeans"
    assert validated.slot == "bottom"
    assert validated.confidence == 0.93
    assert validated.needs_review is False
    assert len(validated.top_k) >= 1
    assert len(validated.colors) >= 1
    assert validated.colors[0].name == "navy"


def test_real_tag_with_injected_fakes(
    fake_classifier_bundle: ClassifierBundle, sample_jpeg_bytes: bytes
):
    """POST /tag with real pipeline using injected fake models produces valid response."""
    settings = Settings()
    settings.MOCK = False
    settings.TAG_CONFIDENCE_THRESHOLD = 0.6
    registry.clear()
    registry.set_backbone(FakeBackbone(hidden_dim=16), FakeProcessor())
    registry.set_classifier(fake_classifier_bundle)

    app = create_app(settings)
    client = TestClient(app)

    resp = client.post("/tag", files={"file": ("garment.jpg", sample_jpeg_bytes, "image/jpeg")})
    assert resp.status_code == 200
    data = resp.json()
    validated = TagResponse.model_validate(data)

    assert validated.category == "t_shirt"
    assert validated.label == "T-shirt"
    assert validated.slot == "top"
    assert validated.confidence > 0.8
    assert validated.needs_review is False
    assert len(validated.top_k) == 3
    assert validated.top_k[0].category == "t_shirt"
    assert validated.top_k[1].category == "jeans"
    assert validated.top_k[2].category == "casual_shoes"
    # Colors field contains extracted dominant colors
    assert len(validated.colors) >= 1
    assert validated.colors[0].name == "green"
    assert validated.colors[0].share == 1.0

    registry.clear()


def test_real_tag_threshold_logic(
    fake_classifier_bundle: ClassifierBundle, sample_jpeg_bytes: bytes
):
    """POST /tag sets needs_review = True when confidence < threshold, False otherwise."""
    settings = Settings()
    settings.MOCK = False
    registry.clear()
    registry.set_backbone(FakeBackbone(hidden_dim=16), FakeProcessor())
    registry.set_classifier(fake_classifier_bundle)

    # When threshold is low (0.5), confidence (~0.84) >= threshold -> needs_review is False
    settings.TAG_CONFIDENCE_THRESHOLD = 0.5
    app1 = create_app(settings)
    client1 = TestClient(app1)
    resp1 = client1.post("/tag", files={"file": ("garment.jpg", sample_jpeg_bytes, "image/jpeg")})
    assert resp1.status_code == 200
    assert resp1.json()["needs_review"] is False

    # When threshold is high (0.95), confidence (~0.84) < threshold -> needs_review is True
    settings.TAG_CONFIDENCE_THRESHOLD = 0.95
    app2 = create_app(settings)
    client2 = TestClient(app2)
    resp2 = client2.post("/tag", files={"file": ("garment.jpg", sample_jpeg_bytes, "image/jpeg")})
    assert resp2.status_code == 200
    assert resp2.json()["needs_review"] is True

    registry.clear()


def test_real_tag_missing_checkpoint_returns_503(tmp_path: Path, sample_jpeg_bytes: bytes):
    """POST /tag returns 503 MODEL_UNAVAILABLE if checkpoint file is missing."""
    settings = Settings()
    settings.MOCK = False
    settings.PRELOAD = False
    settings.CHECKPOINT_DIR = str(tmp_path)
    settings.CLASSIFIER_PATH = str(tmp_path / "nonexistent_classifier.pt")
    registry.set_backbone(FakeBackbone(hidden_dim=16), FakeProcessor())

    app = create_app(settings)
    client = TestClient(app)

    resp = client.post("/tag", files={"file": ("garment.jpg", sample_jpeg_bytes, "image/jpeg")})
    assert resp.status_code == 503
    err = resp.json()["error"]
    assert err["code"] == "MODEL_UNAVAILABLE"
    assert "not found" in err["message"]


def test_real_tag_mismatched_backbone_returns_503(
    tmp_path: Path, fake_classifier_bundle: ClassifierBundle, sample_jpeg_bytes: bytes
):
    """POST /tag returns 503 MODEL_UNAVAILABLE if checkpoint backbone name differs from FITFOLIO_BACKBONE."""
    ckpt_file = tmp_path / "classifier_mismatched.pt"
    save_head(
        path=ckpt_file,
        model=fake_classifier_bundle.model,
        standardizer=None,
        classes=fake_classifier_bundle.classes,
        backbone="other-vision-backbone",  # Different from configured backbone
        feature_type="cls+mean",
    )

    settings = Settings()
    settings.MOCK = False
    settings.PRELOAD = False
    settings.CHECKPOINT_DIR = str(tmp_path)
    settings.CLASSIFIER_PATH = str(ckpt_file)
    settings.BACKBONE = "facebook/dinov2-base"
    registry.set_backbone(FakeBackbone(hidden_dim=16), FakeProcessor())

    app = create_app(settings)
    client = TestClient(app)

    resp = client.post("/tag", files={"file": ("garment.jpg", sample_jpeg_bytes, "image/jpeg")})
    assert resp.status_code == 503
    err = resp.json()["error"]
    assert err["code"] == "MODEL_UNAVAILABLE"
    assert "differs from FITFOLIO_BACKBONE" in err["message"]

    registry.clear()


# ---------------------------------------------------------
# POST /embed (Mock & Real)
# ---------------------------------------------------------
def test_embed_happy_path(mock_client: TestClient, sample_image_bytes: bytes):
    """POST /embed in mock mode returns 768-dim embedding conforming to schema."""
    resp = mock_client.post(
        "/embed",
        files={"file": ("test.png", sample_image_bytes, "image/png")},
    )
    assert resp.status_code == 200
    data = resp.json()
    validated = EmbedResponse.model_validate(data)
    assert validated.dim == 768
    assert len(validated.embedding) == 768
    assert validated.model == "facebook/dinov2-base"

    resp2 = mock_client.post(
        "/embed",
        files={"file": ("test.png", sample_image_bytes, "image/png")},
    )
    assert resp2.json()["embedding"] == data["embedding"]


def test_real_embed_unit_norm(tmp_path: Path, sample_image_bytes: bytes):
    """POST /embed in real mode produces canonical L2-normalized unit-norm embeddings."""
    dim = 16
    settings = Settings()
    settings.MOCK = False
    settings.PRELOAD = False
    settings.CHECKPOINT_DIR = str(tmp_path)
    settings.BACKBONE = "test-backbone"
    registry.set_backbone(FakeBackbone(hidden_dim=dim), FakeProcessor())

    app = create_app(settings)
    client = TestClient(app)

    resp = client.post("/embed", files={"file": ("garment.png", sample_image_bytes, "image/png")})
    assert resp.status_code == 200
    data = resp.json()
    validated = EmbedResponse.model_validate(data)

    assert validated.dim == dim
    assert len(validated.embedding) == dim
    assert validated.model == "test-backbone"

    # Verify canonical embedding is unit-norm (L2 norm == 1.0)
    vec = np.array(validated.embedding, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    assert pytest.approx(norm, abs=1e-4) == 1.0

    registry.clear()


# ---------------------------------------------------------
# POST /score_outfits
# ---------------------------------------------------------
def test_score_outfits_happy_path(mock_client: TestClient):
    """POST /score_outfits returns scores and reasons in candidate order."""
    payload = {
        "items": [
            {"id": 1, "slot": "top", "embedding": [0.1] * 768, "colors": ["navy"]},
            {"id": 2, "slot": "bottom", "embedding": [-0.1] * 768, "colors": ["black"]},
            {"id": 3, "slot": "shoes", "embedding": [0.05] * 768, "colors": ["white"]},
        ],
        "candidates": [[1, 2, 3], [1, 2]],
    }
    resp = mock_client.post("/score_outfits", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    validated = ScoreOutfitsResponse.model_validate(data)
    assert len(validated.scores) == 2
    assert len(validated.reasons) == 2
    for sc in validated.scores:
        assert 0.0 <= sc <= 1.0


# ---------------------------------------------------------
# POST /random_outfit
# ---------------------------------------------------------
def test_random_outfit_happy_path(mock_client: TestClient):
    """POST /random_outfit returns valid outfits respecting locked items and constraints."""
    payload = {
        "items": [
            {
                "id": 10,
                "category": "t_shirt",
                "slot": "top",
                "embedding": [0.0] * 8,
                "colors": ["blue"],
                "occasions": ["casual"],
                "seasons": ["summer"],
                "styles": ["streetwear"],
            },
            {
                "id": 20,
                "category": "jeans",
                "slot": "bottom",
                "embedding": [0.0] * 8,
                "colors": ["navy"],
                "occasions": [],
                "seasons": [],
                "styles": [],
            },
            {
                "id": 30,
                "category": "casual_shoes",
                "slot": "shoes",
                "embedding": [0.0] * 8,
                "colors": ["white"],
                "occasions": ["casual"],
                "seasons": ["summer"],
                "styles": ["streetwear"],
            },
        ],
        "locked_ids": [10],
        "constraints": {"occasion": "casual", "season": "summer", "style": "streetwear"},
        "mode": "random",
        "n": 3,
        "seed": 42,
    }
    resp = mock_client.post("/random_outfit", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    validated = RandomOutfitResponse.model_validate(data)
    assert len(validated.outfits) > 0
    for out in validated.outfits:
        assert 10 in out.item_ids
        assert len(out.item_ids) >= 1
        assert out.score >= 0.0


def test_score_outfits_unknown_id_returns_400(mock_client: TestClient):
    """POST /score_outfits returns 400 BAD_REQUEST when candidates reference unknown item IDs."""
    payload = {
        "items": [
            {"id": 1, "slot": "top", "embedding": [0.1] * 16, "colors": ["navy"]},
        ],
        "candidates": [[1, 999]],
    }
    resp = mock_client.post("/score_outfits", json=payload)
    assert resp.status_code == 400
    err = resp.json()["error"]
    assert err["code"] == "BAD_REQUEST"
    assert "999" in err["message"]


def test_score_outfits_real_mode():
    """POST /score_outfits in real mode computes scores using loaded compatibility model."""
    from tests.test_generator import FakeCompatibilityModel

    settings = Settings()
    settings.MOCK = False
    registry.clear()
    registry.set_compatibility(FakeCompatibilityModel(dim_in=8))

    app = create_app(settings)
    client = TestClient(app)

    payload = {
        "items": [
            {"id": 1, "slot": "top", "embedding": [0.2] * 8, "colors": ["navy"]},
            {"id": 2, "slot": "bottom", "embedding": [-0.1] * 8, "colors": ["black"]},
            {"id": 3, "slot": "shoes", "embedding": [0.05] * 8, "colors": ["white"]},
        ],
        "candidates": [[1, 2, 3], [1, 2]],
    }
    resp = client.post("/score_outfits", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    validated = ScoreOutfitsResponse.model_validate(data)
    assert len(validated.scores) == 2
    assert len(validated.reasons) == 2
    for sc in validated.scores:
        assert 0.0 <= sc <= 1.0

    registry.clear()


def test_random_outfit_real_mode():
    """POST /random_outfit in real mode generates outfits with reasons and scores."""
    from tests.test_generator import FakeCompatibilityModel

    settings = Settings()
    settings.MOCK = False
    registry.clear()
    registry.set_compatibility(FakeCompatibilityModel(dim_in=8))

    app = create_app(settings)
    client = TestClient(app)

    payload = {
        "items": [
            {
                "id": 1,
                "category": "t_shirt",
                "slot": "top",
                "embedding": [0.1] * 8,
                "colors": ["blue"],
                "occasions": ["casual"],
                "seasons": [],
                "styles": [],
            },
            {
                "id": 2,
                "category": "jeans",
                "slot": "bottom",
                "embedding": [0.2] * 8,
                "colors": ["black"],
                "occasions": [],
                "seasons": [],
                "styles": [],
            },
            {
                "id": 3,
                "category": "casual_shoes",
                "slot": "shoes",
                "embedding": [0.3] * 8,
                "colors": ["white"],
                "occasions": ["casual"],
                "seasons": [],
                "styles": [],
            },
        ],
        "locked_ids": [1],
        "constraints": {"occasion": "casual"},
        "mode": "top",
        "n": 2,
        "seed": 42,
    }
    resp = client.post("/random_outfit", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    validated = RandomOutfitResponse.model_validate(data)
    assert len(validated.outfits) == 1
    assert 1 in validated.outfits[0].item_ids
    assert "Neutral base with one accent colour" in validated.outfits[0].reasons
    assert "Complete outfit: top, bottom and shoes" in validated.outfits[0].reasons

    registry.clear()


# ---------------------------------------------------------
# Invalid Image and Upload Errors
# ---------------------------------------------------------
def test_upload_corrupt_image(mock_client: TestClient):
    """Uploading non-image corrupted bytes returns 400 INVALID_IMAGE."""
    resp = mock_client.post(
        "/tag",
        files={"file": ("corrupt.png", b"this is not an image", "image/png")},
    )
    assert resp.status_code == 400
    err = resp.json()["error"]
    assert err["code"] == "INVALID_IMAGE"


def test_upload_unsupported_content_type(mock_client: TestClient):
    """Uploading unsupported MIME type returns 400 INVALID_IMAGE."""
    resp = mock_client.post(
        "/embed",
        files={"file": ("doc.pdf", b"%PDF-1.4 fake content", "application/pdf")},
    )
    assert resp.status_code == 400
    err = resp.json()["error"]
    assert err["code"] == "INVALID_IMAGE"


def test_upload_file_too_large(tmp_path):
    """Uploading file exceeding MAX_UPLOAD_MB returns 413 FILE_TOO_LARGE."""
    custom_settings = Settings()
    custom_settings.MOCK = True
    custom_settings.MAX_UPLOAD_MB = 1
    app = create_app(custom_settings)
    client = TestClient(app)

    large_bytes = b"0" * int(1.5 * 1024 * 1024)
    resp = client.post(
        "/tag",
        files={"file": ("large.png", large_bytes, "image/png")},
    )
    assert resp.status_code == 413
    err = resp.json()["error"]
    assert err["code"] == "FILE_TOO_LARGE"


def test_invalid_json_body_returns_400(mock_client: TestClient):
    """Malformed request body or validation failure returns 400 BAD_REQUEST (not 422)."""
    resp = mock_client.post("/score_outfits", json={"invalid": "structure"})
    assert resp.status_code == 400
    err = resp.json()["error"]
    assert err["code"] == "BAD_REQUEST"


# ---------------------------------------------------------
# Real mode without models -> 503 MODEL_UNAVAILABLE
# ---------------------------------------------------------
def test_real_mode_without_models_returns_503(
    real_client_no_models: TestClient, sample_image_bytes: bytes
):
    """In real mode (MOCK=false) uninitialized/missing models return 503 MODEL_UNAVAILABLE."""
    # /remove_background
    resp1 = real_client_no_models.post(
        "/remove_background",
        files={"file": ("test.png", sample_image_bytes, "image/png")},
    )
    assert resp1.status_code == 503
    assert resp1.json()["error"]["code"] == "MODEL_UNAVAILABLE"

    # /tag
    resp2 = real_client_no_models.post(
        "/tag",
        files={"file": ("test.png", sample_image_bytes, "image/png")},
    )
    assert resp2.status_code == 503
    assert resp2.json()["error"]["code"] == "MODEL_UNAVAILABLE"

    # /embed
    resp3 = real_client_no_models.post(
        "/embed",
        files={"file": ("test.png", sample_image_bytes, "image/png")},
    )
    assert resp3.status_code == 503
    assert resp3.json()["error"]["code"] == "MODEL_UNAVAILABLE"

    # /score_outfits
    resp4 = real_client_no_models.post(
        "/score_outfits",
        json={"items": [], "candidates": []},
    )
    assert resp4.status_code == 503
    assert resp4.json()["error"]["code"] == "MODEL_UNAVAILABLE"

    # /random_outfit
    resp5 = real_client_no_models.post(
        "/random_outfit",
        json={"items": [], "locked_ids": []},
    )
    assert resp5.status_code == 503
    assert resp5.json()["error"]["code"] == "MODEL_UNAVAILABLE"


# ---------------------------------------------------------
# Preload behavior and mock mode health verification
# ---------------------------------------------------------
def test_mock_mode_health_ignores_loaded_registry(
    mock_client: TestClient, fake_classifier_bundle: ClassifierBundle
):
    """In mock mode /health always reports backbone null, classifier false, compatibility false."""
    registry.set_backbone(FakeBackbone(hidden_dim=16), FakeProcessor())
    registry.set_classifier(fake_classifier_bundle)

    resp = mock_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["mock"] is True
    assert data["models"]["backbone"] is None
    assert data["models"]["classifier"] is False
    assert data["models"]["compatibility"] is False


def test_preload_failure_logs_warning_and_allows_app_start(
    tmp_path: Path, sample_jpeg_bytes: bytes, caplog: pytest.LogCaptureFixture
):
    """If preload fails, a warning is logged, app starts, /health reports loaded status, and /tag returns 503."""
    empty_dir = tmp_path / "empty_checkpoints"
    empty_dir.mkdir()

    settings = Settings()
    settings.MOCK = False
    settings.PRELOAD = True
    settings.CHECKPOINT_DIR = str(empty_dir)
    settings.CLASSIFIER_PATH = str(empty_dir / "nonexistent.pt")
    settings.COMPATIBILITY_PATH = str(empty_dir / "nonexistent_compat.pt")
    settings.BACKBONE = str(empty_dir / "nonexistent_backbone")

    with caplog.at_level("WARNING"):
        app = create_app(settings)

    client = TestClient(app)

    # App must still start and /health must return 200
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "ok"
    assert health_data["mock"] is False
    assert health_data["models"]["backbone"] is None
    assert health_data["models"]["classifier"] is False
    assert health_data["models"]["compatibility"] is False

    # Affected endpoint returns 503 MODEL_UNAVAILABLE
    tag_resp = client.post("/tag", files={"file": ("garment.jpg", sample_jpeg_bytes, "image/jpeg")})
    assert tag_resp.status_code == 503
    tag_err = tag_resp.json()["error"]
    assert tag_err["code"] == "MODEL_UNAVAILABLE"

    # Verify warning was logged
    assert any("Failed to preload" in record.message for record in caplog.records)
