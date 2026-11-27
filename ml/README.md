# ML (Python / PyTorch)

Owner: Shashank

## Setup
```bash
cd ml
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Layout
| Path | Purpose |
|---|---|
| `configs/categories.yaml` | Category list and slots, shared with the team |
| `data/` | Datasets and own photos. NOT in Git |
| `features/` | Cached embeddings. NOT in Git |
| `checkpoints/` | Trained weights. NOT in Git |
| `notebooks/` | Experiments |
| `src/features.py` | Load DINOv3, turn images into vectors |
| `src/classifier.py` | Category classifier |
| `src/compatibility.py` | Outfit compatibility model |
| `src/generator.py` | Random outfit generator |
| `scripts/` | extract_features, train_classifier, train_compatibility |
| `service/main.py` | FastAPI app called by the backend |

## Run the service (currently a mock)
```bash
uvicorn service.main:app --reload --port 8000
```
Interactive docs: http://localhost:8000/docs

## Datasets and weights
Not stored in Git. TODO: add download instructions (DeepFashion, Polyvore Outfits, model weights).
