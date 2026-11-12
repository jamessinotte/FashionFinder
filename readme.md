# FashionFinder

A visual clothing search app built with fine-tuned CLIP, FAISS, FastAPI, and React. Upload a clothing image to retrieve similar items from a gallery of roughly 38,000 images.

The repository includes model fine-tuning, hard-negative mining, retrieval evaluation, gallery indexing, and the web interface.

**Explore:** [Demo](#demo) · [Results](#results) · [Run locally](#getting-started) · [Search implementation](backend_search.py)

---

## Demo

![Demo](demo.png)

- Upload a clothing image  
- Retrieve top 5 visually similar items  
- Results ranked by learned visual similarity with a lightweight color consistency adjustment  

---

## Results

| Model            | Recall@1 | Recall@5 |
|------------------|----------|----------|
| Pretrained CLIP  | ~0.64    | ~0.84    |
| Fine-tuned CLIP  | ~0.95    | ~0.98    |

Fine-tuning significantly improves **Recall@1**, meaning the correct item is usually returned as the top result.

---

## Approach

### Model
- Base: `openai/clip-vit-base-patch32`
- Fine-tuned last **2 transformer layers**
- L2-normalized embeddings
- Cosine similarity for retrieval

---

### Training

- Triplet loss (anchor / positive / negative)
- Anchor & positive: same clothing item  
- Negative: different clothing item  

### Hard Negative Mining (Key Insight)

The largest performance improvement came from selecting **hard negatives** instead of random negatives.

Negatives are chosen from visually similar items (nearest neighbors in embedding space), forcing the model to learn fine-grained differences:


jeans vs jeans
red shirt vs similar red shirt


This significantly improved retrieval accuracy, especially for Recall@1.

---

## Search Pipeline

1. Encode the query image using the fine-tuned CLIP model  
2. Use FAISS to retrieve top candidate matches from precomputed embeddings  
3. Rerank top ~200 candidates using:
   - CLIP similarity  
   - average color similarity  
4. Return top 5 results  

Final score:

```python
final_score = 0.9 * clip_score + 0.1 * color_score
```

FAISS enables scalable nearest-neighbor search, while color reranking helps improve visual consistency in some cases.

---

## Getting Started

### Prerequisites

- Python 3.10+
- Node.js 18+
- A trained model file (`best_clip_finetuned.pth`) and precomputed gallery data
  (`data/all_embeddings.pt`, `data/all_paths.pt`)

### Backend

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # adjust values as needed
uvicorn main:app --host 0.0.0.0 --port 8000
```

If you are starting from raw data, generate the splits and gallery embeddings first:

```bash
python split_items.py
python embed_all.py
```

### Frontend

```bash
cd frontend
cp .env.example .env             # set VITE_API_URL to your backend
npm install
npm run dev
```

### Configuration

The backend reads its settings from environment variables (see `.env.example`):

| Variable            | Description                              | Default                 |
|---------------------|------------------------------------------|-------------------------|
| `ALLOWED_ORIGINS`   | Comma-separated CORS origins             | `http://localhost:5173` |
| `IMAGE_BASE_URL`    | Public base URL for result image links   | `http://127.0.0.1:8000` |
| `MODEL_PATH`        | Path to the fine-tuned model weights     | `best_clip_finetuned.pth` |
| `EMBEDDINGS_PATH`   | Path to precomputed gallery embeddings   | `data/all_embeddings.pt` |
| `PATHS_PATH`        | Path to gallery image paths              | `data/all_paths.pt`     |
| `IMAGES_DIR`        | Directory served at `/images`            | `data/images`           |
| `MAX_UPLOAD_BYTES`  | Maximum accepted upload size in bytes    | `10485760` (10 MB)      |

The frontend reads `VITE_API_URL` to locate the backend.

---

## Project Structure

```text
main.py              — FastAPI backend entry point
backend_search.py    — FAISS + CLIP search backend
model.py             — CLIP embedding model wrapper
train.py             — fine-tuning script
dataset.py           — triplet dataset
appdataset.py        — gallery dataset for embedding
buildhardnegatives.py — hard negative mining
build_groups.py      — groups images by item id
split_items.py       — train/val/test split generation
evaluate.py          — Recall@1 / Recall@5 evaluation
embed_all.py         — precomputes gallery embeddings
frontend/            — React frontend
```

---

## Failure Cases

- Images with multiple clothing items (e.g., shirt + pants)
  → model may try to match all items instead of focusing on one
- Very similar items (same color + shape)
  → occasionally mis-ranked
- Background or lighting differences
  → can influence color-based reranking

---

## Tech Stack

**Model & Training:** PyTorch, Hugging Face Transformers, CLIP, Triplet Loss, FAISS, CUDA

**Backend:** FastAPI, Uvicorn

**Frontend:** React, Vite

---

## Key Observations

- Hard negative mining provided the largest performance gains
- Too many unfrozen layers reduced performance
- Training too long caused overfitting
- Smaller, harder negatives (top_k ≈ 5) worked best
- Evaluation size (500 vs full dataset) impacts reported metrics
- Lightweight reranking can improve perceived result quality

## Future Work

- Improve clothing region extraction (reduce background influence)
- Category-aware reranking
- Multi-image query support
- Text + image retrieval
