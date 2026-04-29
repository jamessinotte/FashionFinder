FashionFinder

Image-to-image clothing retrieval system using a fine-tuned CLIP model.

Users upload a clothing image, and the system returns visually similar items from a dataset of ~38k images in real time.

Demo
Upload a clothing image
Retrieve top 5 visually similar items
Results ranked by learned visual similarity with a lightweight color consistency adjustment
Results
Model	Recall@1	Recall@5
Pretrained CLIP	~0.64	~0.84
Fine-tuned CLIP	~0.95	~0.98

Fine-tuning significantly improves Recall@1, meaning the correct item is usually returned as the top result.

Approach
Model
Base: openai/clip-vit-base-patch32
Fine-tuned last 2 transformer layers
L2-normalized embeddings
Cosine similarity for retrieval
Training
Triplet loss (anchor / positive / negative)
Anchor & positive: same clothing item
Negative: different clothing item
Hard Negative Mining (Key Insight)

The largest performance improvement came from selecting hard negatives instead of random negatives.

Negatives are chosen from visually similar items (nearest neighbors in embedding space), forcing the model to learn fine-grained differences:

jeans vs jeans
red shirt vs similar red shirt

This significantly improved retrieval accuracy, especially for Recall@1.

Search Pipeline
Encode the query image using the fine-tuned CLIP model
Use FAISS to retrieve top candidate matches from precomputed embeddings
Rerank top ~200 candidates using:
CLIP similarity
average color similarity
Return top 5 results

Final score:

final_score = 0.9 * clip_score + 0.1 * color_score

FAISS enables scalable nearest-neighbor search, while color reranking helps improve visual consistency in some cases.
Project Structure 
- `main.py` - FastAPI backend entry point
- `backend_search.py` - FAISS + CLIP search backend
- `model.py` - CLIP embedding model wrapper
- `train.py` - fine-tuning script
- `dataset.py` - triplet dataset
- `buildhardnegatives.py` - hard negative mining
- `evaluate.py` - Recall@1 / Recall@5 evaluation
- `embed_all.py` - precomputes gallery embeddings
- `frontend/` - React frontend




Failure Cases
Images with multiple clothing items (e.g., shirt + pants)
→ model may try to match all items instead of focusing on one
Very similar items (same color + shape)
→ occasionally mis-ranked
Background or lighting differences
→ can influence color-based reranking
Tech Stack
PyTorch
Hugging Face Transformers
FAISS (vector search)
FastAPI (backend)
React (frontend)
Run Locally
Backend
uvicorn main:app --reload
Frontend
cd frontend
npm run dev
Key Observations
Hard negative mining provided the largest performance gains
Too many unfrozen layers reduced performance
Training too long caused overfitting
Smaller, harder negatives (top_k ≈ 5) worked best
Evaluation size (500 vs full dataset) impacts reported metrics
Lightweight reranking can improve perceived result quality
Future Work
Improve clothing region extraction (reduce background influence)
Category-aware reranking
Multi-image query support
Text + image retrieval
Summary

FashionFinder demonstrates how fine-tuning CLIP with triplet loss and hard-negative mining can significantly improve image retrieval performance, while combining efficient search (FAISS) with practical system design for real-time applications.