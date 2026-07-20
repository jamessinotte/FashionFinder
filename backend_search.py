import os
import torch
import faiss
import numpy as np
from PIL import Image
from model import CLIPEmbedder

# Where the /images route is served from. Point this at your public host in prod.
IMAGE_BASE_URL = os.environ.get("IMAGE_BASE_URL", "http://127.0.0.1:8000")
MODEL_PATH = os.environ.get("MODEL_PATH", "best_clip_finetuned.pth")
EMBEDDINGS_PATH = os.environ.get("EMBEDDINGS_PATH", "data/all_embeddings.pt")
PATHS_PATH = os.environ.get("PATHS_PATH", "data/all_paths.pt")


class FashionSearchBackend:
    def __init__(self):
        self.embedder = CLIPEmbedder()

        state_dict = torch.load(MODEL_PATH, map_location=self.embedder.device)

        self.embedder.model.load_state_dict(state_dict)
        self.embedder.model.eval()

        self.gallery_embeddings = torch.load(EMBEDDINGS_PATH)
        self.gallery_paths = torch.load(PATHS_PATH)

        embeddings = self.gallery_embeddings.cpu().numpy().astype("float32")
        faiss.normalize_L2(embeddings)

        embedding_dim = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(embedding_dim)
        self.index.add(embeddings)

    def search(self, image, top_k=5):
        candidate_k = 200

        query_embedding = self.embedder.encode_image(image)

        query = query_embedding.cpu().numpy().astype("float32")
        faiss.normalize_L2(query)

        scores, indices = self.index.search(query, candidate_k)

        query_color = self.average_color(image)
        reranked = []

        for score, idx in zip(scores[0], indices[0]):
            path = self.gallery_paths[idx]

            try:
                result_image = Image.open(path).convert("RGB")
            except (FileNotFoundError, OSError):
                continue

            result_color = self.average_color(result_image)

            color_score = self.color_similarity(query_color, result_color)

            final_score = 0.9 * float(score) + 0.1 * float(color_score)

            reranked.append({
                "path": path,
                "clip_score": float(score),
                "color_score": float(color_score),
                "final_score": float(final_score),
            })

        reranked.sort(key=lambda x: x["final_score"], reverse=True)

        results = []

        for item in reranked[:top_k]:
            results.append({
                "image_url": self.path_to_url(item["path"]),
                "score": round(item["final_score"], 4),
                "clip_score": round(item["clip_score"], 4),
                "color_score": round(item["color_score"], 4),
            })

        return results

    def path_to_url(self, path):
        normalized = path.replace("\\", "/")

        if "data/images/" in normalized:
            relative_path = normalized.split("data/images/")[-1]
        elif "data/train500/" in normalized:
            relative_path = normalized.split("data/train500/")[-1]
        else:
            relative_path = os.path.basename(normalized)

        return f"{IMAGE_BASE_URL}/images/{relative_path}"

    def average_color(self, image):
        image = image.convert("RGB").resize((64, 64))
        arr = np.array(image).astype("float32")

        mask = np.mean(arr, axis=2) < 245

        if mask.sum() > 0:
            arr = arr[mask]

        return arr.mean(axis=0)

    def color_similarity(self, color1, color2):
        color1 = np.array(color1)
        color2 = np.array(color2)

        dist = np.linalg.norm(color1 - color2)

        sim = 1 - (dist / 441.0)

        return max(0.0, min(1.0, sim))