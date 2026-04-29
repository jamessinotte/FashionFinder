import json
import random
import torch
from PIL import Image
from transformers import AutoProcessor

from model import CLIPEmbedder


random.seed(42)
torch.manual_seed(42)


def embed_image(embedder, processor, image_path):
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(embedder.device)

    with torch.no_grad():
        emb = embedder.encode_image_train(pixel_values)

    return emb.cpu()


def build_gallery(embedder, processor, gallery_paths):
    embeddings = []

    for i, path in enumerate(gallery_paths):
        emb = embed_image(embedder, processor, path)                 
        embeddings.append(emb)

        if i % 100 == 0:
            print(f"Embedded {i}/{len(gallery_paths)}")

    return torch.cat(embeddings, dim=0)


def recall_at_k(embedder, processor, item_to_images, k=5, max_items=500):
    valid_items = {
        item_id: paths
        for item_id, paths in item_to_images.items()
        if len(paths) >= 2
    }

    item_ids = list(valid_items.keys())
    random.shuffle(item_ids)
    item_ids = item_ids[:max_items]

    gallery_paths = []
    gallery_item_ids = []
    query_pairs = []

    for item_id in item_ids:
        paths = valid_items[item_id]

        query_path, _ = random.sample(paths, 2)
        query_pairs.append((query_path, item_id))

        for path in paths:
            gallery_paths.append(path)
            gallery_item_ids.append(item_id)

    print("Building gallery embeddings...")
    gallery_embeddings = build_gallery(embedder, processor, gallery_paths)

    correct = 0
    total = 0

    for query_path, query_item_id in query_pairs:
        query_embedding = embed_image(embedder, processor, query_path)
        similarities = query_embedding @ gallery_embeddings.T

        topk = torch.topk(similarities[0], k=min(k + 5, len(gallery_paths)))

        checked = 0
        found = False

        for idx in topk.indices.tolist():
            result_path = gallery_paths[idx]
            result_item_id = gallery_item_ids[idx]

            if result_path == query_path:
                continue

            checked += 1

            if result_item_id == query_item_id:
                found = True
                break

            if checked >= k:
                break

        if found:
            correct += 1

        total += 1

    return correct / total





def main():
    with open("data/item_splits.json", "r") as f:
        splits = json.load(f)

    eval_item_to_images = splits["val"]

    processor = AutoProcessor.from_pretrained("openai/clip-vit-base-patch32")

    print("\nEvaluating pretrained CLIP on val split...")
    pretrained = CLIPEmbedder()
    pretrained.model.eval()

   # pretrained_score = recall_at_k(
        # pretrained,
        # processor,
       #  eval_item_to_images,
       #  k=1,
       #  max_items=500
   #  )

    ### print(f"Pretrained Recall@5: {pretrained_score:.4f}")

    print("\nEvaluating fine-tuned CLIP on val split...")
    finetuned = CLIPEmbedder()

    state_dict = torch.load(
        "best_clip_finetuned.pth",
        map_location=finetuned.device
    )

    finetuned.model.load_state_dict(state_dict)
    finetuned.model.eval()

    finetuned_score = recall_at_k(
        finetuned,
        processor,
        eval_item_to_images,
        k=1,
        max_items=500   )

    print(f"Fine-tuned Recall@5: {finetuned_score:.4f}")


if __name__ == "__main__":
    main()