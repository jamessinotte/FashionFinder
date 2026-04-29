import random
import torch
from PIL import Image


def build_hard_negatives(model, item_to_images, processor, device, top_k=10):
    model.model.eval()

    item_ids = list(item_to_images.keys())
    item_embeddings = []

    with torch.no_grad():
        for item_id in item_ids:
            image_path = random.choice(item_to_images[item_id])
            image = Image.open(image_path).convert("RGB")

            inputs = processor(images=image, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device)

            embedding = model.encode_image_train(pixel_values)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)

            item_embeddings.append(embedding.cpu())

    item_embeddings = torch.cat(item_embeddings, dim=0)

    similarities = item_embeddings @ item_embeddings.T

    hard_negatives = {}

    for i, item_id in enumerate(item_ids):
        scores = similarities[i]

        # most similar items first
        nearest_indices = torch.argsort(scores, descending=True)

        negatives = []

        for idx in nearest_indices:
            idx = idx.item()
            negative_item_id = item_ids[idx]

            if negative_item_id != item_id:
                negatives.append(negative_item_id)

            if len(negatives) >= top_k:
                break

        hard_negatives[item_id] = negatives

    return hard_negatives