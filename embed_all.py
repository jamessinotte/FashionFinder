import os
import torch
from torch.utils.data import DataLoader

from appdataset import FashionDataset
from model import CLIPEmbedder


def main():
    image_dir = "data/images"
    output_embeddings = "data/all_embeddings.pt"
    output_paths = "data/all_paths.pt"

    embedder = CLIPEmbedder()
    embedder.model.eval()

    dataset = FashionDataset(
        image_dir=image_dir,
        processor=embedder.processor
    )

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=2
    )
    all_embeddings = []
    all_paths = []
    state_dict = torch.load("best_clip_finetuned.pth", map_location=embedder.device)
    state_dict = torch.load(
    "best_clip_finetuned.pth",
    map_location=embedder.device
)

    embedder.model.load_state_dict(state_dict)
    embedder.model.eval()

    with torch.no_grad():
        for batch_idx, (pixel_values, paths) in enumerate(loader):
            pixel_values = pixel_values.to(embedder.device)

            features = embedder.encode_image_train(pixel_values)

            all_embeddings.append(features.cpu())
            all_paths.extend(paths)

            if batch_idx % 20 == 0:
                print(f"Processed batch {batch_idx}/{len(loader)}")

    embeddings = torch.cat(all_embeddings, dim=0)

    torch.save(embeddings, output_embeddings)
    torch.save(all_paths, output_paths)

    print("Saved:", output_embeddings)
    print("Saved:", output_paths)
    print("Embeddings shape:", embeddings.shape)
    print("Paths:", len(all_paths))


if __name__ == "__main__":
    main()