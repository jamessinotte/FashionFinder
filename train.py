import model
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from buildhardnegatives import build_hard_negatives

from build_groups import item_to_images
from dataset import FashionTripletDataset
from model import CLIPEmbedder

def train_epoch(model, optimizer, device, loader):
    triplet_loss_fn = nn.TripletMarginLoss(margin=0.3)
    total_loss = 0
    model.model.train()
    for anchor, positive, negative, *_ in loader:
        anchor = anchor.to(device)
        positive = positive.to(device)
        negative = negative.to(device)
        optimizer.zero_grad()
        anchor_embed = model.encode_image_train(anchor)
        positive_embed = model.encode_image_train(positive)
        negative_embed = model.encode_image_train(negative)
        loss = triplet_loss_fn(anchor_embed, positive_embed, negative_embed)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)
    model = CLIPEmbedder(device=device)
    
    state_dict = torch.load("best_clip_finetuned.pth", map_location=device)
    model.model.load_state_dict(state_dict)
    
    max_items = 3000
    limited_item_to_images = dict(list(item_to_images.items())[:max_items])
    hard_negatives = build_hard_negatives(model, limited_item_to_images, model.processor, device,top_k=7)
    dataset = FashionTripletDataset(limited_item_to_images, hard_negatives)
    
    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=True,
        num_workers=2
    )

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.model.parameters()),
        lr=1e-6
    )

    num_epochs = 5
    best_loss = float("inf")

    for epoch in range(num_epochs):
        avg_loss = train_epoch(model, optimizer, device, loader)
        print(f"Epoch {epoch + 1}/{num_epochs} - loss: {avg_loss:.4f}")

        torch.save(
            model.model.state_dict(),
            f"clip_finetuned_epoch_{epoch + 1}l+11.pth"
        )
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                model.model.state_dict(),
                "best_clip_finetuned.pth"
            )
            print(f"Saved new best model with loss {best_loss:.4f}")

        

    print("Training complete.")


if __name__ == "__main__":
    main()