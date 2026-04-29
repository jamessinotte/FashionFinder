import os
import random
from collections import defaultdict
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoProcessor


class FashionTripletDataset(Dataset):
    def __init__(self, item_to_images, hard_negatives=None):
        self.processor = AutoProcessor.from_pretrained(
            "openai/clip-vit-base-patch32"
        )

        self.item_to_images = {
            item_id: paths
            for item_id, paths in item_to_images.items()
            if len(paths) >= 2
        }

        self.item_ids = list(self.item_to_images.keys())
        self.hard_negatives = hard_negatives

      
        self.category_to_items = defaultdict(list)

        for item_id in self.item_ids:
            category = os.path.dirname(item_id)
            self.category_to_items[category].append(item_id)

    def __len__(self):
        return len(self.item_ids) 

    def __getitem__(self, idx):
        anchor_item_id = self.item_ids[idx]
        anchor_group = self.item_to_images[anchor_item_id]

        anchor_path, positive_path = random.sample(anchor_group, 2)

      
        negative_item_id = None
        if self.hard_negatives and anchor_item_id in self.hard_negatives:
            negative_item_id = random.choice(self.hard_negatives[anchor_item_id])
        else:
            negative_item_id = random.choice(self.item_ids)
        
        negative_path = random.choice(self.item_to_images[negative_item_id])

        anchor_img = Image.open(anchor_path).convert("RGB")
        positive_img = Image.open(positive_path).convert("RGB")
        negative_img = Image.open(negative_path).convert("RGB")

        anchor = self.processor(images=anchor_img, return_tensors="pt")["pixel_values"].squeeze(0)
        positive = self.processor(images=positive_img, return_tensors="pt")["pixel_values"].squeeze(0)
        negative = self.processor(images=negative_img, return_tensors="pt")["pixel_values"].squeeze(0)

        return anchor, positive, negative, anchor_path, positive_path, negative_path