import os
from PIL import Image
from torch.utils.data import Dataset


class FashionDataset(Dataset):
    def __init__(self, image_dir, processor):
        self.image_paths = [
            os.path.join(image_dir, f)
            for f in os.listdir(image_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        self.processor = processor

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]

        try:
            image = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"Bad image skipped: {path}")
            return self.__getitem__((idx + 1) % len(self.image_paths))

        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].squeeze(0)

        return pixel_values, path