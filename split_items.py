import os
import json
import random
from collections import defaultdict

ROOT = os.path.expanduser("~/Downloads/img_highres")
OUTPUT = "data/item_splits.json"

random.seed(42)

item_to_images = defaultdict(list)

for dirpath, _, filenames in os.walk(ROOT):
    folder_name = os.path.basename(dirpath)

    if not folder_name.startswith("id_"):
        continue

    jpgs = [
        os.path.join(dirpath, f)
        for f in filenames
        if f.lower().endswith(".jpg")
    ]

    if len(jpgs) >= 2:
        item_to_images[dirpath] = jpgs

item_ids = list(item_to_images.keys())
random.shuffle(item_ids)

# Optional: start with 3000 train items instead of all
max_train_items = 3000

n = len(item_ids)
n_train = min(max_train_items, int(0.8 * n))
n_val = int(0.1 * n)

train_ids = item_ids[:n_train]
val_ids = item_ids[n_train:n_train + n_val]
test_ids = item_ids[n_train + n_val:]

splits = {
    "train": {item_id: item_to_images[item_id] for item_id in train_ids},
    "val": {item_id: item_to_images[item_id] for item_id in val_ids},
    "test": {item_id: item_to_images[item_id] for item_id in test_ids},
}

os.makedirs("data", exist_ok=True)

with open(OUTPUT, "w") as f:
    json.dump(splits, f)

print("Saved:", OUTPUT)
print("Train items:", len(train_ids))
print("Val items:", len(val_ids))
print("Test items:", len(test_ids))