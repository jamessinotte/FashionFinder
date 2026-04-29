import os
from collections import defaultdict

ROOT = os.path.expanduser("~/Downloads/img_highres")

item_to_images = defaultdict(list)

for dirpath, _, filenames in os.walk(ROOT):
    jpgs = [f for f in filenames if f.lower().endswith(".jpg")]
    if not jpgs:
        continue

    folder_name = os.path.basename(dirpath)
    if not folder_name.startswith("id_"):
        continue

    for fname in jpgs:
        item_to_images[dirpath].append(os.path.join(dirpath, fname))
item_to_images = {
    item_id: paths
    for item_id, paths in item_to_images.items()
    if len(paths) >= 2
}
print("Number of trainable item groups:", len(item_to_images))
for i, (item_id, paths) in enumerate(item_to_images.items()):
    print(item_id, len(paths))
    if i == 2:
        break