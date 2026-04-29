from dataset import get_dataloader

loader = get_dataloader("data")

for images, labels in loader:
    print(images.shape)
    break