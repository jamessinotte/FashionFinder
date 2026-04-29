import torch
from PIL import Image
from transformers import CLIPModel, AutoProcessor
from dataset import FashionTripletDataset

class CLIPEmbedder:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(
            "openai/clip-vit-base-patch32"
        ).to(self.device)
        self.processor = AutoProcessor.from_pretrained(
            "openai/clip-vit-base-patch32"
        )
        self.vision_model = self.model.vision_model
        self.finetune()
    def encode_image(self, image):
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        with torch.no_grad():
            vision_outputs = self.model.vision_model(pixel_values=pixel_values)
            pooled_output = vision_outputs.pooler_output
            features = self.model.visual_projection(pooled_output)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu()
    def encode_image_train(self, pixel_values):
        pixel_values = pixel_values.to(self.device)
        vision_outputs = self.model.vision_model(pixel_values=pixel_values)
        pooled_output = vision_outputs.pooler_output
        features = self.model.visual_projection(pooled_output)
        features = features / features.norm(dim=-1, keepdim=True)
        return features
    def finetune(self):
        layers_to_train = 2
        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.model.visual_projection.parameters():
            param.requires_grad = True
        vision_model_layers = self.vision_model.encoder.layers
        for i in range(layers_to_train):
            vision_layer_to_unfreeze = vision_model_layers[-(i + 1)]
            for param in vision_layer_to_unfreeze.parameters():
                param.requires_grad = True


    