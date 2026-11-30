from functools import cache

import numpy as np
import torch
from PIL import Image

PHIKON_ID = "owkin/phikon"
PLIP_ID = "vinid/plip"


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ResNetEncoder:
    name = "resnet50"

    def __init__(self) -> None:
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
        model.fc = torch.nn.Identity()
        self.device = get_device()
        self.model = model.eval().to(self.device)
        self.transform = weights.transforms()

    @torch.inference_mode()
    def embed(self, images: list[Image.Image]) -> np.ndarray:
        batch = torch.stack([self.transform(image) for image in images]).to(self.device)
        return self.model(batch).float().cpu().numpy()


class PhikonEncoder:
    name = "phikon"

    def __init__(self) -> None:
        from transformers import AutoImageProcessor, ViTModel

        self.device = get_device()
        self.processor = AutoImageProcessor.from_pretrained(PHIKON_ID)
        self.model = (
            ViTModel.from_pretrained(PHIKON_ID, add_pooling_layer=False, attn_implementation="eager")
            .eval()
            .to(self.device)
        )

    @torch.inference_mode()
    def embed(self, images: list[Image.Image]) -> np.ndarray:
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        return self.model(**inputs).last_hidden_state[:, 0].float().cpu().numpy()

    @torch.inference_mode()
    def attention(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=[image], return_tensors="pt").to(self.device)
        attentions = self.model(**inputs, output_attentions=True).attentions[-1]
        cls_to_patches = attentions[0, :, 0, 1:].mean(dim=0).float().cpu().numpy()
        side = int(np.sqrt(cls_to_patches.shape[0]))
        grid = cls_to_patches[: side * side].reshape(side, side)
        return (grid - grid.min()) / (grid.max() - grid.min() + 1e-8)


class PlipEncoder:
    name = "plip"

    def __init__(self) -> None:
        from transformers import CLIPModel, CLIPProcessor

        self.device = get_device()
        self.processor = CLIPProcessor.from_pretrained(PLIP_ID)
        self.model = CLIPModel.from_pretrained(PLIP_ID).eval().to(self.device)

    @torch.inference_mode()
    def embed(self, images: list[Image.Image]) -> np.ndarray:
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        return self.model.get_image_features(**inputs).float().cpu().numpy()

    @torch.inference_mode()
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        return self.model.get_text_features(**inputs).float().cpu().numpy()


ENCODERS = {
    ResNetEncoder.name: ResNetEncoder,
    PhikonEncoder.name: PhikonEncoder,
    PlipEncoder.name: PlipEncoder,
}


@cache
def load_encoder(name: str):
    if name not in ENCODERS:
        raise ValueError(f"Unknown model '{name}'. Choose from {sorted(ENCODERS)}.")
    return ENCODERS[name]()
