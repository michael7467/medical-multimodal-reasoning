import numpy as np
from PIL import Image
from skimage.color import hed2rgb, rgb2hed


def perturb_stain(image: Image.Image, strength: float, rng: np.random.Generator) -> Image.Image:
    if strength <= 0:
        return image
    rgb = np.asarray(image, dtype=np.float64) / 255.0
    hed = rgb2hed(rgb)
    alpha = rng.uniform(1 - strength, 1 + strength, size=3)
    beta = rng.uniform(-strength / 10, strength / 10, size=3)
    perturbed = np.clip(hed2rgb(hed * alpha + beta), 0, 1)
    return Image.fromarray((perturbed * 255).round().astype(np.uint8))
