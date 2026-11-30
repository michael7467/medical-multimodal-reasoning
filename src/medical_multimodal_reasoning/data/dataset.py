from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from medical_multimodal_reasoning.config import CLASSES, DATA_DIR


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int


def list_samples(split: str, root: Path = DATA_DIR) -> list[Sample]:
    samples = []
    for label, name in enumerate(CLASSES):
        for path in sorted((root / split / name).glob("*.png")):
            samples.append(Sample(path=path, label=label))
    if not samples:
        raise FileNotFoundError(f"No images found for split '{split}' in {root}. Run 'mmr prepare' first.")
    return samples


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")
