from collections.abc import Callable

import numpy as np
from PIL import Image
from tqdm import tqdm

from medical_multimodal_reasoning.config import FEATURES_DIR
from medical_multimodal_reasoning.data.dataset import Sample, list_samples, load_image


def compute(
    encoder,
    samples: list[Sample],
    batch_size: int = 64,
    transform: Callable[[Image.Image], Image.Image] | None = None,
    desc: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    chunks = []
    for start in tqdm(range(0, len(samples), batch_size), desc=desc or encoder.name):
        batch = samples[start : start + batch_size]
        images = [load_image(sample.path) for sample in batch]
        if transform is not None:
            images = [transform(image) for image in images]
        chunks.append(encoder.embed(images))
    labels = np.array([sample.label for sample in samples])
    return np.concatenate(chunks).astype(np.float32), labels


def feature_path(model: str, split: str):
    return FEATURES_DIR / f"{model}_{split}.npz"


def extract_split(model: str, split: str, batch_size: int = 64) -> None:
    from medical_multimodal_reasoning.models.encoders import load_encoder

    samples = list_samples(split)
    features, labels = compute(load_encoder(model), samples, batch_size, desc=f"{model}/{split}")
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        feature_path(model, split),
        features=features,
        labels=labels,
        paths=np.array([str(sample.path) for sample in samples]),
    )


def load_features(model: str, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = feature_path(model, split)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run 'mmr features --models {model} --splits {split}'.")
    data = np.load(path)
    return data["features"], data["labels"], data["paths"]


def l2_normalize(features: np.ndarray) -> np.ndarray:
    return features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-12)
