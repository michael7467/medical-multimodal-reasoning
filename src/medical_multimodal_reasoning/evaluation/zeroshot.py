import numpy as np
import pandas as pd

from medical_multimodal_reasoning.config import CLASS_NAMES, CLASSES, RESULTS_DIR
from medical_multimodal_reasoning.evaluation.metrics import plot_confusion, save_table, scores
from medical_multimodal_reasoning.models.features import l2_normalize, load_features

TEMPLATES = [
    "an H&E image of {}.",
    "a histopathology image showing {}.",
    "an H&E stained image of {} in colorectal tissue.",
    "{}.",
]


def class_prompts(name: str) -> list[str]:
    return [template.format(name) for template in TEMPLATES]


def class_text_embeddings(encoder) -> np.ndarray:
    embeddings = []
    for code in CLASSES:
        prompts = l2_normalize(encoder.embed_texts(class_prompts(CLASS_NAMES[code])))
        embeddings.append(prompts.mean(axis=0))
    return l2_normalize(np.stack(embeddings))


def predict(image_features: np.ndarray, text_embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    similarity = l2_normalize(image_features) @ text_embeddings.T
    return similarity.argmax(axis=1), similarity


def run(splits: tuple[str, ...] = ("test", "external")) -> pd.DataFrame:
    from medical_multimodal_reasoning.models.encoders import load_encoder

    text_embeddings = class_text_embeddings(load_encoder("plip"))
    rows = []
    for split in splits:
        features, labels, _ = load_features("plip", split)
        predictions, _ = predict(features, text_embeddings)
        rows.append({"method": "PLIP zero-shot", "split": split, **scores(labels, predictions)})
        plot_confusion(
            labels,
            predictions,
            f"PLIP zero-shot on {split}",
            RESULTS_DIR / "confusion" / f"zeroshot_plip_{split}.png",
        )
    table = pd.DataFrame(rows)
    save_table(table, RESULTS_DIR / "zero_shot")
    return table
