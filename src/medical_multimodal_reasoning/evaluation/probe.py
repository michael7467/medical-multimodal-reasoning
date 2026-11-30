import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from medical_multimodal_reasoning.config import PROBES_DIR, RESULTS_DIR
from medical_multimodal_reasoning.evaluation.metrics import plot_confusion, save_table, scores
from medical_multimodal_reasoning.models.features import load_features


def train_probe(features: np.ndarray, labels: np.ndarray, c: float = 1.0) -> Pipeline:
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))
    return probe.fit(features, labels)


def probe_path(model: str):
    return PROBES_DIR / f"{model}.pkl"


def load_or_train_probe(model: str) -> Pipeline:
    path = probe_path(model)
    if path.exists():
        return pickle.loads(path.read_bytes())
    features, labels, _ = load_features(model, "train")
    probe = train_probe(features, labels)
    PROBES_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(probe))
    return probe


def run(models: list[str], eval_splits: tuple[str, ...] = ("test", "external")) -> pd.DataFrame:
    rows = []
    for model in models:
        features, labels, _ = load_features(model, "train")
        probe = train_probe(features, labels)
        PROBES_DIR.mkdir(parents=True, exist_ok=True)
        probe_path(model).write_bytes(pickle.dumps(probe))
        for split in eval_splits:
            x, y, _ = load_features(model, split)
            predictions = probe.predict(x)
            rows.append({"model": model, "split": split, **scores(y, predictions)})
            plot_confusion(
                y,
                predictions,
                f"Linear probe: {model} on {split}",
                RESULTS_DIR / "confusion" / f"probe_{model}_{split}.png",
            )
    table = pd.DataFrame(rows)
    save_table(table, RESULTS_DIR / "linear_probe")
    return table
