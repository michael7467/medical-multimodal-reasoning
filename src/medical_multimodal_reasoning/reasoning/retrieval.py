from dataclasses import dataclass

import numpy as np

from medical_multimodal_reasoning.config import CLASSES
from medical_multimodal_reasoning.reasoning.knowledge import Snippet


def l2_normalize(features: np.ndarray) -> np.ndarray:
    return features / (np.linalg.norm(features, axis=-1, keepdims=True) + 1e-12)


@dataclass
class CaseEvidence:
    id: str
    label: str
    path: str
    similarity: float


@dataclass
class TextEvidence:
    id: str
    label: str
    text: str
    similarity: float


class CaseIndex:
    def __init__(self, features: np.ndarray, labels: np.ndarray, paths: np.ndarray) -> None:
        self.features = l2_normalize(features.astype(np.float32))
        self.labels = labels
        self.paths = paths

    def search(self, query: np.ndarray, k: int) -> list[CaseEvidence]:
        similarities = self.features @ l2_normalize(query.astype(np.float32))
        top = np.argsort(-similarities)[:k]
        return [
            CaseEvidence(f"C{rank + 1}", CLASSES[int(self.labels[i])], str(self.paths[i]), float(similarities[i]))
            for rank, i in enumerate(top)
        ]


class TextIndex:
    def __init__(self, snippets: list[Snippet], embeddings: np.ndarray) -> None:
        self.snippets = snippets
        self.embeddings = l2_normalize(embeddings.astype(np.float32))

    def search(self, query: np.ndarray, k: int) -> list[TextEvidence]:
        similarities = self.embeddings @ l2_normalize(query.astype(np.float32))
        top = np.argsort(-similarities)[:k]
        return [
            TextEvidence(self.snippets[i].id, self.snippets[i].label, self.snippets[i].text, float(similarities[i]))
            for i in top
        ]


def vote(cases: list[CaseEvidence], temperature: float = 0.05) -> dict[str, float]:
    if not cases:
        return {}
    similarities = np.array([case.similarity for case in cases])
    weights = np.exp((similarities - similarities.max()) / temperature)
    totals: dict[str, float] = {}
    for case, weight in zip(cases, weights):
        totals[case.label] = totals.get(case.label, 0.0) + float(weight)
    norm = sum(totals.values())
    return dict(sorted(((label, value / norm) for label, value in totals.items()), key=lambda item: -item[1]))
