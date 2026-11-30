import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from medical_multimodal_reasoning.config import CLASSES, RESULTS_DIR
from medical_multimodal_reasoning.evaluation.metrics import save_table
from medical_multimodal_reasoning.models.features import load_features
from medical_multimodal_reasoning.reasoning.knowledge import KNOWLEDGE
from medical_multimodal_reasoning.reasoning.reasoner import LLMClient, Reasoner
from medical_multimodal_reasoning.reasoning.retrieval import CaseIndex, TextIndex

THRESHOLDS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def build_reasoner(text_embeddings: np.ndarray, use_llm: bool = False, **kwargs) -> Reasoner:
    features, labels, paths = load_features("phikon", "train")
    llm = LLMClient.from_env() if use_llm else None
    if use_llm and llm is None:
        raise RuntimeError("Set MMR_LLM_BASE_URL and MMR_LLM_MODEL to use an LLM.")
    return Reasoner(CaseIndex(features, labels, paths), TextIndex(KNOWLEDGE, text_embeddings), llm=llm, **kwargs)


def knowledge_embeddings() -> np.ndarray:
    from medical_multimodal_reasoning.models.encoders import load_encoder

    return load_encoder("plip").embed_texts([snippet.text for snippet in KNOWLEDGE])


def evaluate_split(reasoner: Reasoner, split: str) -> pd.DataFrame:
    case_features, labels, _ = load_features("phikon", split)
    text_features, text_labels, _ = load_features("plip", split)
    if not np.array_equal(labels, text_labels):
        raise ValueError("Phikon and PLIP features are not aligned.")
    records = []
    original = reasoner.threshold
    reasoner.threshold = 0.0
    llm, reasoner.llm = reasoner.llm, None
    for case_query, text_query, label in zip(case_features, text_features, labels):
        answer = reasoner.answer(case_query, text_query)
        records.append(
            {
                "true": CLASSES[int(label)],
                "predicted": answer.label,
                "confidence": answer.confidence,
                "text_label": answer.snippets[0].label,
                "text_agrees": answer.text_agrees,
            }
        )
    reasoner.threshold, reasoner.llm = original, llm
    return pd.DataFrame(records)


def risk_coverage(records: pd.DataFrame, split: str) -> pd.DataFrame:
    rows = []
    for threshold in THRESHOLDS:
        answered = records[records["confidence"] >= threshold]
        rows.append(
            {
                "split": split,
                "threshold": threshold,
                "coverage": len(answered) / len(records),
                "accuracy_answered": float((answered["predicted"] == answered["true"]).mean()) if len(answered) else float("nan"),
            }
        )
    agree = records[records["text_agrees"]]
    rows.append(
        {
            "split": split,
            "threshold": "image+text agree",
            "coverage": len(agree) / len(records),
            "accuracy_answered": float((agree["predicted"] == agree["true"]).mean()) if len(agree) else float("nan"),
        }
    )
    return pd.DataFrame(rows)


def plot_risk_coverage(table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    numeric = table[table["threshold"].apply(lambda value: isinstance(value, float))]
    for split, group in numeric.groupby("split"):
        ax.plot(group["coverage"], group["accuracy_answered"], marker="o", label=split)
    ax.set_xlabel("Coverage (fraction of patches answered)")
    ax.set_ylabel("Accuracy on answered patches")
    ax.set_title("Evidence-grounded answers: accuracy vs coverage")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "risk_coverage.png", dpi=150)
    plt.close(fig)


def write_examples(reasoner: Reasoner, split: str, n: int, seed: int) -> None:
    case_features, labels, paths = load_features("phikon", split)
    text_features, _, _ = load_features("plip", split)
    rng = np.random.default_rng(seed)
    lines = [f"# Evidence-grounded answers ({split})", ""]
    reports = []
    for i in rng.choice(len(labels), size=min(n, len(labels)), replace=False):
        answer = reasoner.answer(case_features[i], text_features[i])
        reports.append({"image": str(paths[i]), "true": CLASSES[int(labels[i])], **answer.to_dict()})
        lines += [
            f"## {Path(str(paths[i])).name} (true label: {CLASSES[int(labels[i])]})",
            "",
            f"**Answer:** {answer.label or 'abstained'}  ",
            f"**Confidence:** {answer.confidence:.2f}",
            "",
            answer.explanation,
            "",
            "Evidence:",
            *[f"- [{c.id}] {c.label}, similarity {c.similarity:.3f}" for c in answer.cases],
            *[f"- [{s.id}] {s.label}: {s.text} (similarity {s.similarity:.3f})" for s in answer.snippets],
            "",
        ]
    (RESULTS_DIR / f"reasoning_examples_{split}.md").write_text("\n".join(lines), encoding="utf-8")
    (RESULTS_DIR / f"reasoning_examples_{split}.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")


def run(splits: tuple[str, ...] = ("test", "external"), examples: int = 6, use_llm: bool = False, seed: int = 0) -> pd.DataFrame:
    reasoner = build_reasoner(knowledge_embeddings(), use_llm=use_llm)
    tables = []
    for split in splits:
        records = evaluate_split(reasoner, split)
        tables.append(risk_coverage(records, split))
        write_examples(reasoner, split, examples, seed)
    table = pd.concat(tables, ignore_index=True)
    save_table(table, RESULTS_DIR / "reasoning")
    plot_risk_coverage(table)
    return table
