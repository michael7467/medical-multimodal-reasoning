import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from medical_multimodal_reasoning.config import CLASSES, RESULTS_DIR
from medical_multimodal_reasoning.data.dataset import list_samples, load_image
from medical_multimodal_reasoning.data.stain import perturb_stain
from medical_multimodal_reasoning.evaluation.metrics import save_table, scores
from medical_multimodal_reasoning.evaluation.probe import load_or_train_probe
from medical_multimodal_reasoning.models.features import compute


def run(models: list[str], strengths: list[float], seed: int = 0, batch_size: int = 64) -> pd.DataFrame:
    from medical_multimodal_reasoning.models.encoders import load_encoder

    samples = list_samples("test")
    rows = []
    for model in models:
        encoder = load_encoder(model)
        probe = load_or_train_probe(model)
        for strength in strengths:
            rng = np.random.default_rng(seed)
            features, labels = compute(
                encoder,
                samples,
                batch_size,
                transform=lambda image, s=strength, r=rng: perturb_stain(image, s, r),
                desc=f"{model}/stain={strength}",
            )
            rows.append({"model": model, "strength": strength, **scores(labels, probe.predict(features))})
    table = pd.DataFrame(rows)
    save_table(table, RESULTS_DIR / "stain_robustness")
    plot_curves(table)
    plot_examples(strengths, seed)
    return table


def plot_curves(table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for model, group in table.groupby("model"):
        ax.plot(group["strength"], group["balanced_accuracy"], marker="o", label=model)
    ax.set_xlabel("Stain perturbation strength")
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Robustness to stain variation")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "stain_robustness.png", dpi=150)
    plt.close(fig)


def plot_examples(strengths: list[float], seed: int) -> None:
    samples = list_samples("test")
    picks = [next(s for s in samples if s.label == label) for label in (CLASSES.index("TUM"), CLASSES.index("STR"))]
    fig, axes = plt.subplots(len(picks), len(strengths), figsize=(2.2 * len(strengths), 2.3 * len(picks)))
    axes = np.atleast_2d(axes)
    for row, sample in enumerate(picks):
        image = load_image(sample.path)
        for col, strength in enumerate(strengths):
            ax = axes[row, col]
            ax.imshow(perturb_stain(image, strength, np.random.default_rng(seed)))
            ax.set_axis_off()
            if row == 0:
                ax.set_title(f"strength {strength}", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "stain_examples.png", dpi=150)
    plt.close(fig)
