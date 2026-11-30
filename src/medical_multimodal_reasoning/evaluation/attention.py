import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from medical_multimodal_reasoning.config import CLASSES, RESULTS_DIR
from medical_multimodal_reasoning.data.dataset import list_samples, load_image


def run(split: str = "test") -> None:
    from medical_multimodal_reasoning.models.encoders import load_encoder

    encoder = load_encoder("phikon")
    samples = list_samples(split)
    picks = [next(s for s in samples if s.label == label) for label in range(len(CLASSES))]
    fig, axes = plt.subplots(2, len(picks), figsize=(2.0 * len(picks), 4.4))
    for col, sample in enumerate(picks):
        image = load_image(sample.path)
        grid = encoder.attention(image)
        heatmap = np.asarray(Image.fromarray((grid * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR)) / 255
        axes[0, col].imshow(image)
        axes[0, col].set_title(CLASSES[sample.label], fontsize=9)
        axes[1, col].imshow(image)
        axes[1, col].imshow(heatmap, cmap="jet", alpha=0.45)
        for row in (0, 1):
            axes[row, col].set_axis_off()
    fig.suptitle("Phikon: last-layer [CLS] attention", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"attention_phikon_{split}.png", dpi=150)
    plt.close(fig)
