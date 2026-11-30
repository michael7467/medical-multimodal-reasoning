import numpy as np
import pandas as pd
from PIL import Image

from medical_multimodal_reasoning.data.prepare import bucket_for
from medical_multimodal_reasoning.data.stain import perturb_stain
from medical_multimodal_reasoning.evaluation.metrics import scores, to_markdown
from medical_multimodal_reasoning.evaluation.zeroshot import class_prompts, predict


def test_bucket_assignment():
    buckets = [("train", 3), ("test", 2)]
    assert [bucket_for(i, buckets) for i in range(5)] == ["train"] * 3 + ["test"] * 2


def test_stain_perturbation_keeps_shape_and_changes_colour():
    rng = np.random.default_rng(0)
    pixels = rng.integers(60, 230, size=(32, 32, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    same = perturb_stain(image, 0.0, np.random.default_rng(1))
    changed = perturb_stain(image, 0.3, np.random.default_rng(1))
    assert same is image
    assert changed.size == image.size and changed.mode == "RGB"
    assert np.abs(np.asarray(changed, dtype=int) - pixels.astype(int)).mean() > 1


def test_scores():
    result = scores(np.array([0, 1, 1, 2]), np.array([0, 1, 0, 2]))
    assert result["accuracy"] == 0.75
    assert 0 < result["macro_f1"] <= 1


def test_zero_shot_predict_picks_closest_text():
    text = np.eye(3, dtype=np.float32)
    images = np.array([[0.1, 0.9, 0.0], [2.0, 0.0, 0.1]], dtype=np.float32)
    predictions, _ = predict(images, text)
    assert predictions.tolist() == [1, 0]
    assert len(class_prompts("mucus")) >= 3


def test_markdown_table():
    table = to_markdown(pd.DataFrame([{"model": "phikon", "accuracy": 0.91234}]))
    assert "| phikon | 0.912 |" in table
