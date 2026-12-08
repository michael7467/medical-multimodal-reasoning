# Medical Multimodal Reasoning for Colorectal Pathology

Pathology foundation models for colorectal tissue: **benchmarking under domain shift**, **zero-shot image–text classification**, and **evidence-grounded answers** that cite similar reference cases and text descriptions.

> Research prototype for learning and experimentation. It is not a medical device and must not be used for diagnosis.

## Overview

| Part | Question | Method |
|---|---|---|
| **A. Benchmark and robustness** | Do pathology foundation models give better features than a general ImageNet model, and how well do they hold up under domain shift? | Frozen features + linear probe; evaluation on an in-domain test set, an external cohort and synthetic stain perturbations; attention maps |
| **B. Multimodal zero-shot** | Can tissue types be recognised from text descriptions alone, without training a classifier? | PLIP image–text embeddings with prompt ensembling |
| **C. Evidence-grounded reasoning** | Can the system answer with evidence and abstain when the evidence is inconsistent? | Retrieval of similar reference cases (Phikon) and text knowledge (PLIP), similarity-weighted voting, confidence-based abstention, optional LLM explanation with citations |

```
H&E patch
   ├─► ResNet-50 (ImageNet) ─┐
   ├─► Phikon (pathology) ───┼─► linear probe ─► in-domain / external / stain-shift metrics      (A)
   └─► PLIP (image + text) ──┘
            └─► text prompts per class ─► zero-shot prediction                                   (B)

Phikon features ─► k nearest reference cases ─┐
PLIP features ───► closest knowledge snippets ┴─► vote + agreement check ─► answer with [C#][K#]  (C)
                                                         └─► abstain if confidence < threshold
```

## Highlights

- **Honest evaluation:** every model is tested on an **independent patient cohort** (CRC-VAL-HE-7K), not only on patches from the training dataset.
- **Robustness under stain shift:** performance is measured under increasing synthetic H&E stain perturbation, a common cause of failure when a model moves to a new hospital.
- **Knows when it does not know:** the reasoning module abstains when the retrieved evidence disagrees, and reports accuracy against coverage (risk–coverage curve).
- **Answers with evidence:** every answer cites similar reference cases [C#] and text descriptions [K#]. An optional LLM only rephrases the evidence; it never makes the decision.
- **Reproducible:** one command (`mmr all`), fixed seeds, unit tests that run without a GPU, and a Colab notebook.

## Key results

Run with the default sample (300 training, 100 test and 150 external patches per class, seed 0).

| | ResNet-50 (ImageNet) | PLIP | Phikon (pathology) |
|---|---|---|---|
| Linear-probe accuracy, in-domain test | 93.0% | 97.1% | **99.0%** |
| Linear-probe accuracy, external cohort | 85.0% | 87.3% | **92.6%** |
| Drop from test to external | 8.0 pp | 9.9 pp | **6.4 pp** |
| Drop under strongest stain perturbation (0.4) | 7.4 pp | | **4.1 pp** |

- Pathology-specific pretraining was associated with higher accuracy on unseen patients and a smaller drop under stain shift, but every model still lost accuracy under shift.
- PLIP zero-shot reached 55.4% (test) and 64.0% (external) without any training (chance: 11.1%), far below the supervised probes.
- With abstention, the evidence-grounded reasoner answered 88.4% of external cases with 97.3% accuracy, against 92.6% when answering every case.

## Data

- **NCT-CRC-HE-100K**: 100,000 colorectal H&E patches (224×224, 0.5 µm/px) in 9 tissue classes. Used for training and the in-domain test set.
- **CRC-VAL-HE-7K**: 7,180 patches from an independent patient cohort. Used as the **external** test set.

Classes: adipose (ADI), background (BACK), debris (DEB), lymphocytes (LYM), mucus (MUC), smooth muscle (MUS), normal mucosa (NORM), cancer-associated stroma (STR), tumour epithelium (TUM).

The data is streamed from the Hugging Face mirror [`1aurent/NCT-CRC-HE`](https://huggingface.co/datasets/1aurent/NCT-CRC-HE) of the original Zenodo release ([Kather et al., 2018](https://zenodo.org/records/1214456), CC BY 4.0). `mmr prepare` saves a balanced sample to `data/`.

## Models

| Model | Type | Source |
|---|---|---|
| ResNet-50 | General ImageNet baseline | `torchvision` |
| Phikon | Pathology foundation model (ViT-B/16, self-supervised) | [`owkin/phikon`](https://huggingface.co/owkin/phikon) |
| PLIP | Pathology image–text model (CLIP) | [`vinid/plip`](https://huggingface.co/vinid/plip) |

Check each model's licence and terms on its model page before using it.

## Setup

```bash
git clone https://github.com/michael7467/medical-multimodal-reasoning.git
cd medical-multimodal-reasoning
uv sync --extra dev
```

A GPU is recommended. The easiest option is the Colab notebook in [`notebooks/run_pipeline_colab.ipynb`](notebooks/run_pipeline_colab.ipynb).

## Usage

```bash
uv run mmr prepare --train 300 --test 100 --external 150
uv run mmr features --models resnet50 phikon plip --splits train test external
uv run mmr probe
uv run mmr zeroshot
uv run mmr robustness --models resnet50 phikon --strengths 0 0.1 0.2 0.3 0.4
uv run mmr attention
uv run mmr reason --examples 6
```

Or everything at once:

```bash
uv run mmr all
```

To generate explanations in part C with an LLM, set an OpenAI-compatible endpoint (for example a local Ollama server) and add `--llm`:

```bash
export MMR_LLM_BASE_URL=http://localhost:11434/v1
export MMR_LLM_MODEL=llama3.2
uv run mmr reason --examples 6 --llm
```

The LLM only rephrases the retrieved evidence. It is instructed to cite evidence ids and not to add facts that are not in the evidence; the decision itself comes from retrieval and voting.

## Results

Tables and figures are written to `results/`.

| File | Content |
|---|---|
| `linear_probe.md` | Accuracy, balanced accuracy and macro F1 for each model on the test and external sets |
| `zero_shot.md` | PLIP zero-shot results |
| `stain_robustness.md`, `stain_robustness.png`, `stain_examples.png` | Performance under increasing stain perturbation |
| `attention_phikon_test.png` | Phikon attention maps, one example per class |
| `reasoning.md`, `risk_coverage.png` | Accuracy against coverage for evidence-grounded answers |
| `reasoning_examples_*.md` | Example answers with cited evidence |
| `confusion/` | Confusion matrices |

### Linear probe

| Model | Split | Accuracy | Balanced accuracy | Macro F1 |
|---|---|---|---|---|
| ResNet-50 | test | 0.930 | 0.930 | 0.931 |
| ResNet-50 | external | 0.850 | 0.850 | 0.851 |
| Phikon | test | **0.990** | **0.990** | **0.990** |
| Phikon | external | **0.926** | **0.926** | **0.926** |
| PLIP | test | 0.971 | 0.971 | 0.971 |
| PLIP | external | 0.873 | 0.873 | 0.871 |

Confusion matrices are in `results/confusion/`.

### Zero-shot

| Method | Split | Accuracy | Macro F1 |
|---|---|---|---|
| PLIP zero-shot | test | 0.554 | 0.563 |
| PLIP zero-shot | external | 0.640 | 0.632 |

Chance level for 9 balanced classes is 0.111.

### Stain robustness

![Accuracy under increasing stain perturbation](results/stain_robustness.png)

Accuracy on the in-domain test set under increasing HED stain perturbation:

| Strength | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 |
|---|---|---|---|---|---|
| ResNet-50 | 0.930 | 0.930 | 0.919 | 0.890 | 0.856 |
| Phikon | **0.990** | **0.984** | **0.978** | **0.964** | **0.949** |

At the strongest perturbation, ResNet-50 lost 7.4 points and Phikon 4.1.

![Examples of stain perturbation](results/stain_examples.png)

### Evidence-grounded reasoning

![Risk-coverage curve](results/risk_coverage.png)

| Split | Threshold | Coverage | Accuracy on answered cases |
|---|---|---|---|
| test | 0.0 (answer all) | 100.0% | 99.1% |
| test | 0.9 | 98.0% | 99.8% |
| external | 0.0 (answer all) | 100.0% | 92.6% |
| external | 0.8 | 93.2% | 95.3% |
| external | 0.9 | 88.4% | 97.3% |
| external | image and text agree | 52.3% | 94.1% |

Abstaining on low-confidence cases trades coverage for accuracy: on the external cohort, skipping the 12% least confident cases raised accuracy from 92.6% to 97.3%. Requiring agreement between image retrieval and text knowledge was too strict: it halved coverage without a gain in accuracy. Full tables are in `results/reasoning.md`, example answers in `results/reasoning_examples_external.md`.

Example answer (format):

```
Answer: MUC   Confidence: 0.86
4 of the 5 most similar reference cases are MUC [C1, C2, C4, C5].
The closest text description refers to smooth muscle [K6], so the answer should be checked.
```

### Attention maps

![Phikon attention maps, one example per class](results/attention_phikon_test.png)

## Limitations

- **Patch-level task.** Real pathology works on whole-slide images and patient-level outcomes.
- **In-domain test set.** Training and in-domain test patches are sampled from the same dataset and may come from the same patients, so in-domain scores are optimistic. The external set is the more honest estimate.
- **Synthetic stain shift.** HED perturbation approximates, but does not replace, real scanner and staining differences between hospitals.
- **Small knowledge base.** The text snippets in part C are short, general histology descriptions written for this project.
- **Subsampling.** Results use a balanced sample, not the full datasets, and vary with the random seed.

## Next steps

- Move from patches to **whole-slide images** with attention-based multiple instance learning.
- Test on **real multi-centre data** instead of synthetic stain shift, and compare with stain normalisation and stain augmentation.
- **Calibrate** confidence scores (for example temperature scaling) before using them for abstention.
- Add more pathology foundation models (for example UNI or CONCH) to the benchmark.

## Project structure

```
src/medical_multimodal_reasoning/
├── config.py              paths, classes and settings
├── cli.py                 the mmr command
├── data/                  dataset sampling, loading and stain perturbation
├── models/                encoders and feature extraction
├── evaluation/            linear probe, zero-shot, robustness, attention, metrics
└── reasoning/             knowledge snippets, retrieval, reasoner, evaluation
tests/                     unit tests (no GPU or downloads needed)
notebooks/                 Colab notebook for the full pipeline
```

Run the tests with `uv run pytest`.

## References

- Kather, J. N. et al. (2019). Predicting survival from colorectal cancer histology slides using deep learning: A retrospective multicenter study. *PLOS Medicine*.
- Filiot, A. et al. (2023). Scaling self-supervised learning for histopathology with masked image modeling (Phikon). *medRxiv*.
- Huang, Z. et al. (2023). A visual–language foundation model for pathology image analysis using medical Twitter (PLIP). *Nature Medicine*.