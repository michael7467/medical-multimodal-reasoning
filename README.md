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

_To be filled in after running the pipeline._

### Zero-shot

_To be filled in after running the pipeline._

### Stain robustness

_To be filled in after running the pipeline._

### Evidence-grounded reasoning

_To be filled in after running the pipeline._

## Limitations

- **Patch-level task.** Real pathology works on whole-slide images and patient-level outcomes.
- **In-domain test set.** Training and in-domain test patches are sampled from the same dataset and may come from the same patients, so in-domain scores are optimistic. The external set is the more honest estimate.
- **Synthetic stain shift.** HED perturbation approximates, but does not replace, real scanner and staining differences between hospitals.
- **Small knowledge base.** The text snippets in part C are short, general histology descriptions written for this project.
- **Subsampling.** Results use a balanced sample, not the full datasets, and vary with the random seed.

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
