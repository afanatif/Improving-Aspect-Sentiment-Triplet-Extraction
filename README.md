# Improving Aspect Sentiment Triplet Extraction

<p align="center">
  <b>Unified BERT--CRF sequence labeling for Aspect Sentiment Triplet Extraction (ASTE)</b><br>
  <i>Contrastive augmentation · polarity-weighted loss · exact-match triplet evaluation</i>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9%2B-blue">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c">
  <img alt="Transformers" src="https://img.shields.io/badge/HuggingFace-Transformers-yellow">
  <img alt="Task" src="https://img.shields.io/badge/Task-ASTE-purple">
</p>

## Overview

This repository contains the implementation for the research project:

> **Improving Aspect Sentiment Triplet Extraction via Contrastive Data Augmentation and Unified Sequence Labeling**

Aspect Sentiment Triplet Extraction (ASTE) finds complete opinion triplets from review text:

```text
(aspect term, opinion term, sentiment polarity)
```

For example:

```text
"the food was great but the service was slow"
→ (food, great, POS)
→ (service, slow, NEG)
```

The project compares local pipeline and grid-tagging baselines against a unified BERT--CRF tagger that predicts polarity-aware BIOES labels in one pass.

## Key Ideas

- **Unified sequence labeling**: aspect, opinion, and polarity are encoded in one BIOES tag space.
- **BERT + CRF decoder**: BERT provides contextual token representations; CRF improves structured tag decoding.
- **Polarity-weighted loss**: inverse-frequency class weights help underrepresented sentiment classes.
- **Contrastive augmentation**: polarity inversion, WordNet synonym substitution, and negation-based examples are implemented and evaluated.
- **Reproducible evaluation**: exact-match triplet Precision, Recall, F1, per-class F1, ablations, and error analysis.

## Results Snapshot

Local results are computed on the ASTE-Data-V2 SemEval-2014 Restaurant and Laptop splits.

| Model | Restaurant F1 | Laptop F1 |
|---|---:|---:|
| Pipeline baseline | 42.21 | 23.57 |
| Grid baseline | 0.61 | 0.00 |
| Augmented BERT--CRF | 68.74 | 57.46 |
| **Weighted BERT--CRF** | **71.15** | **58.33** |

> Note: Published systems such as MiniConGTS and ASTE-Transformer are included in the paper as contextual comparisons. This repository focuses on a clean, reproducible local implementation rather than claiming state-of-the-art performance.

## Repository Structure

```text
.
├── augment.py              # Contrastive data augmentation
├── baseline_grid.py        # Token-pair grid baseline
├── baseline_pipeline.py    # Pipeline baseline: ATE -> OTE -> polarity
├── error_analysis.py       # Subset and polarity-confusion analysis
├── evaluate.py             # Metrics, comparisons, LaTeX table generation
├── my_model.py             # Unified BERT--CRF model
├── pipeline.py             # End-to-end helper pipeline
├── train_baseline.py       # Baseline training entry point
├── train_my_model.py       # Unified model training entry point
├── utils.py                # Preprocessing, tagging, decoding, metrics
├── paper/
│   └── aste_ieee_paper.tex # IEEE-style manuscript
├── results/                # Cached metrics and LaTeX result tables
└── requirements.txt
```

Large generated artifacts are intentionally ignored:

- `checkpoints/`
- `data/raw/`
- `data/processed/`
- `data/augmented/`
- Python cache files

This keeps the GitHub repository lightweight and avoids redistributing dataset/checkpoint files.

## Installation

Python 3.9+ is recommended.

```bash
pip install -r requirements.txt
```

For GPU training, install a CUDA-enabled PyTorch build that matches your system.

## Dataset

The experiments use the refined ASTE-Data-V2 splits derived from SemEval-2014 Task 4.

Dataset source:

```text
https://github.com/xuuuluuu/SemEval-Triplet-data
```

Place the ASTE data under:

```text
data/raw/ASTE-Data-V2-EMNLP2020/
```

Expected folders:

```text
data/raw/ASTE-Data-V2-EMNLP2020/14res/
data/raw/ASTE-Data-V2-EMNLP2020/14lap/
```

Each folder should contain:

```text
train_triplets.txt
dev_triplets.txt
test_triplets.txt
```

## Reproducing the Project

### 1. Preprocess data

```bash
python utils.py --use_aste_v2_source --domains restaurant laptop
```

This creates tokenized BIOES-tagged files under `data/processed/`.

### 2. Train local baselines

```bash
python train_baseline.py
```

This trains:

- pipeline baseline
- grid-tagging baseline

### 3. Train unified BERT--CRF model

```bash
python train_my_model.py
```

This runs augmentation and trains the unified model.

### 4. Evaluate models and ablations

```bash
python evaluate.py
```

Generated outputs are saved under `results/`.

### 5. Run error analysis

```bash
python error_analysis.py
```

This produces subset-level error statistics and polarity confusion results.

## Paper

The IEEE-style LaTeX paper is available at:

```text
paper/aste_ieee_paper.tex
```

Compile with:

```bash
pdflatex paper/aste_ieee_paper.tex
```

If using MiKTeX or TeX Live, install packages for `IEEEtran`, `booktabs`, `tikz`, and `pgfplots` if prompted.

## Important Notes

- The best local overall result comes from the **weighted BERT--CRF** configuration.
- Augmentation improves minority-polarity exposure but can introduce label noise.
- Neutral triplets remain difficult, especially in the Laptop split.
- The local grid baseline is an implemented baseline, not a reproduction of MiniConGTS.

## Authors

**Afan Atif** and **Hamid Ashraf**  
BS Artificial Intelligence  
FAST National University of Computer and Emerging Sciences (FAST NUCES), Islamabad, Pakistan

## Citation

If you use this repository for coursework or research, please cite the project paper in `paper/aste_ieee_paper.tex` and the original SemEval/ASTE-Data-V2 sources.

## License

No license has been added yet. Please contact the authors before reuse beyond academic evaluation.
