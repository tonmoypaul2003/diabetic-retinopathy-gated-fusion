# Diabetic Retinopathy Grading with Gated Hybrid CNNs

A reproducible Python training pipeline for **five-class diabetic retinopathy severity classification** using the **APTOS 2019 Blindness Detection** retinal fundus dataset. This repository is a code-only refactoring of an experimental research notebook: no notebook, retinal images, model checkpoints, or experiment results are included.

## Overview

The pipeline applies CLAHE to the luminance channel of each fundus image, extracts ImageNet-pretrained features from two or three CNN backbones, and combines the pooled features using **learnable sample-dependent softmax gates**. A batch-normalized classification head predicts one of five diabetic retinopathy grades (0–4).

### Available architectures

| CLI model name | Backbones |
|---|---|
| `inceptionv3-efficientnetb3` | InceptionV3 + EfficientNetB3 |
| `densenet121-inceptionv3` | DenseNet121 + InceptionV3 |
| `xception-efficientnetb3` | Xception + EfficientNetB3 |
| `xception-resnet50` | Xception + ResNet50 |
| `densenet121-xception` | DenseNet121 + Xception |
| `xception-densenet121-efficientnetb3` | Xception + DenseNet121 + EfficientNetB3 (sequential gated fusion) |
| `convnexttiny-inceptionv3` | ConvNeXtTiny + InceptionV3 |

## Dataset

Download the [APTOS 2019 Blindness Detection dataset](https://www.kaggle.com/competitions/aptos2019-blindness-detection) separately and arrange it as:

```text
data/
  train.csv
  train_images/
    <id_code>.png
```

The CSV must contain `id_code` and `diagnosis` (integer labels 0–4). The dataset is **not** distributed in this repository. Respect the dataset's license and competition terms.

## Installation

Python 3.10–3.12 is recommended, with a compatible GPU-enabled TensorFlow environment for practical training.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install "tensorflow>=2.16,<2.20" "numpy>=1.26,<2.2" "pandas>=2.0" "opencv-python-headless>=4.8" "scikit-learn>=1.3"
```

## Usage

Train one hybrid model:

```bash
python train.py --csv data/train.csv --images data/train_images \
  --model inceptionv3-efficientnetb3 --epochs 50 --batch-size 32 \
  --output ../dr-experiments
```

Train all seven models sequentially (requires substantial GPU time and memory):

```bash
python train.py --csv data/train.csv --images data/train_images --model all --output ../dr-experiments
```

Use `python train.py --help` for other settings (image size, patience, learning rate, trainable backbone layers, and seed). The default image size is 224×224. ImageNet backbone weights are downloaded on first use.

## Method

1. Read image IDs and five-grade diagnoses from the APTOS training CSV.
2. Resize to 224×224 and apply CLAHE (clip limit 2.0, 8×8 tile grid) to LAB luminance; cache preprocessed PNGs.
3. Perform a stratified, reproducible **70% train / 15% validation / 15% test** split *before* dataset batching and shuffling.
4. Feed each branch with its appropriate ImageNet preprocessing. The backbone is invoked in inference mode for stable batch-normalization behavior; the last 30 layers are marked trainable by default.
5. Global-average-pool each branch and project features to 512 dimensions. A two-output softmax gate learns how much each branch contributes. Triple fusion applies the gate sequentially.
6. Train with Adam (initial learning rate `1e-4`), weighted sparse cross-entropy via training-set class weights, a 10-epoch step-decay schedule, and early stopping (patience 5).
7. Evaluate the held-out test partition and save outputs **outside the repository** using the `--output` argument.

## Evaluation and generated artifacts

The script calculates accuracy, balanced accuracy, macro precision, macro sensitivity/recall, macro specificity, macro F1, macro G-mean, Matthews correlation coefficient, quadratic weighted kappa, and multiclass one-vs-rest AUC where defined. Each run produces training history, a classification report, a confusion matrix, predictions with actual image filenames, and Keras model/weights files.

**No performance results are claimed here.** Results depend on the environment, split, training, and model. This is research software, **not a clinical diagnostic device**.

## Repository contents

```text
train.py     # preprocessing, model definitions, training, evaluation, CLI
README.md    # project description and reproduction instructions
```

Keep experiment outputs and dataset files out of Git. The usage examples intentionally direct outputs to `../dr-experiments` (outside the repository).

## Dataset citation

```bibtex
@misc{aptos2019,
    author       = {Karthik and Maggie and Sohier Dane},
    title        = {{APTOS 2019 Blindness Detection}},
    year         = {2019},
    howpublished = {Kaggle Competition Dataset},
    url          = {https://www.kaggle.com/competitions/aptos2019-blindness-detection}
}
```
