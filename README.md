# COIL-20 Image Classification — Execution Guide

## Overview
This project implements two approaches to object classification on the COIL-20 dataset:
1. **Classical ML Pipeline** — HOG/LBP features + PCA/LDA + SVM
2. **Deep Learning** — Transfer Learning with MobileNetV2

---

## Dataset
Place the COIL-20 dataset folder inside the `MAKINGMODEL` directory:
```
MAKINGMODEL/
└── coil-20-proc/
    ├── obj1__0.png
    ├── obj1__5.png
    └── ...
```
Dataset available at: https://www.cs.columbia.edu/CAVE/software/softlib/coil-20.php

---

## Requirements

### Install dependencies:
```bash
pip3 install torch torchvision
pip3 install scikit-learn scikit-image
pip3 install opencv-python
pip3 install matplotlib seaborn
pip3 install tqdm
```

---

## File Structure
```
MAKINGMODEL/
├── coil-20-proc/          # Dataset folder
├── train.py               # Deep learning (MobileNetV2)
├── classical_final.py     # Classical ML pipeline
├── learning_curves.py     # Learning curve plots
└── README.md              # This file
```

---

## Execution

### Step 1 — Classical Pipeline (HOG/LBP + PCA/LDA + SVM)
```bash
python3 classical_final.py
```
**Output files generated:**
- `confusion_matrices.png` — Confusion matrices for all 4 pipelines
- Terminal output with classification reports and final summary table

**What it runs:**
- Preprocessing → Feature Extraction (HOG + LBP) → Normalization → Train/Test Split → GridSearchCV with 5-fold CV → Evaluation

---

### Step 2 — Learning Curves
```bash
python3 learning_curves.py
```
**Output files generated:**
- `learning_curves.png` — Learning curves for all 4 pipelines

> Note: Run `classical_final.py` before this. Takes ~2-3 minutes.

---

### Step 3 — Deep Learning (MobileNetV2 Transfer Learning)
```bash
python3 train.py
```
**Output files generated:**
- `best_model.pth` — Best model checkpoint
- `training_curves.png` — Training and validation loss/accuracy curves
- Terminal output with per-class classification report

> Note: Automatically uses Apple MPS (Metal) GPU if available, otherwise falls back to CPU.

---

## Expected Results

| Method | Test Accuracy |
|---|---|
| HOG + PCA + SVM | 100.00% |
| HOG + LDA + SVM | 98.96% |
| LBP + PCA + SVM | 95.14% |
| LBP + LDA + SVM | 95.49% |
| MobileNetV2 (Transfer Learning) | 99.31% |

---

## Notes
- All pipelines use a stratified 80/20 train/test split with `random_state=42`
- PCA and LDA are fit on training data only — no data leakage
- MobileNetV2 backbone is frozen; only the classifier head is trained
- Tested on Python 3.9, Apple M5 Pro (MPS backend)
