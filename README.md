# Industrial Vision Demo 01 — NEU steel surface defect classification

A small, runnable PyTorch project for classifying six hot-rolled steel surface defect categories. It supports Apple Silicon MPS and CPU. It is an educational baseline, not a production inspection system.

## 1. Environment

Recommended: Python 3.12 in a virtual environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check MPS:

```bash
python -c "import torch; print(torch.__version__); print('MPS:', torch.backends.mps.is_available())"
```

## 2. Dataset

Use the **NEU Surface Defect Database (NEU-CLS)** from Northeastern University. It contains 1,800 grayscale 200×200 images across six classes (300 images per class).

Official dataset page: https://faculty.neu.edu.cn/songkechen/en/zdylm/263270/list/index.htm

Download and extract it. The preparation script expects one directory per class, for example:

```text
/path/to/NEU-CLS/
  crazing/             # or Cr/
  inclusion/           # or In/
  patches/             # or Pa/
  pitted_surface/      # or PS/
  rolled-in_scale/     # or RS/
  scratches/           # or Sc/
```

The script also searches recursively for directories whose names match these class names/aliases. If the archive has a different layout, inspect it and pass the directory containing the six class folders.

Prepare a deterministic, stratified 70/15/15 split:

```bash
python src/prepare_data.py --source /absolute/path/to/NEU-CLS --output data/neu --seed 42
```

Expected result:

```text
data/neu/
  train/<class>/*.jpg
  val/<class>/*.jpg
  test/<class>/*.jpg
```

## 3. Train on Apple GPU (MPS)

```bash
python src/train.py --data data/neu --device mps --epochs 20 --batch-size 32 --img-size 224
```

If MPS is unavailable, use `--device cpu`. On a 24 GB Apple Silicon Mac, start with batch size 8 or 16. If you see memory pressure, reduce to 8 or 4. `--workers 0` is the default for macOS stability.

By default, the script uses ImageNet-pretrained ResNet18 weights (downloaded once by torchvision). To avoid downloading weights, add `--no-pretrained`.

Outputs are written to `outputs/`:
- `best_model.pth`: best validation-accuracy checkpoint
- `training_curves.png`: loss and accuracy curves
- `class_names.json`: class index mapping

## 4. Evaluate on the held-out test set

```bash
python src/evaluate.py --data data/neu --checkpoint outputs/best_model.pth --device mps
```

Prints accuracy, classification report, and confusion matrix; saves `outputs/confusion_matrix.png`.

## 5. Predict one image

```bash
python src/predict.py --checkpoint outputs/best_model.pth --image /path/to/a/steel-surface-image.jpg --device mps
```

## 6. What to learn from this demo

1. Dataset layout, stratified splitting, and leakage prevention.
2. Image transforms and augmentation.
3. ResNet18 transfer learning and cross-entropy loss.
4. Training/validation loops, optimizer, scheduler, and checkpointing.
5. Test metrics, per-class precision/recall/F1, and confusion matrix.
6. Single-image inference.

## Important limitations

- NEU-CLS is a small, curated academic dataset. High test accuracy on this split does not establish factory readiness.
- This project classifies an image/patch into one class. It does **not** locate defects or draw bounding boxes. Use NEU-DET and a detector such as YOLO for localization.
- Keep a genuinely separate test set. Do not tune hyperparameters against test metrics.
- In production, evaluate false-negative rate, false-call rate, latency, robustness to lighting/material changes, and performance on data from different production lines.
