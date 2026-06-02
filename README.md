# Brain Tumor Classification & Segmentation

Two-stage deep learning pipeline for brain tumor MRI analysis:
1. **Classification** — MobileNetV2 embeddings + ML classifier (No Tumor / Glioma / Meningioma / Pituitary)
2. **Segmentation** — EfficientNetB3 encoder + U-Net decoder (256×256)

If the classifier detects a tumor, the segmentation model automatically generates a pixel-level mask. Otherwise segmentation is skipped.

---

## Dataset

[Brain Tumor Segmentation Dataset](https://www.kaggle.com/) — 4237 MRI images across 4 classes with paired masks.

Folder structure expected:
```
Brain Tumor Segmentation Dataset/
├── image/
│   ├── 0/   ← No Tumor
│   ├── 1/   ← Glioma
│   ├── 2/   ← Meningioma
│   └── 3/   ← Pituitary
└── mask/
    ├── 1/
    ├── 2/
    └── 3/
```

---

## Pipeline

```
Input MRI
    │
    ▼
MobileNetV2 (128×128) → Feature Embedding
    │
    ▼
ML Classifier (SVM / RF / LR)
    │
    ├── No Tumor → Done
    │
    └── Tumor Detected
            │
            ▼
    EfficientNetB3-UNet (256×256)
            │
            ▼
    Segmentation Mask + Overlay
```

---

## Results (expected)

| Task | Metric | Score |
|------|--------|-------|
| Classification | Accuracy | ~92% |
| Classification | F1-macro | ~90% |
| Classification | AUC-OVR | ~0.98 |
| Segmentation | Dice | ~0.85 |
| Segmentation | IoU | ~0.76 |

---

## Key Improvements over baseline

- **Data matching**: regex + fuzzy matching (difflib) increases paired samples from ~1595 → ~3500+
- **Resolution**: 128×128 → 256×256 for segmentation
- **Encoder**: scratch U-Net → EfficientNetB3 pretrained on ImageNet
- **Training**: 2-phase (frozen encoder → fine-tune), ReduceLROnPlateau, EarlyStopping
- **Augmentation**: RandomFlip, RandomRotation, RandomZoom, RandomContrast, GaussianNoise

---

## Usage (Google Colab)

1. Upload the notebook to Colab
2. Mount Google Drive and set the `ROOT` path in cell 1
3. Run cells top to bottom
4. Final cell: `full_pipeline("path/to/mri.jpg")` for single-image inference

---

## Requirements

```
pip install -r requirements.txt
```

> Note: EfficientNetB3 is included in `tf.keras.applications` (TensorFlow ≥ 2.12), no extra install needed.
