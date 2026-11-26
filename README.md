# DynForensic-96: Interpretable Handcrafted Features for Synthetic Face Detection (Final 20k Version)

> **Lightweight, Non-Deep-Learning Face Forensics (20,000-Image Benchmark)**  
> Interpretable handcrafted physics, perturbation stability, regional facial anatomy, and sequence-dynamics features for differentiating real photographs (**FFHQ**) vs. AI-generated faces (**StyleGAN v1**).

---

## Final Model Summary

- **Saved Model:** `models/dynforensic_96d_20k_optionA.joblib` (**37.83 MB** compressed)
- **Architecture:** Val-Weighted Stacking Ensemble (`LogisticRegression` meta-learner over Tuned `HistGradientBoostingClassifier` + Tuned `MLPClassifier` + Tuned `ExtraTreesClassifier` + `CalibratedClassifierCV(LinearSVC)`, `StandardScaler`, tuned threshold `0.48`)
- **Feature Representation:** **96-D family (92 aligned active features)** after removing dead constant `S__grad_orient_entropy` and aligning across extraction pipelines
- **Dataset Split (20,000 images, stratified 70 / 15 / 15):**
  - **Train:** `14,000` | **Validation:** `3,000` | **Locked Test:** `3,000`

### Test Set Results (3,000 Locked Test Images)

| Model | Accuracy | ROC-AUC | F1 | Best Params / Notes |
|---|---:|---:|---:|---|
| **Tuned HGB** | 78.40% | 0.8663 | 0.7881 | `lr=0.1, max_leaf_nodes=127, min_samples_leaf=20, l2=1.0` |
| **Tuned MLP** | 80.17% | 0.8782 | 0.8024 | `hidden_layer_sizes=(256, 128), alpha=0.0001` |
| **Tuned ExtraTrees** | 72.83% | 0.8080 | 0.7249 | `n_estimators=300, max_features=0.3, max_depth=None` |
| **Val-Weighted Stack (Final)** | **82.13%** | **0.8969** | **0.8253** | Meta-weights: `HGB=1.993, MLP=2.047, ET=-0.327, SVC=2.164` |

- **Improvement vs 10k Baseline (74.20% Acc / 0.8240 AUC):** **+7.93% Accuracy** | **+0.0729 ROC-AUC**
- **Per-Source Test Generalization:**
  - `pilot_local` (1,552 test images): **82.28% Acc** | **0.8914 AUC**
  - `hf_validation_shard0` (1,448 test images): **81.98% Acc** | **0.9025 AUC**
- **Confusion Matrix (Stack, 3,000 test images):** `[[1198, 302], [234, 1266]]` (Real: 1,198 TN / 302 FP; Fake: 234 FN / 1,266 TP)

> **Scope Note:** This model is trained on aligned `256×256` faces from **FFHQ (Real)** vs. **StyleGAN v1 (Fake)**. Cross-generator generalization to diffusion models or StyleGAN2/3 requires dedicated evaluation.

---

## Repository Structure

```text
├── README.md
├── models/
│   └── dynforensic_96d_20k_optionA.joblib     # Final 20k Stacking Ensemble (37.83 MB)
├── src/
│   ├── test_20k_model.py                      # Single-image inference CLI for final 20k model
│   ├── train_eval_20k_option_a.py             # 70/15/15 Option A tuning & stacking pipeline
│   ├── build_20k_dataset.py                   # 20k feature CSV builder (pilot + HF shard)
│   ├── extract_97d_features.py                # Top-level handcrafted feature extractor
│   ├── extract_91d_features.py                # Base/enhanced + camera hardware features
│   ├── extract_enhanced_features.py           # Spatial, frequency, zone, perturbation & color
│   ├── camera_hardware_features.py            # Bayer CFA, chromatic aberration & corneal features
│   └── sequence_spiral_features.py            # Slice symmetry, Fibonacci spiral & Benford's Law
├── results/
│   ├── features_20000_images_96d.csv          # Verified 20,000-row feature matrix (34 MB)
│   └── results_20k_option_a.json              # Final test metrics & hyperparameters
└── papers/
    ├── RESEARCH_PAPER_DYNFORENSIC_GBT_v2.md   # Research paper (Markdown)
    └── RESEARCH_PAPER_DYNFORENSIC_GBT_v2.pdf  # Research paper (PDF)
```

---

## Dataset Provenance & Integrity (20,000 Images)

- **Source 1 (`pilot_local`, 10,000 images):** 5,000 Real (FFHQ) + 5,000 Fake (StyleGAN v1) `256×256` RGB images.
- **Source 2 (`hf_validation_shard0`, 10,000 images):** `validation-00000-of-00002.parquet` from `TheKernel01/140k-Real-and-Fake-Faces` (5,000 Real + 5,000 Fake `256×256` RGB images).
- **Verified Integrity:**
  - `0` corrupt or unreadable images across all 20,000 files
  - `0` internal or cross-dataset duplicate MD5 byte-hashes (`20,000` unique images)
  - `0` `NaN`, `Inf`, all-zero rows, or duplicate feature vectors in `results/features_20000_images_96d.csv`
  - `0` overlap across Train / Val / Test splits

---

## Quickstart

```bash
conda activate edge-artifact-guard
```

### 1. Test Any Face Image
```bash
python src/test_20k_model.py path/to/face.jpg
```

### 2. Reproduce 20k Training & Evaluation
```bash
python src/train_eval_20k_option_a.py
```

### 3. Rebuild the 20k Feature Matrix (requires HF dataset shard)
```bash
HF_HUB_DISABLE_XET=1 python src/build_20k_dataset.py
```

---

## Feature Architecture (92 Aligned Active Features)

| Prefix | Count | Forensic Signal |
|---|---:|---|
| `S__` | 24 | Gradients, structure tensor coherence, edges, high-pass noise residuals, 2D FFT spectrum |
| `Z__` | 15 | Facial zone statistics (forehead, eyes, nose, mouth, cheeks) |
| `P__` | 21 | Perturbation stability ($\Delta$ under JPEG Q=70, 50% resize, Gaussian blur $\sigma=1$) |
| `C__` | 8 | YCbCr residual variance, cross-channel correlations & HSV saturation |
| `B__` | 3 | Bilateral facial symmetry (`l1_diff`, `corr`, `grad_diff`) |
| `M__` | 2 | Multi-scale structure coherence |
| `A__` | 4 | Radial & tangential optical chromatic aberration |
| `D__` | 5 | Bayer CFA demosaicing interpolation & Nyquist peaks |
| `N__` | 1 | Sensor SNR estimate (`N__sensor_snr_estimate`) |
| `E__` | 3 | Bilateral corneal specular reflection consistency |
| `SEQ__` | 6 | Slice symmetry variance, Fibonacci spiral autocorrelation, Benford's Law KL divergence |
