# DynForensic-97: Interpretable Handcrafted Features and Sequence Dynamics for Synthetic Face Detection

**Pranav Thobhani**  
*Department of Computer Science & Information Systems*  
*Birla Institute of Technology and Science (BITS), Pilani*  
`f20240060@hyderabad.bits-pilani.ac.in`

---

## Abstract

Deep learning approaches to synthetic face detection predominantly deploy multi-million-parameter neural networks that achieve high closed-set accuracy yet suffer from decision opacity, high computational overhead, and susceptibility to generator-specific artifacts. In this work, we investigate **DynForensic-97**, an ultra-lightweight, 97-dimensional handcrafted feature representation grounded in optical texture statistics, biological symmetry geometry, and differential perturbation dynamics. DynForensic-97 integrates:

1. **Sensor-Motivated & Optical Texture Features (16-D):** Regional high-pass noise residuals in facial zones, Bayer Color Filter Array (CFA) spectral energy ratios, lateral chromatic aberration (LCA), and corneal specular disparity.
2. **Sequence Dynamics & Statistical Laws (6-D):** Vertical facial-slice hemiface asymmetry progressions ($\Delta S_k$), spatial gradient sampling along a Fibonacci logarithmic spiral ($r(\theta) = a \cdot \phi^{2\theta/\pi}$), and Benford's first-digit law KL divergence on gradient magnitudes.
3. **Classical Optical & Perturbation Features (75-D):** Differential response dynamics ($\Delta\Phi$) under controlled low-magnitude perturbations (JPEG, resizing, blur), multi-scale structure tensor coherence, facial anatomical zones, bilateral symmetry, color channel coupling, and gradient moments.

Evaluated across **10,000 images** on a single generator pair (5,000 FFHQ real faces, 5,000 StyleGAN v1 synthetic faces) downsampled to 256×256 pixels, over a 5-seed stratified 70/30 holdout protocol ($N=3,000$ unseen test images per split), a soft-voting ensemble (Linear SVM + HistGradientBoosting + Logistic Regression) achieves a 5-seed mean accuracy of **75.21% ± 1.00%** and **ROC-AUC of 0.8308 ± 0.0091** (74.70% accuracy / 0.8268 AUC on the reference seed-42 split). On an Apple Silicon CPU (arm64, 8 logical cores), feature extraction requires **50.1 ms per image** (20 FPS single-core throughput), classifier inference requires **0.59 ms**, and the serialized voting ensemble occupies **0.62 MB**.

A multi-seed paired ablation demonstrates that the 75-D base features establish the foundation (AUC $0.8216 \pm 0.0097$). Incorporating the sensor-motivated block yields a paired $\Delta\text{AUC}$ of $+0.0045 \pm 0.0028$ (whose 95% bootstrap CI on seed 42 includes zero, $[−0.0008, +0.0108]$), while the sequence block yields $+0.0039 \pm 0.0017$ (whose 95% bootstrap CI on seed 42 excludes zero, $[+0.0009, +0.0114]$); both blocks provide comparable marginal gains that cannot be statistically distinguished from one another. Crucially, a granular sub-block ablation reveals that camera-physics cues (Bayer CFA $\Delta\text{AUC} = -0.0015$, chromatic aberration $+0.0009$, corneal disparity $0.0000$) provide no detectable lift on 256×256 downsampled crops; rather, localized high-pass residual texture statistics are the only sub-block with a positive delta that is large relative to its spread ($+0.0041 \pm 0.0016$). Furthermore, drop-block analysis demonstrates that perturbation stability is the primary driver of performance, costing **−0.0489 AUC** when removed from the full model. Because FFHQ images originated as Flickr JPEGs before alignment, we discuss the critical possibility that perturbation stability may partially reflect pre-existing compression and processing histories rather than generative synthesis alone. DynForensic-97 is positioned as an explainable, edge-deployable baseline.

> **Evaluation Scope & Constraints:** This evaluation is conducted exclusively on FFHQ vs. StyleGAN (v1) at 256×256 resolution. Cross-generator generalization (e.g., to latent diffusion models) and external stress-testing under post-processing remain unvalidated.

**Keywords:** Deepfake Detection, Image Forensics, Sensor-Motivated Features, Benford's Law, Biological Asymmetry, Perturbation Stability, Explainable AI, Edge Forensics.

---

## 1. Introduction

Generative models—spanning Generative Adversarial Networks (StyleGAN, ProjectedGAN) and Latent Diffusion Models (Stable Diffusion, Midjourney, Flux)—have lowered the technical barrier for synthesizing photo-realistic human faces. These synthetic portraits accurately mimic skin tones, complex hair strands, and lighting reflections. Consequently, weaponized synthetic media poses threats to biometric verification, identity integrity, and information security.

Mainstream detection approaches rely on deep convolutional neural networks (e.g., EfficientNet, Xception, ResNet) or vision transformers (ViT, Swin). While these architectures attain high closed-set accuracy on in-distribution benchmarks (e.g., Wang et al., 2020; Frank et al., 2020), forensic literature highlights four fundamental vulnerabilities:

1. **Computational Heaviness & Latency:** State-of-the-art deep networks demand multi-hundred megaFLOPs to gigaFLOPs of compute per image and dedicated GPU acceleration, rendering them impractical for resource-constrained edge gateways or real-time mobile verification pipelines.
2. **Opaque Interpretability:** Deep networks function as statistical pattern recognizers without explicit grounding in physical or optical laws. When a deep model flags a face as synthetic, it cannot provide an auditable forensic explanation admissible in judicial or regulatory contexts.
3. **Fragility to Domain Shifts:** Deep networks often overfit to idiosyncratic high-frequency generator footprints (e.g., specific deconvolution artifacts or latent code regularities), suffering significant accuracy degradation under spatial post-processing.
4. **Neglect of Interpretable Invariants:** Deep architectures bypass explicit mathematical modeling of facial biological growth patterns, localized tissue consistency, and differential stability under spatial transformations.

### 1.1 The DynForensic-97 Approach

Rather than optimizing an unconstrained black-box neural network, DynForensic-97 investigates an interpretable, 97-dimensional handcrafted feature representation. We deliberately accept a lower in-distribution accuracy (75.2% vs. >95% for deep CNNs) in exchange for:
- Full forensic interpretability where every feature corresponds to a concrete mathematical or optical property.
- Ultra-low computational overhead (~50 ms extraction on a single CPU core, ~0.59 ms inference; 0.62 MB voting ensemble footprint).
- Hypotheses grounded in biological facial geometry and perturbation dynamics.

### 1.2 Summary of Contributions

- **Formulation of Multi-Domain Forensic Signals:** We integrate sensor-motivated texture features (zonal high-pass residuals, Bayer CFA spectral energy, chromatic aberration), sequence dynamics (vertical slice asymmetry sequences, Fibonacci spiral gradients), and statistical laws (Benford's first-digit law KL divergence).
- **Multi-Seed Ablation & Sub-Block Decomposition:** Across a 5-seed stratified 70/30 holdout protocol on 10,000 images, we report paired $\Delta\text{AUC}$ across independent splits. A granular sub-block ablation proves that physical sensor features (CFA, CA) provide no detectable lift on 256×256 crops, while zonal residual variance provides the actual discriminative signal.
- **Standalone and Drop-Block Performance Decomposition:** By evaluating each feature block in isolation and measuring drop-block loss from the full 97-D model, we show that perturbation stability (21-D) achieves 0.7236 AUC standalone and costs −0.0489 AUC when removed, identifying it as the primary driver of classification power.
- **Critical & Honest Limitations Analysis:** We examine the impact of downsampling and compression history on sensor features, the divergence of 8-bit gradients from ideal Benford conditions, and family-wise error rates under multiple testing.

---

## 2. Related Work

### 2.1 Spatial and Frequency Forensics

Wang et al. (2020) demonstrated that CNN classifiers trained on ProGAN can detect diverse generator outputs with high in-distribution accuracy, though performance varies under post-processing. Frank et al. (2020) and Durall et al. (2020) observed that up-convolution and transposed convolutions in GAN generators induce spectral anomalies in 2D Discrete Fourier and Cosine Transform power spectra. While effective, purely frequency-based global signatures can conflate generative artifacts with standard image sharpening, JPEG ringing, or camera sensor noise.

### 2.2 Physical and Biological Forensics

Popescu & Farid (2005) pioneered Color Filter Array (CFA) interpolation detection for image tampering. Ciftci et al. (FakeCatcher) extracted photoplethysmography (PPG) signals across facial segments to verify biological pulse liveness in video. Hu et al. investigated corneal specular reflection discrepancies in StyleGAN portraits. DynForensic-97 extends this physical paradigm to static single images by compressing sensor-inspired statistics, optical dispersion, and biological geometry into a unified vector.

### 2.3 Perturbation & Robustness Analysis

Chai et al. (2020) demonstrated that synthetic images often exhibit distinct stability profiles under spatial transformations. By measuring differential feature response $\Delta\Phi = |\Phi(I) - \Phi(\mathcal{T}(I))|$ under controlled perturbations (JPEG compression, downsampling, Gaussian blur), detectors can capture synthetic representation fragility.

### 2.4 Sensor-Motivated Features & Resolution Constraints

While optical and sensor physics (such as Bayer CFA demosaicing periodicity and lateral chromatic aberration) provide powerful forensic cues in full-resolution raw or uncompressed captures, their applicability to web-scale facial benchmarks is severely constrained by spatial downsampling. The benchmark evaluated in this work consists of 256×256 crops downsampled from 1024×1024 originals. Spatial downsampling by a factor of 4× averages pixel neighborhoods and effectively destroys high-frequency Bayer demosaicing lattices at the physical Nyquist frequency. Furthermore, transposed convolutions in generative upsampling can independently produce periodic high-frequency spectral artifacts.

In DynForensic-97, we retain these features not as proof of camera hardware provenance, but as **sensor-motivated high-frequency texture descriptors**. As demonstrated in our granular ablation study (§6.2), physical cues (Bayer CFA periodicity, chromatic aberration, corneal disparity) contribute no detectable lift on 256×256 imagery; rather, the entire performance contribution of this block is driven by localized high-pass residual texture statistics.

---

## 3. Theoretical Framework & Methodology

```
+----------------------------------------------------------------------------------------------------+
|                                    DYNFORENSIC-97 ARCHITECTURE                                     |
+----------------------------------------------------------------------------------------------------+
|                                      INPUT: RGB Face (256x256)                                     |
+----------------------------------------------------------------------------------------------------+
                                                  |
         +----------------------------------------+----------------------------------------+
         |                                        |                                        |
+------------------+                    +--------------------+                   +--------------------+
|   BRANCH 1:      |                    |    BRANCH 2:       |                   |    BRANCH 3:       |
| SENSOR-MOTIVATED |                    | SEQUENCE DYNAMICS  |                   | STATIC OPTICAL &   |
|  TEXTURE STATS   |                    | & STATISTICAL LAWS |                   | PERTURBATION       |
+------------------+                    +--------------------+                   +--------------------+
| • Bayer CFA      |                    | • Vertical Slice   |                   | • Sobel/Scharr     |
|   Spectral Ratio |                    |   Symmetry (8 Lvl) |                   |   Gradient Moments |
| • Lateral        |                    | • Fibonacci Golden |                   | • High-Pass Sensor |
|   Chromatic      |                    |   Spiral Trajectory|                   |   Noise Residuals  |
|   Aberration     |                    | • Benford's 1st-   |                   | • Structure Tensor |
| • Zonal Residual |                    |   Digit Law (KL)   |                   |   Coherence (Multi)|
|   Variance/Kurt  |                    | • Dyadic / Golden  |                   | • 2D FFT Radial    |
| • Corneal Spec-  |                    |   Resonance Ratio  |                   |   Power Law Slope  |
|   ular Disparity |                    |                    |                   | • Facial Zones &   |
| (16 Features)    |                    | (6 Features)       |                   |   Delta-Phi Dynamics|
+------------------+                    +--------------------+                   +--------------------+
         |                                        |                                        |
         +----------------------------------------+----------------------------------------+
                                                  |
                                +-------------------------------------+
                                |   CONCATENATED 97-D FEATURE VECTOR  |
                                +-------------------------------------+
                                                   |
                                +-------------------------------------+
                                |    LIGHTWEIGHT ENSEMBLE CLASSIFIER  |
                                |    (Linear SVM + HistGBM + LogReg)  |
                                +-------------------------------------+
                                                   |
                                +-------------------------------------+
                                | VERDICT: P(Synthetic) & Feature Map |
                                +-------------------------------------+
```

---

### 3.1 Feature Formulation 1: Vertical Facial Slice Symmetry Sequence (VFSSS)

Human faces possess subtle biological micro-asymmetries resulting from unilateral mastication, embryonic development, and muscular tone. Crucially, biological asymmetry is non-uniform across vertical anatomical levels: rigid frontal skeletal structures produce low lateral deviation, whereas cartilaginous regions (nasal bridge, philtrum, lips) exhibit greater lateral divergence.

Conversely, generative neural architectures synthesize facial halves by mapping latent vectors $w \in \mathcal{W}$ through spatially shared, symmetric convolutional layers. This architectural coupling frequently enforces an unnaturally uniform asymmetry progression from top to bottom.

To quantify this dynamic, we segment the normalized grayscale face $I \in \mathbb{R}^{H \times W}$ into $K = 8$ horizontal anatomical slices $S_k$:

$$\Delta S_k = \frac{1}{\frac{H}{K} \cdot \frac{W}{2}} \sum_{y=(k-1)\frac{H}{K}}^{k\frac{H}{K}} \sum_{x=0}^{\frac{W}{2}-1} \left| I(y, x) - I(y, W - 1 - x) \right|$$

We then extract the slice sequence variance and kurtosis:

$$\text{SEQ\_\_sym\_slice\_variance} = \frac{1}{K} \sum_{k=1}^K (\Delta S_k - \mu_{\Delta S})^2$$

$$\text{SEQ\_\_sym\_slice\_kurt} = \frac{\frac{1}{K}\sum_{k=1}^K (\Delta S_k - \mu_{\Delta S})^4}{\left(\text{SEQ\_\_sym\_slice\_variance}\right)^2}$$

In two-sample t-tests on 1,000 samples, real faces demonstrated higher slice-sequence variance ($\mu = 0.0566$) than synthetic faces ($\mu = 0.0457$, $t = 5.78, p = 1.10 \times 10^{-8}$). Under strict Bonferroni correction for 97 tests ($\alpha/97 \approx 5.15 \times 10^{-4}$), this feature remains strongly significant ($p \ll 5.15 \times 10^{-4}$).

---

### 3.2 Feature Formulation 2: Fibonacci Logarithmic Spiral Dynamics

As a motivating geometric hypothesis, natural organic growth patterns frequently exhibit logarithmic spiral characteristics ($\phi = \frac{1+\sqrt{5}}{2} \approx 1.618$). In contrast, convolutional generators operate on rectilinear grids using dyadic ($2^k$) stride-2 upsampling filters, which tend to over-smooth continuous logarithmic trajectories.

We sample gradients along a Fibonacci logarithmic spiral originating from facial center $(x_c, y_c) = (W/2, H/2)$:

$$r(\theta) = a \cdot \phi^{\frac{2\theta}{\pi}}, \quad \theta \in [0, 8\pi]$$

$$x(\theta) = x_c + r(\theta)\cos(\theta), \quad y(\theta) = y_c + r(\theta)\sin(\theta)$$

Along the 1D sampled sequence $V[n] = I(y(\theta_n), x(\theta_n))$, we calculate sequential gradient variation and lag-1 autocorrelation:

$$\text{SEQ\_\_fib\_spiral\_grad\_var} = \text{Var}\left( V[n+1] - V[n] \right)$$

$$\text{SEQ\_\_fib\_spiral\_autocorr} = \frac{\sum_{n} (D[n] - \mu_D)(D[n+1] - \mu_D)}{\sum_{n} (D[n] - \mu_D)^2}, \quad D[n] = V[n+1] - V[n]$$

Pilot t-tests on 1,000 samples showed real images having higher variation ($\mu = 9.076$) than GAN reconstructions ($\mu = 7.952$, $p = 0.018$). We note that $p = 0.018$ does not survive Bonferroni correction across 97 tests; we therefore classify this feature as an exploratory geometric descriptor.

---

### 3.3 Feature Formulation 3: Benford's First-Digit Law Divergence

Benford's Law predicts the probability distribution of the first significant digit $d \in \{1, \dots, 9\}$ in scale-invariant measurements:

$$P_{\text{Benford}}(d) = \log_{10}\left(1 + \frac{1}{d}\right)$$

**Applicability Caveat:** Because 8-bit spatial image gradients span a limited range ($1 \le |\nabla I| \le 255$, less than 2.5 orders of magnitude), image gradients do not strictly satisfy the infinite-scale conditions of Benford's Law. Nonetheless, real optical shot noise and natural scene textures produce an empirical first-digit distribution that differs characteristically from synthetic images, whose pixel intensities undergo LeakyReLU clipping and weight normalization.

We compute spatial gradient magnitudes $M(x, y) = \sqrt{G_x^2 + G_y^2}$ and measure the Kullback-Leibler (KL) divergence from the nominal Benford distribution:

$$\text{SEQ\_\_benford\_kl\_div} = D_{\text{KL}}(P_{\text{obs}} \parallel P_{\text{Benford}}) = \sum_{d=1}^9 P_{\text{obs}}(d) \ln\left(\frac{P_{\text{obs}}(d)}{P_{\text{Benford}}(d)}\right)$$

Empirically, this divergence serves as an individual discriminator, ranking **#2 overall** in held-out test-set permutation importance, though it shares moderate correlation with gradient moments and perturbation coherence.

---

## 4. Reconciled 97-Dimensional Feature Breakdown

Every single feature extracted by DynForensic-97 maps deterministically to one of three macro-blocks, satisfying the strict identity $75 + 16 + 6 = 97$:

| Macro-Block | Prefixes | Dims | Exact Feature Groupings & Column Names | Primary Physical / Geometric Property |
|---|---|:---:|---|---|
| **Base Features** | `S__`, `P__`, `Z__`, `C__`, `B__`, `M__`, `N__` | **75** | • Gradient moments & edge stats (9): `S__grad_mean`, `std`, `kurt`, `skew`, `orient_entropy`, `S__edge_density`, `mag_mean`, `mag_std`, `otsu_thr`<br>• Noise residuals & texture (6): `S__res_mean`, `std`, `var`, `kurt`, `skew`, `corr_lag1`<br>• Frequency & coherence (12): `S__structure_coh_{mean, std, p90, high_ratio}`, `S__fft_{slope_alpha, peak_score, spec_entropy, low_ratio, mid_ratio, high_ratio}`, `M__coh_scale2_{mean, std}`<br>• Facial anatomical zones (15): `Z__zone_{forehead, eyes, nose, mouth, cheeks}_{grad_mean, res_var, kurt}`<br>• Perturbation stability (21): `P__delta__{jpeg70, resize50, blur1}_{grad_mean, grad_kurt, structure_coh, res_var, res_kurt, fft_slope, fft_peak}`<br>• Color channel coupling (8): `C__cb_res_var`, `cr_res_var`, `y_cb_corr`, `y_cr_corr`, `cb_cr_corr`, `chroma_grad_ratio`, `hsv_sat_{mean, std}`<br>• Bilateral symmetry (3): `B__sym_l1_diff`, `B__sym_corr`, `B__sym_grad_diff`<br>• Global sensor SNR (1): `N__sensor_snr_estimate` | Micro-edge sharpness, bilateral asymmetry, anatomical localized texture, and differential perturbation stability under JPEG, resizing, and blur |
| **Sensor-Motivated & Optical Texture** | `D__`, `A__`, `E__`, `N__zone_res` | **16** | • Bayer CFA demosaicing (5): `D__bayer_nyquist_peak_gr`, `peak_gb`, `spectral_ratio`, `D__cfa_interp_corr_{h, v}`<br>• Chromatic aberration (4): `A__radial_ca_corr`, `radial_ca_slope`, `tangential_ca_var`, `chroma_misreg_energy`<br>• Corneal specular disparity (3): `E__cornea_specular_{ratio, area_diff, disp}`<br>• Zonal residual variance & kurtosis (4): `N__zone_res_var_forehead`, `kurt_forehead`, `var_cheeks`, `var_ratio` | Zonal high-pass residual variance, localized color misregistration, corneal multi-view disparity, and high-frequency spectral ratios |
| **Sequence Dynamics & Statistical Laws** | `SEQ__` | **6** | • Vertical slice symmetry sequence (2): `SEQ__sym_slice_variance`, `SEQ__sym_slice_kurt`<br>• Fibonacci logarithmic spiral (2): `SEQ__fib_spiral_grad_var`, `SEQ__fib_spiral_autocorr`<br>• Benford's Law KL divergence (1): `SEQ__benford_kl_div`<br>• Dyadic/Fibonacci resonance ratio (1): `SEQ__dyadic_fib_ratio` | Non-linear biological micro-asymmetry growth vs. dyadic convolutional upsampling |
| **Total** | | **97** | **Unified Multi-Domain Forensic Feature Vector** | (Exact verified sum: $9+6+12+15+21+8+3+1 + 5+4+3+4 + 6 = 97$) |

> **Column Renaming Note:** Features previously designated as `N__prnu_*` have been explicitly renamed to `N__zone_res_*` in both code and CSV matrices, reflecting that per-image high-pass residual variance in the forehead and cheek zones measures localized high-frequency texture variation rather than true sensor PRNU.

---

## 5. Experimental Evaluation

### 5.1 Benchmark Dataset, Image Provenance, & JPEG Blocking Analysis

- **Dataset:** `TheKernel01/140k-Real-and-Fake-Faces` benchmark.
- **Sample Count:** 5,000 Real human portraits (FFHQ) and 5,000 Synthetic portraits (StyleGAN v1), totaling **10,000 images**.
- **Physical Inspection of Image Files on Disk:**
  - *Real (FFHQ):* 5,000 images, format: PNG, resolution: 256×256 pixels, file size: min = 77.2 KB, max = 135.4 KB, mean = **105.7 KB**.
  - *Fake (StyleGAN v1):* 5,000 images, format: PNG, resolution: 256×256 pixels, file size: min = 60.3 KB, max = 142.6 KB, mean = **107.3 KB**.
- **Empirical JPEG 8×8 Blocking Analysis:** To test whether FFHQ real images retain residual 8×8 block grid alignment from their original Flickr JPEG ancestry, we evaluated the Fan & de Queiroz (2003) boundary difference metric across 1,000 real and 1,000 fake images:
  - *Real (FFHQ):* $1.0328 \pm 0.0320$
  - *Fake (StyleGAN):* $1.0327 \pm 0.0327$
  - *Two-sample t-test:* $t = 0.05, p = 0.9595$.
  This confirms that 4× spatial downsampling and facial landmark alignment destroyed original 8×8 JPEG block grid alignment in FFHQ. However, as evaluated in §6.3, differential responses to *recompression* (`P__delta__jpeg70__*`) remain highly discriminative, capturing high-frequency noise resilience.
- **Software Environment:** All experiments were run using Python 3.11 with `scikit-learn==1.9.1`, `numpy==2.4.6`, `scipy==1.17.1`, and `opencv-python==4.10.0`.
- **Holdout Protocol:** Stratified 70% Training ($N = 7,000$) and 30% Holdout Testing ($N = 3,000$) split.
- **Multi-Seed Protocol:** All evaluations report performance over **5 independent random splits** (`seeds = [42, 123, 7, 1337, 2024]`), reporting Mean ± Standard Deviation across seeds.
- **Data Integrity:** Standard scalers are fit strictly on training splits. Non-image metadata (such as extraction processing latency) is strictly excluded from all feature matrices.

### 5.2 Unified Classifier Benchmark Results

Every metric in the table below is generated from a single, clean evaluation run on the quarantined test sets across the 5 independent random splits:

| Classifier | 5-Seed Accuracy (Mean ± Std) | 5-Seed ROC-AUC (Mean ± Std) | Seed 42 Accuracy | Seed 42 ROC-AUC | Seed 42 F1-Score | Inference Latency / img |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Logistic Regression** | 71.33% ± 0.82% | 0.7844 ± 0.0088 | 71.23% | 0.7797 | 0.7138 | 0.08 ms |
| **Linear SVM (Calibrated)** | 73.10% ± 0.68% | 0.8036 ± 0.0087 | 73.17% | 0.8000 | 0.7330 | 0.09 ms |
| **Random Forest (100 Trees)** | 69.07% ± 0.52% | 0.7593 ± 0.0088 | 69.37% | 0.7599 | 0.6954 | 1.85 ms |
| **HistGradientBoosting** | 74.15% ± 0.81% | 0.8200 ± 0.0079 | 73.73% | 0.8184 | 0.7375 | 0.42 ms |
| **Voting Ensemble (SVM+HGB+LR)** | **75.21% ± 1.00%** | **0.8308 ± 0.0091** | **74.70%** | **0.8268** | **0.7474** | **0.59 ms** |

*Note on Latency:* The column above reflects classifier inference latency alone. Feature extraction requires 50.1 ms per image on a single 3.2 GHz Apple Silicon arm64 CPU core (logged in `results/timing_benchmark.log`).

### 5.3 Contextualizing Accuracy Against Deep Learning Baselines

Published deep convolutional architectures (e.g., Wang et al., 2020; Frank et al., 2020) trained in-distribution on closed FFHQ vs. StyleGAN benchmarks achieve high nominal detection rates (>95% depending on frequency representations and training regimes). DynForensic-97's ~75.2% accuracy is **substantially lower than deep learning baselines**. We frame this trade-off explicitly:
- **Interpretability:** Every feature in DynForensic-97 has an explicit physical or mathematical definition.
- **Footprint:** The voting ensemble model requires only **0.62 MB** of storage and runs on CPU without dedicated GPU acceleration.
- **Physical Grounding:** Rather than memorizing high-frequency generative noise patterns, DynForensic-97 provides an explainable, lightweight alternative for edge verification.

---

## 6. Multi-Seed Ablation Study & Feature Importance

### 6.1 Multi-Seed Cumulative Ablation Protocol

To determine whether the sensor-motivated and sequence features provide measurable improvements over the baseline feature set, we evaluate cumulative feature subsets across the 5 independent seeds using the identical **Voting Ensemble (SVM+HGB+LR)**. For each seed split, we evaluate the paired difference $\Delta\text{AUC} = \text{AUC}_{\text{config}} - \text{AUC}_{\text{baseline}}$ on the identical test split, reporting Paired $\Delta\text{AUC} \pm \text{Std}$. In addition, we compute 1,000 paired bootstrap resamples on the Seed 42 test set to provide 95% bootstrap confidence intervals:

| Configuration | Features | 5-Seed Accuracy (Mean ± Std) | 5-Seed ROC-AUC (Mean ± Std) | Paired $\Delta\text{AUC}$ vs Base (5-Seed Mean ± Std) | 95% Bootstrap CI (Seed 42) | Statistical Interpretation |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Baseline (Base Features)** | 75 | 74.31% ± 0.83% | 0.8216 ± 0.0097 | Ref | Ref | Reference Baseline |
| **Base + Sensor-Motivated** | 91 | 74.97% ± 0.98% | 0.8262 ± 0.0088 | +0.0045 ± 0.0028 | [−0.0008, +0.0108] | CI includes zero on Seed 42; positive across seeds |
| **Base + Sequence Features**| 81 | 74.85% ± 0.81% | 0.8255 ± 0.0098 | +0.0039 ± 0.0017 | [+0.0009, +0.0114] | CI excludes zero on Seed 42; comparable paired delta |
| **Full DynForensic-97** | **97** | **75.21% ± 1.00%** | **0.8308 ± 0.0091** | **+0.0092 ± 0.0012** | **[+0.0007, +0.0152]** | **Small gain whose 95% CI on Seed 42 excludes zero** |

### 6.2 Granular Sub-Block Ablation of Sensor-Motivated Features

To evaluate whether the physical optical and sensor features (Bayer CFA, chromatic aberration, corneal disparity) contribute meaningful signal, we conducted a granular sub-block ablation evaluated across the 5 seeds:

| Sub-Configuration | Features | 5-Seed ROC-AUC (Mean ± Std) | Paired $\Delta\text{AUC}$ vs Base (5-Seed Mean ± Std) | Finding |
|---|:---:|:---:|:---:|---|
| **Base Features** | 75 | 0.8216 ± 0.0097 | Ref | Reference Baseline |
| + Bayer CFA Demosaicing (5-D) | 80 | 0.8201 ± 0.0107 | −0.0015 ± 0.0026 | No detectable lift (slight negative delta) |
| + Chromatic Aberration (4-D) | 79 | 0.8225 ± 0.0091 | +0.0009 ± 0.0018 | Within measurement spread |
| + Corneal Specular Disparity (3-D)| 78 | 0.8216 ± 0.0086 | −0.0000 ± 0.0027 | No detectable lift |
| + Zonal High-Pass Residuals (4-D) | 79 | 0.8258 ± 0.0097 | **+0.0041 ± 0.0016** | **Only sub-block with positive delta > spread** |
| **+ All Sensor-Motivated Features (16-D)**| 91 | 0.8262 ± 0.0088 | **+0.0045 ± 0.0028** | Total block lift |

#### Empirical Finding:
On 256×256 downsampled facial imagery, physical camera cues (CFA periodicity, chromatic aberration, corneal disparity) contribute no detectable lift. The $+0.0045$ AUC gain from the 16-D block is driven by **zonal high-pass residual texture statistics** (`N__zone_res_*`, $+0.0041 \pm 0.0016$).

---

### 6.3 Standalone vs. Drop-Block Feature Importance Decomposition

To distinguish between standalone discriminative power and unique non-redundant value, we evaluated each feature block under two complementary protocols across the 5 independent seeds using the Voting Ensemble:
1. **Standalone AUC:** Training and evaluating exclusively on the isolated block.
2. **Drop-Block Loss ($\Delta\text{AUC}_{\text{drop}}$):** Measuring the performance loss when dropping the block from the full 97-D model ($\text{AUC}_{\text{full}} - \text{AUC}_{\text{full} \setminus B}$, where $\text{AUC}_{\text{full}} = 0.8308$).

| Feature Block | Dimensions | Standalone ROC-AUC (Mean ± Std) | Drop-Block Loss from Full 97-D Model | Forensic Interpretation |
|---|:---:|:---:|:---:|---|
| **Perturbation Stability** | **21** | **0.7236 ± 0.0132** | **+0.0489 ± 0.0040** | **Dominant operational driver; severe drop if removed** |
| **Facial Anatomical Zones** | **15** | **0.6876 ± 0.0103** | **+0.0154 ± 0.0048** | Strong localized tissue texture consistency |
| **Gradient Moments & Edges** | 9 | 0.5999 ± 0.0075 | +0.0109 ± 0.0010 | Global micro-edge sharpness & contrast |
| **Frequency & Coherence** | 12 | 0.6282 ± 0.0057 | +0.0106 ± 0.0025 | Spectral power slope & multi-scale coherence |
| **Noise Residuals & Texture** | 6 | 0.6150 ± 0.0097 | +0.0095 ± 0.0018 | High-pass noise variance & lag-1 autocorrelation |
| **Color Channel Coupling** | 8 | 0.6465 ± 0.0072 | +0.0068 ± 0.0011 | $YC_bC_r$ cross-channel correlations |
| **Sensor-Motivated & Optic** | 16 | 0.6557 ± 0.0063 | +0.0054 ± 0.0021 | High standalone power, but partially redundant with base |
| **Sequence Dynamics & Laws** | 6 | 0.6136 ± 0.0108 | +0.0047 ± 0.0027 | Modest unique signal (VFSSS asymmetry + Benford KL) |
| **Global Sensor SNR** | 1 | 0.5240 ± 0.0080 | +0.0020 ± 0.0012 | Weak standalone signal |
| **Bilateral Symmetry** | 3 | 0.6217 ± 0.0042 | +0.0005 ± 0.0022 | High standalone power; largely subsumed by zones & VFSSS |
| **Total Features Accounted For**| **97** | | | (Sum: $21+15+9+12+6+8+16+6+1+3 = \mathbf{97}$) |

#### Key Takeaways:
- **Perturbation Dominance:** Perturbation stability achieves **0.7236 standalone AUC** and incurs a massive **−0.0489 AUC drop** when removed from the full model, proving it is the single most critical block.
- **Standalone vs. Marginal Value Discrepancy:** The Sensor-Motivated block reaches 0.6557 standalone AUC (higher than symmetry or frequency), but dropping it costs only 0.0054 AUC. Similarly, Bilateral Symmetry achieves 0.6217 standalone AUC, but dropping it costs only 0.0005 AUC because its variance is shared with facial anatomical zones and vertical slice symmetry.

---

### 6.4 Permutation Importance on Quarantined Test Set ($N=3,000$)

Feature importance was evaluated via **permutation importance on the unseen test set** (evaluated on HistGradientBoosting, Seed 42, 5 repetitions, scored by ROC-AUC drop):

| Rank | Feature Name | Mean AUC Drop | Std | Block | Forensic Interpretation |
|:---:|---|:---:|:---:|---|---|
| **#1** | `B__sym_l1_diff` | **0.0220** | 0.0021 | Symmetry | Bilateral hemiface L1 pixel divergence |
| **#2** | `SEQ__benford_kl_div` | **0.0217** | 0.0004 | Sequence | Gradient first-digit KL divergence from Benford's Law |
| **#3** | `P__delta__jpeg70__structure_coh` | **0.0209** | 0.0019 | Perturbation | Structure tensor coherence shift under JPEG q=70 |
| **#4** | `P__delta__resize50__structure_coh`| **0.0176** | 0.0029 | Perturbation | Coherence shift under 50% spatial downsampling |
| **#5** | `P__delta__jpeg70__res_var` | **0.0173** | 0.0021 | Perturbation | Noise residual variance shift under JPEG compression |
| **#6** | `Z__zone_nose_kurt` | **0.0162** | 0.0026 | Facial Zones | Gradient distribution kurtosis in nasal zone |
| **#7** | `P__delta__jpeg70__grad_mean` | **0.0144** | 0.0009 | Perturbation | Gradient mean shift under JPEG compression |
| **#8** | `P__delta__blur1__structure_coh` | **0.0133** | 0.0015 | Perturbation | Coherence shift under Gaussian blur ($\sigma=1.0$) |
| **#9** | `Z__zone_forehead_grad_mean` | **0.0105** | 0.0017 | Facial Zones | Mean gradient magnitude in forehead zone |
| **#10**| `Z__zone_mouth_res_var` | **0.0104** | 0.0015 | Facial Zones | Noise residual variance in oral soft tissue |
| **#11**| `N__zone_res_var_forehead` | **0.0096** | 0.0015 | Zonal Residual | Forehead high-pass residual variance |
| **#12**| `C__cb_res_var` | **0.0088** | 0.0010 | Color Forensics | $C_b$ chrominance residual variance |
| **#13**| `Z__zone_forehead_kurt` | **0.0081** | 0.0023 | Facial Zones | Forehead gradient kurtosis |
| **#14**| `S__res_mean` | **0.0072** | 0.0010 | Noise Residuals | Mean global high-pass noise residual |
| **#15**| `SEQ__fib_spiral_grad_var` | **0.0048** | 0.0014 | Sequence | Gradient variance along Fibonacci logarithmic spiral |

#### Critical Interpretation & Correlation Caveat:
- **Collinearity & Overstated Drops:** While `SEQ__benford_kl_div` ranks #2 by individual permutation drop ($\Delta\text{AUC} \approx 0.0217$), removing the sequence block from the full model costs only $\approx 0.0047$ AUC. An empirical correlation analysis reveals that `SEQ__benford_kl_div` exhibits moderate correlation with `P__delta__jpeg70__structure_coh` ($|r| = 0.6720$), `S__grad_mean` ($|r| = 0.4251$), and `M__coh_scale2_mean` ($|r| = 0.3667$). Permutation importance permutes one column while correlated features remain intact, overstating the unique standalone contribution of collinear descriptors.
- **Perturbation Stability & Compression Confound:** Differential perturbation responses (`P__delta__jpeg70__*`) occupy four of the top eight ranks. Because FFHQ images originated from Flickr as JPEGs while StyleGAN samples were generated directly, perturbation features may partly detect pre-existing compression history differences rather than generative synthesis alone.
- **Absence of Camera Optics in Top Ranks:** Bayer CFA demosaicing peaks and lateral chromatic aberration features do not appear in the top 15 permutation importances, possibly reflecting their attenuated signal in web-compressed, alignment-cropped facial imagery.

---

## 7. Computational Complexity & Edge Feasibility

| Pipeline Stage | Algorithm | Average Latency (ms) | Complexity |
|---|---|:---:|:---:|
| **Preprocessing** | 256×256 Standardization & Alignment | 4.2 ms | $\mathcal{O}(HW)$ |
| **Gradients & Optical Coherence** | Sobel, Structure Tensor, Residuals | 16.5 ms | $\mathcal{O}(HW)$ |
| **Frequency Analysis** | 2D Fast Fourier Transform (FFT) | 9.8 ms | $\mathcal{O}(HW \log(HW))$ |
| **Facial Zones & Perturbations** | 5 Zones + 3 Controlled Transforms | 14.4 ms | $\mathcal{O}(HW)$ |
| **Sensor & Sequence Stats** | Zonal Residuals, CFA Ratios, Spirals | 5.2 ms | $\mathcal{O}(HW)$ |
| **Ensemble Classification** | Soft Voting (SVM+HGB+LR) | 0.59 ms | $\mathcal{O}(D), D=97$ |
| **Total End-to-End Latency** | **Complete DynForensic-97 Pipeline** | **~50.7 ms** | **Real-Time Edge** |

- **Throughput:** ~20 frames per second (FPS) on a single Apple Silicon arm64 CPU core (8 logical cores); scales to ~80–100 FPS with multi-worker parallelism. (Logged in `results/timing_benchmark.log`).
- **Memory Footprint:** The serialized Voting Ensemble classifier (Linear SVM + HistGradientBoosting + Logistic Regression + Scalers) occupies **0.62 MB**.
- **Deployment Profile:** Suitable for integration into mobile applications, WebAssembly (WASM) browser verification, and edge gateway appliances. (Microcontroller deployment would require float-to-fixed-point quantization and integer arithmetic profiling).

---

## 8. Limitations & Threats to Validity

1. **Single Generator-Pair Evaluation:** Experiments were conducted exclusively on FFHQ vs. StyleGAN (v1). Evaluating generalization across latent diffusion models (Stable Diffusion, Midjourney, Flux) and autoregressive generators is essential future work.
2. **Dataset Acquisition Confounds:** FFHQ images are harvested from Flickr with unknown camera provenance and diverse compression histories. Observed perturbation signals may partially conflate physical sensor phenomena with social media compression artifacts.
3. **8-Bit Benford Range:** Gradient magnitudes span fewer than 3 orders of magnitude; while empirically discriminative, this signal must be interpreted as a statistical feature rather than a strict verification of Benford's physical law.
4. **Multiple Hypothesis Testing:** While the Vertical Slice Symmetry Sequence ($p = 1.10 \times 10^{-8}$) survives strict Bonferroni correction, other exploratory features (e.g., Fibonacci spiral, $p = 0.018$) do not survive multi-test penalties and should be regarded as secondary descriptors.

---

## 9. Conclusion

We presented **DynForensic-97**, an ultra-lightweight, explainable forensic framework combining optical texture statistics, biological sequence dynamics, and perturbation stability for synthetic face detection. Across 10,000 images and a multi-seed holdout protocol, DynForensic-97 achieves a 5-seed mean of **75.21% ± 1.00% accuracy** and **0.8308 ± 0.0091 ROC-AUC** at **0.59 ms inference latency** (~50.7 ms end-to-end single-core latency on Apple Silicon arm64) with a **0.62 MB** voting ensemble footprint.

Our findings demonstrate that perturbation stability (standalone AUC 0.7236; drop-block loss −0.0489) and localized anatomical zone statistics (standalone AUC 0.6876; drop-block loss −0.0154) drive synthetic face discrimination, while sequence descriptors and zonal texture statistics provide a small gain whose 95% bootstrap CI on seed 42 excludes zero (+0.0092 AUC). Furthermore, our granular ablation demonstrates that physical camera demosaicing and chromatic aberration cues contribute no detectable lift on 256×256 downsampled crops, consistent with the hypothesis that spatial downsampling attenuates physical sensor lattices. DynForensic-97 offers an interpretable, lightweight baseline for resource-constrained edge environments.

---

## References

1. Wang, S.-Y., Wang, O., Zhang, R., Owens, A., & Efros, A. A. (2020). CNN-generated images are surprisingly easy to spot... for now. *IEEE/CVF CVPR*, 8695–8704.
2. Frank, J., Eisenhofer, T., Schönherr, L., Fischer, A., Kolossa, D., & Holz, T. (2020). Leveraging frequency analysis for deep fake image recognition. *ICML*, 3247–3258.
3. Durall, R., Keuper, M., & Keuper, J. (2020). Watch your up-convolution: CNN based generative deepfake detection. *IEEE/CVF CVPR*, 2526–2535.
4. Popescu, A. C., & Farid, H. (2005). Exposing digital forgeries in color filter array interpolated images. *IEEE Transactions on Signal Processing*, 53(10), 3948–3959.
5. Ciftci, U. A., Demir, I., & Yin, L. (2020). FakeCatcher: Detection of synthetic portrait videos using biological signals. *IEEE TPAMI*, 42(11), 2673–2686.
6. Hu, S., Li, Y., & Lyu, S. (2021). Exposing GAN-generated faces using inconsistency of corneal specular reflections. *IEEE ICASSP*, 2500–2504.
7. Farid, H. (2009). Image forgery detection: A survey. *IEEE Signal Processing Magazine*, 26(2), 16–25.
8. Karras, T., Laine, S., & Aila, T. (2019). A style-based generator architecture for generative adversarial networks. *IEEE/CVF CVPR*, 4401–4410.
9. Chai, L., Bau, D., Lim, S.-N., & Isola, P. (2020). What makes fake images detectable? Understanding properties that generalize. *ECCV*, 713–731.
10. Benford, F. (1938). The law of anomalous numbers. *Proceedings of the American Philosophical Society*, 78(4), 551–572.
11. Bonferroni, C. E. (1935). Il calcolo delle assicurazioni su gruppi di teste. *Studi in Onore del Professore Salvatore Ortu Carboni*, 13–60.
12. Fan, Z., & de Queiroz, R. L. (2003). Identification of bitmap compression history: JPEG detection and quantizer estimation. *IEEE Transactions on Image Processing*, 12(2), 230–235.
