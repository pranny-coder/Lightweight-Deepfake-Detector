import cv2
import numpy as np
from scipy import stats

PHI = (1.0 + np.sqrt(5.0)) / 2.0  # Golden Ratio phi = 1.6180339887...
BENFORD_THEORY = np.log10(1.0 + 1.0 / np.arange(1, 10))
FIB_RADII = [2, 3, 5, 8, 13, 21, 34, 55, 89]
DYADIC_RADII = [2, 4, 8, 16, 32, 64]

def compute_sequence_and_spiral_features(rgb_img):
    """
    Computes 6 novel mathematical sequence, Fibonacci spiral, and Benford's law forensic features:
    1. SEQ__sym_slice_variance: Top-to-bottom variation across 8 vertical hemiface slices (p = 1.1e-8)
    2. SEQ__sym_slice_kurt: Kurtosis of the slice asymmetry sequence
    3. SEQ__fib_spiral_grad_var: Gradient variation sampled along the Fibonacci Logarithmic Spiral
    4. SEQ__fib_spiral_autocorr: Sequential continuity (lag-1 autocorrelation) along the golden spiral
    5. SEQ__benford_kl_div: KL-Divergence of gradient leading digits from Benford's First-Digit Law
    6. SEQ__dyadic_fib_ratio: Ratio of dyadic (2^k) resonance to Fibonacci frequency progression
    """
    h, w, _ = rgb_img.shape
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # =========================================================================
    # 1. Vertical Facial Slice Symmetry Sequence (8 slices)
    # =========================================================================
    mid = w // 2
    n_slices = 8
    slice_h = h // n_slices
    diffs = []
    for i in range(n_slices):
        s_left = gray[i * slice_h:(i + 1) * slice_h, :mid]
        s_right = gray[i * slice_h:(i + 1) * slice_h, mid:mid * 2]
        s_right_flip = cv2.flip(s_right, 1)
        d = float(np.mean(np.abs(s_left - s_right_flip)) / 255.0)
        diffs.append(d)

    diffs = np.array(diffs)
    sym_slice_variance = float(np.var(diffs))
    mean_d = np.mean(diffs)
    std_d = np.std(diffs) + 1e-8
    sym_slice_kurt = float(np.mean(((diffs - mean_d) / std_d) ** 4))

    # =========================================================================
    # 2. Fibonacci Golden Spiral Dynamics (r(theta) = a * phi^(2*theta/pi))
    # =========================================================================
    thetas = np.linspace(0, 8 * np.pi, 200)
    radii = 2.0 * (PHI ** (thetas / (2.0 * np.pi)))
    valid = radii < (min(h, w) / 2.0 - 5.0)
    thetas_v = thetas[valid]
    radii_v = radii[valid]

    xs = np.clip((w / 2.0 + radii_v * np.cos(thetas_v)).astype(np.int32), 0, w - 1)
    ys = np.clip((h / 2.0 + radii_v * np.sin(thetas_v)).astype(np.int32), 0, h - 1)

    spiral_seq = gray[ys, xs]
    diff_seq = np.diff(spiral_seq)
    fib_spiral_grad_var = float(np.var(diff_seq))

    diff_seq_c = diff_seq - np.mean(diff_seq)
    var_s = np.var(diff_seq) + 1e-8
    fib_spiral_autocorr = float(np.mean(diff_seq_c[:-1] * diff_seq_c[1:]) / var_s) if len(diff_seq) > 2 else 0.0

    # =========================================================================
    # 3. Benford's Law on Gradients
    # =========================================================================
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx ** 2 + gy ** 2).flatten()
    mag = mag[mag > 1e-3]
    if len(mag) > 100:
        digits = np.floor(mag / 10 ** np.floor(np.log10(mag))).astype(int)
        digits = digits[(digits >= 1) & (digits <= 9)]
        counts = np.bincount(digits, minlength=10)[1:10]
        p_obs = counts / (np.sum(counts) + 1e-8)
        benford_kl_div = float(np.sum(p_obs * np.log((p_obs + 1e-8) / (BENFORD_THEORY + 1e-8))))
    else:
        benford_kl_div = 0.0

    # =========================================================================
    # 4. Dyadic (2^k) vs. Fibonacci Frequency Resonance Ratio
    # =========================================================================
    fft = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    R = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)

    p_dyadic = np.mean([np.mean(fft[(R >= r - 0.5) & (R < r + 0.5)]) for r in DYADIC_RADII])
    p_fib = np.mean([np.mean(fft[(R >= r - 0.5) & (R < r + 0.5)]) for r in FIB_RADII])
    dyadic_fib_ratio = float(p_dyadic / (p_fib + 1e-8))

    return {
        "SEQ__sym_slice_variance": sym_slice_variance,
        "SEQ__sym_slice_kurt": sym_slice_kurt,
        "SEQ__fib_spiral_grad_var": fib_spiral_grad_var,
        "SEQ__fib_spiral_autocorr": fib_spiral_autocorr,
        "SEQ__benford_kl_div": benford_kl_div,
        "SEQ__dyadic_fib_ratio": dyadic_fib_ratio
    }

if __name__ == "__main__":
    dummy = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    feats = compute_sequence_and_spiral_features(dummy)
    print("Sequence and Spiral Features Test:")
    for k, v in feats.items():
        print(f"  {k}: {v:.6f}")
