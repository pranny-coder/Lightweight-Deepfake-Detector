import os
import sys
import time
import cv2
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

PKG_DIR = os.path.join(PROJECT_ROOT, "DynForensic_Testing_Package")
sys.path.insert(0, PKG_DIR)
import test_image

def compute_chrominance_features(rgb_img):
    """
    Computes 8 chrominance and cross-channel CFA demosaicing forensic features.
    """
    # YCbCr conversion
    ycbcr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2YCrCb)  # OpenCV stores as Y, Cr, Cb
    Y = ycbcr[:, :, 0].astype(np.float32)
    Cr = ycbcr[:, :, 1].astype(np.float32)
    Cb = ycbcr[:, :, 2].astype(np.float32)

    # High-pass residual on chrominance
    blur_cr = cv2.GaussianBlur(Cr, (5, 5), 1.0)
    res_cr = Cr - blur_cr
    blur_cb = cv2.GaussianBlur(Cb, (5, 5), 1.0)
    res_cb = Cb - blur_cb

    cb_res_var = float(np.var(res_cb))
    cr_res_var = float(np.var(res_cr))

    # Cross-channel Pearson correlation
    y_flat = Y.flatten()
    cb_flat = Cb.flatten()
    cr_flat = Cr.flatten()

    std_y = np.std(y_flat) + 1e-8
    std_cb = np.std(cb_flat) + 1e-8
    std_cr = np.std(cr_flat) + 1e-8

    y_cb_corr = float(np.mean((y_flat - np.mean(y_flat)) * (cb_flat - np.mean(cb_flat))) / (std_y * std_cb))
    y_cr_corr = float(np.mean((y_flat - np.mean(y_flat)) * (cr_flat - np.mean(cr_flat))) / (std_y * std_cr))
    cb_cr_corr = float(np.mean((cb_flat - np.mean(cb_flat)) * (cr_flat - np.mean(cr_flat))) / (std_cb * std_cr))

    # Chroma vs Luminance gradient ratio
    sobel_y = cv2.Sobel(Y, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(Y, cv2.CV_32F, 0, 1) ** 2
    sobel_chroma = (cv2.Sobel(Cb, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(Cb, cv2.CV_32F, 0, 1) ** 2 +
                    cv2.Sobel(Cr, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(Cr, cv2.CV_32F, 0, 1) ** 2)
    chroma_grad_ratio = float((np.mean(np.sqrt(sobel_chroma)) + 1e-6) / (np.mean(np.sqrt(sobel_y)) + 1e-6))

    # HSV Saturation statistics
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    sat_mean = float(np.mean(sat))
    sat_std = float(np.std(sat))

    return {
        "C__cb_res_var": cb_res_var,
        "C__cr_res_var": cr_res_var,
        "C__y_cb_corr": y_cb_corr,
        "C__y_cr_corr": y_cr_corr,
        "C__cb_cr_corr": cb_cr_corr,
        "C__chroma_grad_ratio": chroma_grad_ratio,
        "C__hsv_sat_mean": sat_mean,
        "C__hsv_sat_std": sat_std
    }

def compute_bilateral_symmetry_features(gray_img):
    """
    Computes 3 facial hemiface bilateral symmetry consistency features.
    """
    h, w = gray_img.shape
    mid = w // 2
    left_half = gray_img[:, :mid].astype(np.float32)
    right_half = gray_img[:, mid:mid*2].astype(np.float32)
    right_flipped = cv2.flip(right_half, 1)

    # Pixel difference
    l1_diff = float(np.mean(np.abs(left_half - right_flipped)) / 255.0)

    # Hemiface correlation
    lh_std = np.std(left_half) + 1e-8
    rf_std = np.std(right_flipped) + 1e-8
    sym_corr = float(np.mean((left_half - np.mean(left_half)) * (right_flipped - np.mean(right_flipped))) / (lh_std * rf_std))

    # Hemiface gradient difference
    grad_left = np.abs(cv2.Sobel(left_half, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(left_half, cv2.CV_32F, 0, 1))
    grad_right = np.abs(cv2.Sobel(right_flipped, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(right_flipped, cv2.CV_32F, 0, 1))
    grad_sym_diff = float(np.mean(np.abs(grad_left - grad_right)))

    return {
        "B__sym_l1_diff": l1_diff,
        "B__sym_corr": sym_corr,
        "B__sym_grad_diff": grad_sym_diff
    }

def compute_multiscale_coherence(gray_img):
    """
    Computes 2 structure tensor optical coherence metrics at macro-scale sigma=2.5.
    """
    img_f = gray_img.astype(np.float32) / 255.0
    gx = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=3)

    Jxx = cv2.GaussianBlur(gx * gx, (9, 9), 2.5)
    Jyy = cv2.GaussianBlur(gy * gy, (9, 9), 2.5)
    Jxy = cv2.GaussianBlur(gx * gy, (9, 9), 2.5)

    trace = Jxx + Jyy
    det = Jxx * Jyy - Jxy * Jxy
    disc = np.maximum(trace * trace - 4.0 * det, 0.0)
    sqrt_disc = np.sqrt(disc)
    l1 = 0.5 * (trace + sqrt_disc)
    l2 = 0.5 * (trace - sqrt_disc)

    denom = l1 + l2 + 1e-8
    coh = ((l1 - l2) / denom) ** 2

    return {
        "M__coh_scale2_mean": float(np.mean(coh)),
        "M__coh_scale2_std": float(np.std(coh))
    }

def extract_74d_features(rgb_img):
    """
    Extracts the base 61-D features + 8 Chrominance + 3 Bilateral Symmetry + 2 Multi-scale Coherence = 74-D.
    """
    t0 = time.time()
    # 1. Base 61-D features
    base_feats, maps = test_image.extract_features(rgb_img)

    # 2. Chrominance features (8D)
    chroma_feats = compute_chrominance_features(rgb_img)
    base_feats.update(chroma_feats)

    # 3. Bilateral Symmetry (3D)
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    sym_feats = compute_bilateral_symmetry_features(gray)
    base_feats.update(sym_feats)

    # 4. Multi-scale Coherence (2D)
    ms_feats = compute_multiscale_coherence(gray)
    base_feats.update(ms_feats)

    latency = (time.time() - t0) * 1000.0
    return base_feats, latency

if __name__ == "__main__":
    # Test on one image
    test_path = os.path.join(PROJECT_ROOT, "data", "pilot", "fake", "fake_0000.png")
    img = cv2.imread(test_path)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    feats, lat = extract_74d_features(rgb)
    print(f"Total features extracted: {len(feats)} in {lat:.2f} ms")
    new_keys = [k for k in feats.keys() if k.startswith(("C__", "B__", "M__"))]
    print(f"New feature keys ({len(new_keys)}):", new_keys)
