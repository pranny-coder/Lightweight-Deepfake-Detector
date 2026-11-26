import cv2
import numpy as np

def compute_camera_hardware_features(rgb_img):
    """
    Extracts 17 physical camera hardware forensic features:
    1. Lateral Chromatic Aberration (A__*, 4D)
    2. Color Filter Array (CFA) Bayer Demosaicing (D__*, 5D)
    3. PRNU Sensor Noise Stationary Kurtosis (N__*, 5D)
    4. Corneal Specular Reflection Consistency (E__*, 3D)
    """
    h, w, _ = rgb_img.shape
    rgb_f = rgb_img.astype(np.float32)
    R, G, B = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # =========================================================================
    # 1. Lateral Chromatic Aberration (A__*, 4D)
    # Physical optical dispersion causes radial color shifts increasing with r
    # =========================================================================
    cy, cx = h / 2.0, w / 2.0
    Y, X = np.ogrid[:h, :w]
    radius = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    max_r = np.sqrt(cx ** 2 + cy ** 2) + 1e-8
    norm_r = (radius / max_r).flatten()

    grad_r = np.abs(cv2.Sobel(R, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(R, cv2.CV_32F, 0, 1))
    grad_b = np.abs(cv2.Sobel(B, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(B, cv2.CV_32F, 0, 1))
    diff_grad_rb = np.abs(grad_r - grad_b).flatten()

    # Radial correlation & linear slope
    r_mean = np.mean(norm_r)
    diff_mean = np.mean(diff_grad_rb)
    cov_r = np.mean((norm_r - r_mean) * (diff_grad_rb - diff_mean))
    var_r = np.var(norm_r) + 1e-8
    std_diff = np.std(diff_grad_rb) + 1e-8

    radial_ca_corr = float(cov_r / (np.sqrt(var_r) * std_diff))
    radial_ca_slope = float(cov_r / var_r)

    # Tangential chromatic divergence
    gx_diff = cv2.Sobel(R - B, cv2.CV_32F, 1, 0)
    gy_diff = cv2.Sobel(R - B, cv2.CV_32F, 0, 1)
    tangential_ca_var = float(np.var(gx_diff) + np.var(gy_diff))
    chroma_misreg_energy = float(np.mean(np.abs((R - G) - (G - B))))

    # =========================================================================
    # 2. Color Filter Array (CFA) Bayer Demosaicing (D__*, 5D)
    # Hardware Bayer interpolation creates Nyquist periodic artifacts
    # =========================================================================
    diff_gr = G - R
    diff_gb = G - B
    lap_gr = cv2.Laplacian(diff_gr, cv2.CV_32F)
    lap_gb = cv2.Laplacian(diff_gb, cv2.CV_32F)

    fft_gr = np.abs(np.fft.fftshift(np.fft.fft2(lap_gr)))
    fft_gb = np.abs(np.fft.fftshift(np.fft.fft2(lap_gb)))

    mean_fft_gr = np.mean(fft_gr) + 1e-6
    mean_fft_gb = np.mean(fft_gb) + 1e-6

    # Nyquist corner frequencies (where 2x2 Bayer demosaicing spikes appear)
    mid_h, mid_w = h // 2, w // 2
    bayer_peak_gr = float((fft_gr[0, mid_w] + fft_gr[h-1, mid_w] + fft_gr[mid_h, 0] + fft_gr[mid_h, w-1]) / mean_fft_gr)
    bayer_peak_gb = float((fft_gb[0, mid_w] + fft_gb[h-1, mid_w] + fft_gb[mid_h, 0] + fft_gb[mid_h, w-1]) / mean_fft_gb)
    bayer_spectral_ratio = float((bayer_peak_gr + bayer_peak_gb) / 2.0)

    # Spatial lag-2 correlation (Bayer period is 2 pixels)
    gr_flat = diff_gr - np.mean(diff_gr)
    corr_lag2_h = float(np.mean(gr_flat[:, :-2] * gr_flat[:, 2:]) / (np.var(gr_flat) + 1e-8))
    corr_lag2_v = float(np.mean(gr_flat[:-2, :] * gr_flat[2:, :]) / (np.var(gr_flat) + 1e-8))

    # =========================================================================
    # 3. Sensor PRNU & High-Frequency Noise Stationary Kurtosis (N__*, 5D)
    # Real camera sensors have stationary Poisson-Gaussian noise across skin
    # =========================================================================
    # High-pass residual: I - GaussianBlur(I)
    blur_gray = cv2.GaussianBlur(gray, (5, 5), 1.0)
    noise_res = gray - blur_gray

    # Forehead patch: y in [15%..35%], x in [30%..70%]
    fh_y1, fh_y2 = int(0.15 * h), int(0.35 * h)
    fh_x1, fh_x2 = int(0.30 * w), int(0.70 * w)
    fh_noise = noise_res[fh_y1:fh_y2, fh_x1:fh_x2].flatten()

    prnu_var_forehead = float(np.var(fh_noise))
    mean_fh = np.mean(fh_noise)
    std_fh = np.std(fh_noise) + 1e-8
    prnu_kurt_forehead = float(np.mean(((fh_noise - mean_fh) / std_fh) ** 4))

    # Cheek patches
    ch_y1, ch_y2 = int(0.50 * h), int(0.70 * h)
    ch_left = noise_res[ch_y1:ch_y2, int(0.15 * w):int(0.35 * w)].flatten()
    ch_right = noise_res[ch_y1:ch_y2, int(0.65 * w):int(0.85 * w)].flatten()
    ch_noise = np.concatenate([ch_left, ch_right])
    prnu_var_cheeks = float(np.var(ch_noise))

    # Noise variance ratio (smooth skin vs total face)
    total_noise_var = np.var(noise_res) + 1e-8
    prnu_var_ratio = float((prnu_var_forehead + prnu_var_cheeks) / (2.0 * total_noise_var))

    # SNR estimate in smooth skin
    skin_signal_mean = np.mean(gray[fh_y1:fh_y2, fh_x1:fh_x2]) + 1e-6
    sensor_snr = float(skin_signal_mean / (np.sqrt(prnu_var_forehead) + 1e-6))

    # =========================================================================
    # 4. Corneal Specular Reflection Consistency (E__*, 3D)
    # Physical illumination creates identical corneal reflections in both eyes
    # =========================================================================
    # Eye regions: Left eye y in [30%..50%], x in [15%..45%]; Right eye x in [55%..85%]
    eye_y1, eye_y2 = int(0.30 * h), int(0.50 * h)
    left_eye = gray[eye_y1:eye_y2, int(0.18 * w):int(0.45 * w)]
    right_eye = gray[eye_y1:eye_y2, int(0.55 * w):int(0.82 * w)]

    # Find brightest specular highlight in both eyes
    max_left = float(np.max(left_eye)) if left_eye.size > 0 else 1.0
    max_right = float(np.max(right_eye)) if right_eye.size > 0 else 1.0
    cornea_specular_ratio = float(min(max_left, max_right) / (max(max_left, max_right) + 1e-6))

    # Highlight threshold (top 5% brightness in each eye)
    thr_left = np.percentile(left_eye, 95)
    thr_right = np.percentile(right_eye, 95)
    area_left = float(np.sum(left_eye >= thr_left))
    area_right = float(np.sum(right_eye >= thr_right))
    cornea_specular_area_diff = float(abs(area_left - area_right) / (area_left + area_right + 1e-6))

    # Centroid coordinate vertical disparity
    y_indices_l, _ = np.where(left_eye >= thr_left)
    y_indices_r, _ = np.where(right_eye >= thr_right)
    cy_left = float(np.mean(y_indices_l)) if len(y_indices_l) > 0 else 0.0
    cy_right = float(np.mean(y_indices_r)) if len(y_indices_r) > 0 else 0.0
    cornea_specular_disp = float(abs(cy_left - cy_right) / (h + 1e-6))

    return {
        # Chromatic Aberration (4)
        "A__radial_ca_corr": radial_ca_corr,
        "A__radial_ca_slope": radial_ca_slope,
        "A__tangential_ca_var": tangential_ca_var,
        "A__chroma_misreg_energy": chroma_misreg_energy,
        # Bayer Demosaicing (5)
        "D__bayer_nyquist_peak_gr": bayer_peak_gr,
        "D__bayer_nyquist_peak_gb": bayer_peak_gb,
        "D__bayer_spectral_ratio": bayer_spectral_ratio,
        "D__cfa_interp_corr_h": corr_lag2_h,
        "D__cfa_interp_corr_v": corr_lag2_v,
        # PRNU & Noise Kurtosis (5)
        "N__prnu_var_forehead": prnu_var_forehead,
        "N__prnu_kurt_forehead": prnu_kurt_forehead,
        "N__prnu_var_cheeks": prnu_var_cheeks,
        "N__prnu_var_ratio": prnu_var_ratio,
        "N__sensor_snr_estimate": sensor_snr,
        # Corneal Reflection (3)
        "E__cornea_specular_ratio": cornea_specular_ratio,
        "E__cornea_specular_area_diff": cornea_specular_area_diff,
        "E__cornea_specular_disp": cornea_specular_disp
    }

if __name__ == "__main__":
    # Test on a dummy or real image
    import sys
    test_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    feats = compute_camera_hardware_features(test_img)
    print(f"Computed {len(feats)} camera hardware features successfully:")
    for k, v in feats.items():
        print(f"  {k}: {v:.4f}")
