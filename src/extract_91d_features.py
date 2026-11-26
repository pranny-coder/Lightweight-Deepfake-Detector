import os
import sys
import time
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.extract_enhanced_features import extract_74d_features
from src.camera_hardware_features import compute_camera_hardware_features

def extract_91d_features(rgb_img):
    """
    Extracts complete 91-Dimensional Physics & Camera Hardware Forensic Feature Vector:
    - 61-D Base (Gradients, Residuals, FFT, Zones, Perturbation Dynamics)
    - 13-D Enhanced (Chrominance YCbCr Covariance, Bilateral Symmetry, Multi-scale Coherence)
    - 17-D Camera Hardware Physics (Chromatic Aberration, Bayer Demosaicing, PRNU Kurtosis, Corneal Specularity)
    Total: 91 Features
    """
    t0 = time.time()
    
    # 1. 74-D Base + Enhanced features
    feats, _ = extract_74d_features(rgb_img)

    # 2. 17-D Camera Hardware features
    cam_feats = compute_camera_hardware_features(rgb_img)
    feats.update(cam_feats)

    lat = (time.time() - t0) * 1000.0
    return feats, lat

if __name__ == "__main__":
    test_path = os.path.join(PROJECT_ROOT, "data", "pilot", "real", "real_0000.png")
    img = cv2.imread(test_path)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    f, lat = extract_91d_features(rgb)
    print(f"Total features extracted: {len(f)} in {lat:.2f} ms")
    cam_keys = [k for k in f.keys() if k.startswith(("A__", "D__", "N__", "E__"))]
    print(f"Camera Hardware Keys ({len(cam_keys)}):", cam_keys)
