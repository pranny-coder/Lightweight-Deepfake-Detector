import os
import sys
import time
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.extract_91d_features import extract_91d_features
from src.sequence_spiral_features import compute_sequence_and_spiral_features

def extract_97d_features(rgb_img):
    """
    Extracts complete 97-Dimensional Physics, Camera Hardware & Mathematical Sequence Feature Vector:
    - 61-D Base (Gradients, Residuals, FFT, Zones, Perturbation Dynamics)
    - 13-D Enhanced (Chrominance YCbCr Covariance, Bilateral Symmetry, Multi-scale Coherence)
    - 17-D Camera Hardware Physics (Chromatic Aberration, Bayer Demosaicing, PRNU Kurtosis, Corneal Specularity)
    - 6-D Mathematical Sequences (Vertical Slice Symmetry Dynamics, Fibonacci Golden Spiral, Benford's Law)
    Total: 97 Features
    """
    t0 = time.time()
    
    # 1. 91-D Base + Camera features
    feats, _ = extract_91d_features(rgb_img)

    # 2. 6-D Mathematical Sequence and Spiral features
    seq_feats = compute_sequence_and_spiral_features(rgb_img)
    feats.update(seq_feats)

    lat = (time.time() - t0) * 1000.0
    return feats, lat

if __name__ == "__main__":
    test_path = os.path.join(PROJECT_ROOT, "data", "pilot", "real", "real_0000.png")
    img = cv2.imread(test_path)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    f, lat = extract_97d_features(rgb)
    print(f"Total features extracted: {len(f)} in {lat:.2f} ms")
    seq_keys = [k for k in f.keys() if k.startswith("SEQ__")]
    print(f"Sequence & Spiral Keys ({len(seq_keys)}):", seq_keys)
