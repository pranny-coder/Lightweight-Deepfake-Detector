"""
Single-image inference CLI for the final 20k DynForensic-96 Option A model.

Usage:
    python src/test_20k_model.py path/to/face_image.jpg
"""
import argparse
import os
import sys
import time
import joblib
import numpy as np
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.extract_97d_features import extract_97d_features

DEFAULT_MODEL = os.path.join(PROJECT_ROOT, "models", "dynforensic_96d_20k_optionA.joblib")


def predict_image(image_path: str, model_path: str = DEFAULT_MODEL) -> dict:
    """Extract features from a face image and run the 20k stacking ensemble."""
    bundle = joblib.load(model_path)
    feature_cols = bundle["feature_columns"]

    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        if rgb.size != (256, 256):
            rgb = rgb.resize((256, 256), Image.Resampling.LANCZOS)
        arr = np.asarray(rgb, dtype=np.uint8)

    feats, extract_ms = extract_97d_features(arr)
    x = np.array([[float(feats.get(col, 0.0)) for col in feature_cols]], dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    t0 = time.time()
    x_s = bundle["scaler"].transform(x)
    p_hgb = float(bundle["hgb"].predict_proba(x_s)[0, 1])
    p_mlp = float(bundle["mlp"].predict_proba(x_s)[0, 1])
    p_et  = float(bundle["et"].predict_proba(x_s)[0, 1])
    p_svc = float(bundle["svc"].predict_proba(x_s)[0, 1])

    x_meta = np.array([[p_hgb, p_mlp, p_et, p_svc]])
    p_fake = float(bundle["meta_lr"].predict_proba(x_meta)[0, 1])
    thr = float(bundle["threshold"])
    pred_label = 1 if p_fake >= thr else 0
    infer_ms = (time.time() - t0) * 1000.0

    return {
        "image": image_path,
        "prediction": "FAKE (AI-Generated)" if pred_label == 1 else "REAL (Authentic)",
        "label": pred_label,
        "fake_probability": p_fake,
        "real_probability": 1.0 - p_fake,
        "threshold": thr,
        "base_probs": {"HGB": p_hgb, "MLP": p_mlp, "ExtraTrees": p_et, "LinearSVC": p_svc},
        "extract_ms": extract_ms,
        "infer_ms": infer_ms,
    }


def main():
    parser = argparse.ArgumentParser(description="Test a face image with DynForensic-96 (20k Option A).")
    parser.add_argument("images", nargs="+", help="Path(s) to input face image(s)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Path to saved .joblib model bundle")
    args = parser.parse_args()

    for img_path in args.images:
        if not os.path.exists(img_path):
            print(f"[ERROR] File not found: {img_path}")
            continue
        res = predict_image(img_path, args.model)
        print("=" * 60)
        print(f"Image      : {res['image']}")
        print(f"Prediction : {res['prediction']}")
        print(f"Fake Prob  : {res['fake_probability']*100:.2f}% (threshold={res['threshold']:.2f})")
        print(
            "Base Probs : "
            + " | ".join(f"{k}={v*100:.1f}%" for k, v in res["base_probs"].items())
        )
        print(f"Latency    : extract={res['extract_ms']:.1f} ms | infer={res['infer_ms']:.2f} ms")


if __name__ == "__main__":
    main()
