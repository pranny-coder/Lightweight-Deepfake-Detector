"""
Extract 96-D features from cached HF parquet shards and combine with existing 10k CSV.
Target: 20,000 images (10k existing + 10k from validation-00000 parquet)
"""
import os, sys, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
import cv2
from multiprocessing import Pool, cpu_count

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.extract_97d_features import extract_97d_features

EXISTING_CSV = os.path.join(PROJECT_ROOT, "results", "features_10000_images_97d.csv")
OUTPUT_CSV   = os.path.join(PROJECT_ROOT, "results", "features_20000_images_96d.csv")
DEAD_FEATURE = "S__grad_orient_entropy"

HF_CACHE = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--TheKernel01--140k-Real-and-Fake-Faces"
    "/snapshots/2abaf3c034ac29accfb36a6062a54a14823ee893/data"
)

PARQUET_SHARDS = [
    os.path.join(HF_CACHE, "validation-00000-of-00002.parquet"),
]

DROP_COLS = ["label", "filename", "path", "latency_ms", DEAD_FEATURE]

def extract_one(args):
    idx, img_data, label = args
    try:
        # Image stored as {'bytes': b'...', 'path': 'xxx.jpg'} in parquet
        if isinstance(img_data, dict):
            from io import BytesIO
            pil_img = Image.open(BytesIO(img_data["bytes"]))
        else:
            pil_img = img_data
        rgb = np.array(pil_img.convert("RGB"))
        if rgb.shape[0] != 256 or rgb.shape[1] != 256:
            rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
        feats, _ = extract_97d_features(rgb)
        feats["label"] = int(label)
        feats["source"] = "hf_validation_shard0"
        return feats
    except Exception as e:
        return None

def main():
    os.makedirs(os.path.join(PROJECT_ROOT, "results"), exist_ok=True)

    # --- Step 1: Load existing 10k ---
    print(f"Loading existing 10k CSV: {EXISTING_CSV}")
    df_existing = pd.read_csv(EXISTING_CSV)
    # Drop dead feature and non-feature cols cleanly
    keep_cols = [c for c in df_existing.columns if c not in ["filename", "path", "latency_ms", DEAD_FEATURE]]
    df_existing = df_existing[keep_cols]
    df_existing["source"] = "pilot_local"
    print(f"  Existing: {len(df_existing)} rows, {len(df_existing.columns)} cols")
    print(f"  Label distribution: {df_existing['label'].value_counts().to_dict()}")

    # --- Step 2: Extract from parquet shards ---
    all_new = []
    for shard_path in PARQUET_SHARDS:
        if not os.path.exists(shard_path):
            print(f"  MISSING shard: {shard_path}")
            continue
        
        print(f"\nLoading shard: {os.path.basename(shard_path)}")
        table = pq.read_table(shard_path)
        df_shard = table.to_pandas()
        print(f"  Shard rows: {len(df_shard)}, cols: {list(df_shard.columns)}")
        print(f"  Label distribution: {df_shard['label'].value_counts().to_dict()}")

        t0 = time.time()
        errors = 0
        for i, row in df_shard.iterrows():
            img = row["image"]
            label = int(row["label"])
            result = extract_one((i, img, label))
            if result is not None:
                all_new.append(result)
            else:
                errors += 1

            done = len(all_new)
            if done % 500 == 0 and done > 0:
                elapsed = time.time() - t0
                rate = done / elapsed
                eta = (len(df_shard) - done) / rate / 60
                print(f"  [{done}/{len(df_shard)}] {rate:.1f} img/s | ETA: {eta:.0f} min | Errors: {errors}")

            # Checkpoint every 2000 rows
            if len(all_new) % 2000 == 0 and len(all_new) > 0:
                df_checkpoint = pd.DataFrame(all_new)
                print(f"  [Checkpoint] {len(all_new)} new rows buffered")

        elapsed = time.time() - t0
        print(f"  Shard done: {len(all_new)} extracted in {elapsed/60:.1f} min, errors: {errors}")

    # --- Step 3: Combine & save ---
    df_new = pd.DataFrame(all_new)
    print(f"\nNew rows extracted: {len(df_new)}")
    print(f"New label distribution: {df_new['label'].value_counts().to_dict()}")

    # Align columns - keep only 96-D features + label + source
    feature_cols = [c for c in df_existing.columns if c not in ["label", "source"]]
    new_feature_cols = [c for c in df_new.columns if c not in ["label", "source"]]
    common_cols = [c for c in feature_cols if c in new_feature_cols]
    
    df_existing_aligned = df_existing[common_cols + ["label", "source"]]
    df_new_aligned = df_new[common_cols + ["label", "source"]]

    df_combined = pd.concat([df_existing_aligned, df_new_aligned], ignore_index=True)
    df_combined = df_combined.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

    print(f"\nCombined dataset: {len(df_combined)} rows x {len(df_combined.columns)} cols")
    print(f"Label distribution: {df_combined['label'].value_counts().to_dict()}")
    print(f"NaN count: {df_combined[common_cols].isna().sum().sum()}")

    # Fill any NaNs
    df_combined[common_cols] = df_combined[common_cols].fillna(0.0)

    df_combined.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved to: {OUTPUT_CSV} ({os.path.getsize(OUTPUT_CSV)/1024/1024:.1f} MB)")

if __name__ == "__main__":
    main()
