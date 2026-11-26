"""
Train & evaluate Option A tuned tabular models on 20k 96-D feature dataset.
70% Train / 15% Validation / 15% Test (stratified, zero leakage).
Models: Tuned HGB + MLP + ExtraTrees + Val-weighted stacking.
"""
import os, sys, json, time
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (
    HistGradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
)
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    precision_score, recall_score, confusion_matrix, classification_report
)

FEATURES_CSV = os.path.join(PROJECT_ROOT, "results", "features_20000_images_96d.csv")
MODEL_PATH   = os.path.join(PROJECT_ROOT, "models", "dynforensic_96d_20k_optionA.joblib")
RESULTS_PATH = os.path.join(PROJECT_ROOT, "results", "results_20k_option_a.json")

def main():
    os.makedirs(os.path.join(PROJECT_ROOT, "models"), exist_ok=True)

    # --- Load ---
    print(f"Loading {FEATURES_CSV}...")
    df = pd.read_csv(FEATURES_CSV)
    drop = ["label", "source"]
    feature_cols = [c for c in df.columns if c not in drop]
    print(f"  Rows: {len(df)} | Features: {len(feature_cols)}")
    print(f"  Label dist: {df['label'].value_counts().to_dict()}")

    X = np.nan_to_num(df[feature_cols].values, nan=0.0, posinf=0.0, neginf=0.0)
    y = df["label"].values

    # --- 70/15/15 Split ---
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.15/0.85, stratify=y_tmp, random_state=42
    )
    print(f"\nSplit -> Train: {len(y_train)} | Val: {len(y_val)} | Test: {len(y_test)}")

    # --- Scale (fit on train only) ---
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)

    results = {}

    # ============================================================
    # 1. Tuned HistGradientBoostingClassifier
    # ============================================================
    print("\n" + "="*60)
    print("1. Tuning HistGradientBoostingClassifier on Val...")
    hgb_grid = [
        {"learning_rate": lr, "max_leaf_nodes": mln, "min_samples_leaf": msl, "l2_regularization": l2}
        for lr  in [0.03, 0.05, 0.1]
        for mln in [63, 127]
        for msl in [20, 50]
        for l2  in [0.0, 1.0]
    ]
    best_hgb, best_hgb_auc, best_hgb_params = None, 0, {}
    for params in hgb_grid:
        clf = HistGradientBoostingClassifier(
            **params, max_iter=500, early_stopping=True,
            validation_fraction=None, n_iter_no_change=20,
            random_state=42
        )
        clf.fit(X_train_s, y_train, sample_weight=None)
        auc = roc_auc_score(y_val, clf.predict_proba(X_val_s)[:, 1])
        if auc > best_hgb_auc:
            best_hgb_auc, best_hgb, best_hgb_params = auc, clf, params

    print(f"  Best HGB Val AUC: {best_hgb_auc:.4f} | Params: {best_hgb_params}")
    hgb_test_auc = roc_auc_score(y_test, best_hgb.predict_proba(X_test_s)[:, 1])
    hgb_test_acc = accuracy_score(y_test, best_hgb.predict(X_test_s))
    print(f"  Test AUC: {hgb_test_auc:.4f} | Test Acc: {hgb_test_acc*100:.2f}%")
    results["HGB_tuned"] = {"val_auc": best_hgb_auc, "test_auc": hgb_test_auc,
                            "test_acc": hgb_test_acc, "params": best_hgb_params}

    # ============================================================
    # 2. MLPClassifier
    # ============================================================
    print("\n" + "="*60)
    print("2. Tuning MLPClassifier on Val...")
    mlp_grid = [
        {"hidden_layer_sizes": arch, "alpha": alpha}
        for arch  in [(256, 128, 64), (128, 64), (256, 128)]
        for alpha in [1e-4, 1e-3, 1e-2]
    ]
    best_mlp, best_mlp_auc, best_mlp_params = None, 0, {}
    for params in mlp_grid:
        clf = MLPClassifier(
            **params, max_iter=300, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=15,
            random_state=42
        )
        clf.fit(X_train_s, y_train)
        auc = roc_auc_score(y_val, clf.predict_proba(X_val_s)[:, 1])
        if auc > best_mlp_auc:
            best_mlp_auc, best_mlp, best_mlp_params = auc, clf, params

    print(f"  Best MLP Val AUC: {best_mlp_auc:.4f} | Params: {best_mlp_params}")
    mlp_test_auc = roc_auc_score(y_test, best_mlp.predict_proba(X_test_s)[:, 1])
    mlp_test_acc = accuracy_score(y_test, best_mlp.predict(X_test_s))
    print(f"  Test AUC: {mlp_test_auc:.4f} | Test Acc: {mlp_test_acc*100:.2f}%")
    results["MLP_tuned"] = {"val_auc": best_mlp_auc, "test_auc": mlp_test_auc,
                            "test_acc": mlp_test_acc, "params": best_mlp_params}

    # ============================================================
    # 3. ExtraTreesClassifier
    # ============================================================
    print("\n" + "="*60)
    print("3. Tuning ExtraTreesClassifier on Val...")
    et_grid = [
        {"n_estimators": n, "max_features": mf, "max_depth": md}
        for n  in [300]
        for mf in ["sqrt", 0.3]
        for md in [20, None]
    ]
    best_et, best_et_auc, best_et_params = None, 0, {}
    for params in et_grid:
        clf = ExtraTreesClassifier(**params, random_state=42, n_jobs=-1)
        clf.fit(X_train_s, y_train)
        auc = roc_auc_score(y_val, clf.predict_proba(X_val_s)[:, 1])
        if auc > best_et_auc:
            best_et_auc, best_et, best_et_params = auc, clf, params

    print(f"  Best ET Val AUC: {best_et_auc:.4f} | Params: {best_et_params}")
    et_test_auc = roc_auc_score(y_test, best_et.predict_proba(X_test_s)[:, 1])
    et_test_acc = accuracy_score(y_test, best_et.predict(X_test_s))
    print(f"  Test AUC: {et_test_auc:.4f} | Test Acc: {et_test_acc*100:.2f}%")
    results["ExtraTrees_tuned"] = {"val_auc": best_et_auc, "test_auc": et_test_auc,
                                   "test_acc": et_test_acc, "params": best_et_params}

    # ============================================================
    # 4. Val-Weighted Stacking Meta-Learner
    # ============================================================
    print("\n" + "="*60)
    print("4. Building Val-Weighted Stacking Ensemble...")

    # Get val probabilities from each base model
    p_hgb_val = best_hgb.predict_proba(X_val_s)[:, 1]
    p_mlp_val = best_mlp.predict_proba(X_val_s)[:, 1]
    p_et_val  = best_et.predict_proba(X_val_s)[:, 1]

    # Also add the original Calibrated SVC from 10k model for diversity
    clf_svc = CalibratedClassifierCV(LinearSVC(dual=False, random_state=42))
    clf_svc.fit(X_train_s, y_train)
    p_svc_val = clf_svc.predict_proba(X_val_s)[:, 1]

    # Stack val predictions as meta-features, train a LogReg meta-learner
    X_meta_val = np.column_stack([p_hgb_val, p_mlp_val, p_et_val, p_svc_val])
    meta_lr = LogisticRegression(C=1.0, random_state=42, max_iter=1000)
    meta_lr.fit(X_meta_val, y_val)

    # Get test probabilities
    p_hgb_test = best_hgb.predict_proba(X_test_s)[:, 1]
    p_mlp_test = best_mlp.predict_proba(X_test_s)[:, 1]
    p_et_test  = best_et.predict_proba(X_test_s)[:, 1]
    p_svc_test = clf_svc.predict_proba(X_test_s)[:, 1]

    X_meta_test = np.column_stack([p_hgb_test, p_mlp_test, p_et_test, p_svc_test])
    stack_proba = meta_lr.predict_proba(X_meta_test)[:, 1]
    stack_pred  = meta_lr.predict(X_meta_test)

    # Tune threshold on val
    best_thr, best_thr_acc = 0.5, 0
    X_meta_val_thr = np.column_stack([p_hgb_val, p_mlp_val, p_et_val, p_svc_val])
    stack_val_proba = meta_lr.predict_proba(X_meta_val_thr)[:, 1]
    for thr in np.arange(0.3, 0.7, 0.01):
        acc = accuracy_score(y_val, (stack_val_proba >= thr).astype(int))
        if acc > best_thr_acc:
            best_thr_acc, best_thr = acc, thr

    stack_pred_tuned = (stack_proba >= best_thr).astype(int)

    stack_auc = roc_auc_score(y_test, stack_proba)
    stack_acc = accuracy_score(y_test, stack_pred_tuned)
    stack_f1  = f1_score(y_test, stack_pred_tuned)
    stack_prec = precision_score(y_test, stack_pred_tuned)
    stack_rec  = recall_score(y_test, stack_pred_tuned)

    print(f"  Meta-learner weights: HGB={meta_lr.coef_[0][0]:.3f}, MLP={meta_lr.coef_[0][1]:.3f}, ET={meta_lr.coef_[0][2]:.3f}, SVC={meta_lr.coef_[0][3]:.3f}")
    print(f"  Best Val threshold: {best_thr:.2f} (Val Acc: {best_thr_acc*100:.2f}%)")
    results["Stack_meta"] = {
        "test_auc": stack_auc, "test_acc": stack_acc,
        "test_f1": stack_f1, "test_precision": stack_prec, "test_recall": stack_rec,
        "threshold": best_thr
    }

    # ============================================================
    # FINAL RESULTS
    # ============================================================
    print("\n" + "="*60)
    print("  FINAL TEST SET RESULTS (20k, 70/15/15 Split)")
    print("="*60)
    print(f"  {'Model':<30} | {'Accuracy':>10} | {'ROC-AUC':>10} | {'F1':>8}")
    print(f"  {'-'*65}")
    print(f"  {'Tuned HGB':<30} | {hgb_test_acc*100:>9.2f}% | {hgb_test_auc:>10.4f} | {f1_score(y_test, best_hgb.predict(X_test_s)):>8.4f}")
    print(f"  {'Tuned MLP':<30} | {mlp_test_acc*100:>9.2f}% | {mlp_test_auc:>10.4f} | {f1_score(y_test, best_mlp.predict(X_test_s)):>8.4f}")
    print(f"  {'Tuned ExtraTrees':<30} | {et_test_acc*100:>9.2f}% | {et_test_auc:>10.4f} | {f1_score(y_test, best_et.predict(X_test_s)):>8.4f}")
    print(f"  {'Val-Weighted Stack':<30} | {stack_acc*100:>9.2f}% | {stack_auc:>10.4f} | {stack_f1:>8.4f}")
    print("="*60)
    print(f"\n  Confusion Matrix (Stack):")
    print(confusion_matrix(y_test, stack_pred_tuned))
    print(f"\n{classification_report(y_test, stack_pred_tuned, target_names=['Real', 'Fake'])}")

    # Compare vs 10k baseline
    baseline_acc, baseline_auc = 74.20, 0.8240
    print(f"  vs 10k Baseline  : {baseline_acc:.2f}% Acc | {baseline_auc:.4f} AUC")
    print(f"  Delta (Stack)    : {stack_acc*100 - baseline_acc:+.2f}% Acc | {stack_auc - baseline_auc:+.4f} AUC")

    # --- Save model bundle ---
    bundle = {
        "scaler": scaler,
        "hgb": best_hgb,
        "mlp": best_mlp,
        "et": best_et,
        "svc": clf_svc,
        "meta_lr": meta_lr,
        "threshold": best_thr,
        "feature_columns": feature_cols,
        "results": results
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    print(f"\nModel saved to: {MODEL_PATH} ({os.path.getsize(MODEL_PATH)/1024/1024:.2f} MB)")

    with open(RESULTS_PATH, "w") as f:
        # Convert non-serializable values
        clean = {}
        for k, v in results.items():
            clean[k] = {kk: (float(vv) if hasattr(vv, 'item') else vv) for kk, vv in v.items()}
        json.dump(clean, f, indent=2)
    print(f"Results saved to: {RESULTS_PATH}")

if __name__ == "__main__":
    main()
