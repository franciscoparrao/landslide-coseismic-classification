#!/usr/bin/env python3
"""
sensitivity_hn_threshold.py

R2.3: Hard Negative threshold sensitivity analysis.
Trains CatBoost with different slope percentile thresholds (P10-P50)
to show that results are not cherry-picked for P25.
"""

import os, sys, json, time
import numpy as np
import h5py
from pathlib import Path
from scipy.ndimage import sobel, uniform_filter
from scipy.stats import skew, kurtosis

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)

SEED = 42
np.random.seed(SEED)

# Optuna HP from clean evaluation
CATBOOST_PARAMS = {
    "iterations": 230,
    "learning_rate": 0.074754,
    "depth": 4,
    "l2_leaf_reg": 6.116763,
    "bagging_temperature": 9.654702,
    "random_strength": 6.569719,
    "border_count": 136,
    "min_data_in_leaf": 41,
    "task_type": "CPU",
    "verbose": 0,
    "early_stopping_rounds": 50,
}


def extract_features(X, ch_names, pga_stats):
    N = X.shape[0]
    features = []
    names = []

    has_litho = "Litho" in ch_names
    vv_ci = ch_names.index("VV_dB")
    vh_ci = ch_names.index("VH_dB")
    slope_ci = ch_names.index("Slope")
    aspect_ci = ch_names.index("Aspect")
    dem_ci = ch_names.index("DEM")
    curv_ci = ch_names.index("Curvature")
    dist_ridge_ci = ch_names.index("DistRidge")
    dist_stream_ci = ch_names.index("DistStream")
    if has_litho:
        litho_ci = ch_names.index("Litho")

    skip_channels = {"Angle"}
    for ci, name in enumerate(ch_names):
        if name in skip_channels:
            continue
        ch_flat = X[:, ci].reshape(N, -1)
        for stat_name, fn in [("mean", lambda x: x.mean(axis=1)),
                              ("std", lambda x: x.std(axis=1)),
                              ("min", lambda x: x.min(axis=1)),
                              ("max", lambda x: x.max(axis=1)),
                              ("p25", lambda x: np.percentile(x, 25, axis=1)),
                              ("p50", lambda x: np.percentile(x, 50, axis=1)),
                              ("p75", lambda x: np.percentile(x, 75, axis=1))]:
            features.append(fn(ch_flat))
            names.append(f"{name}_{stat_name}")

    for key in ["pga_mean", "pga_max", "pga_std", "pga_p25", "pga_p50", "pga_p75"]:
        features.append(pga_stats[key])
        names.append(key)

    for ci, prefix in [(vv_ci, "vv"), (slope_ci, "slope")]:
        ch = X[:, ci]
        grad = np.zeros(N, dtype=np.float32)
        grad_max = np.zeros(N, dtype=np.float32)
        grad_std = np.zeros(N, dtype=np.float32)
        for i in range(N):
            gx = sobel(ch[i], axis=1)
            gy = sobel(ch[i], axis=0)
            mag = np.sqrt(gx**2 + gy**2)
            grad[i] = mag.mean()
            grad_max[i] = mag.max()
            grad_std[i] = mag.std()
        features.extend([grad, grad_max, grad_std])
        names.extend([f"{prefix}_grad_mean", f"{prefix}_grad_max", f"{prefix}_grad_std"])

    vv = X[:, vv_ci].reshape(N, -1)
    vh = X[:, vh_ci].reshape(N, -1)
    ratio = vv - vh
    features.append(ratio.mean(axis=1))
    names.append("vv_vh_ratio_mean")
    features.append(ratio.std(axis=1))
    names.append("vv_vh_ratio_std")

    for ci, prefix in [(vv_ci, "vv"), (vh_ci, "vh")]:
        ch = X[:, ci]
        lvar = np.zeros(N, dtype=np.float32)
        for i in range(N):
            mu = uniform_filter(ch[i], size=3)
            mu2 = uniform_filter(ch[i]**2, size=3)
            lvar[i] = (mu2 - mu**2).mean()
        features.append(lvar)
        names.append(f"{prefix}_localvar_mean")

    for ci, prefix in [(vv_ci, "vv"), (vh_ci, "vh")]:
        ch_flat = X[:, ci].reshape(N, -1)
        features.append(skew(ch_flat, axis=1))
        names.append(f"{prefix}_skew")
        features.append(kurtosis(ch_flat, axis=1))
        names.append(f"{prefix}_kurt")

    if has_litho:
        litho = X[:, litho_ci]
        litho_flat = litho.reshape(N, -1).astype(int)
        dominant_litho = np.zeros(N, dtype=np.float32)
        for i in range(N):
            vals_nz = litho_flat[i][litho_flat[i] > 0]
            if len(vals_nz) > 0:
                uniq, counts = np.unique(vals_nz, return_counts=True)
                dominant_litho[i] = uniq[np.argmax(counts)]
        features.append(dominant_litho)
        names.append("dominant_litho")

        diversity = np.zeros(N, dtype=np.float32)
        for i in range(N):
            vals = litho_flat[i]
            diversity[i] = len(np.unique(vals[vals > 0]))
        features.append(diversity)
        names.append("litho_diversity")

        npix = litho_flat.shape[1]
        suscept_frac = np.isin(litho_flat, [4, 6, 7]).sum(axis=1) / npix
        features.append(suscept_frac.astype(np.float32))
        names.append("suscept_litho_frac")

        zero_frac = (litho_flat == 0).sum(axis=1) / npix
        features.append(zero_frac.astype(np.float32))
        names.append("litho_zero_frac")

        intrusive_frac = (litho_flat == 2).sum(axis=1) / npix
        features.append(intrusive_frac.astype(np.float32))
        names.append("intrusive_litho_frac")

        metamorphic_frac = (litho_flat == 3).sum(axis=1) / npix
        features.append(metamorphic_frac.astype(np.float32))
        names.append("metamorphic_litho_frac")

    dem = X[:, dem_ci].reshape(N, -1)
    slope_arr = X[:, slope_ci].reshape(N, -1)
    aspect_arr = X[:, aspect_ci].reshape(N, -1)
    curv_arr = X[:, curv_ci].reshape(N, -1)
    ridge_arr = X[:, dist_ridge_ci].reshape(N, -1)
    stream_arr = X[:, dist_stream_ci].reshape(N, -1)

    dem_relief = dem.max(axis=1) - dem.min(axis=1)
    features.append(dem_relief)
    names.append("dem_relief")
    steep_frac = (slope_arr > 20).sum(axis=1) / slope_arr.shape[1]
    features.append(steep_frac.astype(np.float32))
    names.append("steep_frac")
    very_steep_frac = (slope_arr > 35).sum(axis=1) / slope_arr.shape[1]
    features.append(very_steep_frac.astype(np.float32))
    names.append("very_steep_frac")
    aspect_div = aspect_arr.std(axis=1) / 360.0
    features.append(aspect_div)
    names.append("aspect_diversity")
    features.append(curv_arr.mean(axis=1))
    names.append("curvature_mean")
    features.append(curv_arr.std(axis=1))
    names.append("curvature_std")
    features.append(ridge_arr.mean(axis=1))
    names.append("dist_ridge_mean")
    features.append(stream_arr.mean(axis=1))
    names.append("dist_stream_mean")

    pga_mean = pga_stats["pga_mean"]
    slope_mean = slope_arr.mean(axis=1)
    features.append(pga_mean * slope_mean)
    names.append("pga_x_slope")
    features.append(pga_mean * dem_relief)
    names.append("pga_x_relief")
    features.append(pga_mean * steep_frac.astype(np.float32))
    names.append("pga_x_steep_frac")
    if has_litho:
        features.append(pga_mean * suscept_frac.astype(np.float32))
        names.append("pga_x_suscept_litho")

    feat_matrix = np.column_stack(features).astype(np.float32)
    feat_matrix = np.nan_to_num(feat_matrix, nan=0.0, posinf=0.0, neginf=0.0)
    return feat_matrix, names


def assign_spatial_blocks(filenames, block_size=5):
    rows = np.zeros(len(filenames), dtype=int)
    cols = np.zeros(len(filenames), dtype=int)
    for i, fname in enumerate(filenames):
        stem = Path(str(fname)).stem
        parts = stem.split("_")
        rows[i] = int(parts[1])
        cols[i] = int(parts[2])
    block_rows = rows // block_size
    block_cols = cols // block_size
    block_keys = list(set(zip(block_rows, block_cols)))
    block_map = {k: i for i, k in enumerate(sorted(block_keys))}
    blocks = np.array([block_map[(br, bc)] for br, bc in zip(block_rows, block_cols)])
    return blocks


def select_hard_negatives(feat_matrix, feature_names, labels, slope_pct=25):
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    slope_fi = feature_names.index("Slope_mean")
    litho_fi = feature_names.index("dominant_litho")
    pos_slopes = feat_matrix[pos_idx, slope_fi]
    slope_thr = np.percentile(pos_slopes, slope_pct)
    neg_slopes = feat_matrix[neg_idx, slope_fi]
    neg_lithos = feat_matrix[neg_idx, litho_fi].astype(int)
    valid_litho = np.isin(neg_lithos, [4, 6, 7])
    valid_slope = neg_slopes >= slope_thr
    hard_mask = valid_slope & valid_litho
    keep_neg = neg_idx[hard_mask]
    keep = np.concatenate([pos_idx, keep_neg])
    return keep, slope_thr


def compute_metrics(probs, labels, threshold=0.5):
    preds = (probs > threshold).astype(int)
    return {
        "acc": float(accuracy_score(labels, preds)),
        "prec": float(precision_score(labels, preds, zero_division=0)),
        "rec": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "auc": float(roc_auc_score(labels, probs)) if len(np.unique(labels)) > 1 else 0.0,
    }


def run_cv(X_feat, y, groups, feature_names, n_splits=5):
    from catboost import CatBoostClassifier, Pool

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    split_iter = list(splitter.split(X_feat, y, groups=groups))

    fold_results = []
    for fold_i, (train_idx, val_idx) in enumerate(split_iter):
        X_train, X_val = X_feat[train_idx], X_feat[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = CatBoostClassifier(**CATBOOST_PARAMS, random_seed=SEED + fold_i)
        train_pool = Pool(X_train, y_train, feature_names=feature_names)
        val_pool = Pool(X_val, y_val, feature_names=feature_names)
        model.fit(train_pool, eval_set=val_pool)

        val_probs = model.predict_proba(val_pool)[:, 1]
        m = compute_metrics(val_probs, y_val)
        fold_results.append(m)

    mean_f1 = np.mean([r["f1"] for r in fold_results])
    std_f1 = np.std([r["f1"] for r in fold_results])
    mean_auc = np.mean([r["auc"] for r in fold_results])
    std_auc = np.std([r["auc"] for r in fold_results])
    mean_prec = np.mean([r["prec"] for r in fold_results])
    mean_rec = np.mean([r["rec"] for r in fold_results])

    return {
        "mean_f1": float(mean_f1), "std_f1": float(std_f1),
        "mean_auc": float(mean_auc), "std_auc": float(std_auc),
        "mean_prec": float(mean_prec), "mean_rec": float(mean_rec),
        "per_fold": fold_results,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5", required=True)
    parser.add_argument("--pga", required=True)
    parser.add_argument("--outdir", default="sensitivity_hn_results")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    t0 = time.time()

    print("=" * 65)
    print("HARD NEGATIVE THRESHOLD SENSITIVITY — MAULE 2010")
    print("=" * 65)

    print("\n[1/3] Loading data...")
    with h5py.File(args.h5, "r") as f:
        X = f["X"][:].astype(np.float32)
        Y = f["Y"][:].astype(np.float32)
        ch_names = json.loads(f.attrs["channels"])

    labels = (Y.sum(axis=(1, 2, 3)) > 0).astype(int)
    print(f"  X: {X.shape}, Labels: {labels.sum()} pos / {len(labels)-labels.sum()} neg")

    pga_data = np.load(args.pga)
    pga_stats = {k: pga_data[k].astype(np.float32)
                 for k in ["pga_mean", "pga_max", "pga_std", "pga_p25", "pga_p50", "pga_p75"]}
    filenames = list(pga_data["filenames"])

    print("\n[2/3] Extracting features...")
    feat_matrix, feature_names = extract_features(X, ch_names, pga_stats)
    blocks = assign_spatial_blocks(filenames, block_size=5)
    print(f"  Features: {feat_matrix.shape[1]}")

    print("\n[3/3] Running threshold sweep...")
    thresholds = [10, 15, 20, 25, 30, 35, 40, 50]
    results = {}

    for pct in thresholds:
        print(f"\n  ━━━ P{pct} ━━━")
        keep_idx, slope_thr = select_hard_negatives(feat_matrix, feature_names, labels, slope_pct=pct)
        X_hn = feat_matrix[keep_idx]
        y_hn = labels[keep_idx]
        g_hn = blocks[keep_idx]
        n_pos = int(y_hn.sum())
        n_neg = len(y_hn) - n_pos
        ratio = n_neg / n_pos if n_pos > 0 else 0
        print(f"  Slope thr: {slope_thr:.1f}°, N={len(y_hn)} ({n_pos}+/{n_neg}-), ratio={ratio:.2f}")

        res = run_cv(X_hn, y_hn, g_hn, feature_names)
        res["slope_threshold_deg"] = float(slope_thr)
        res["n_total"] = len(y_hn)
        res["n_pos"] = n_pos
        res["n_neg"] = n_neg
        res["neg_pos_ratio"] = float(ratio)
        results[f"P{pct}"] = res

        print(f"  F1={res['mean_f1']:.3f}±{res['std_f1']:.3f}  "
              f"AUC={res['mean_auc']:.3f}±{res['std_auc']:.3f}  "
              f"P={res['mean_prec']:.3f} R={res['mean_rec']:.3f}")

    # Summary table
    elapsed = time.time() - t0
    print(f"\n{'=' * 75}")
    print(f"{'Pct':<6s} {'Slope°':<8s} {'N':<8s} {'Neg:Pos':<10s} {'F1 (±std)':<18s} {'AUC (±std)':<18s}")
    print("-" * 75)
    for pct in thresholds:
        r = results[f"P{pct}"]
        print(f"P{pct:<4d} {r['slope_threshold_deg']:<8.1f} {r['n_total']:<8d} "
              f"{r['neg_pos_ratio']:<10.2f} "
              f"{r['mean_f1']:.3f} ± {r['std_f1']:.3f}{'':5s} "
              f"{r['mean_auc']:.3f} ± {r['std_auc']:.3f}")
    print(f"{'=' * 75}")
    print(f"Time: {elapsed/60:.1f} min")

    # Save
    output = {"thresholds": thresholds, "results": results, "elapsed_min": round(elapsed/60, 1)}
    with open(os.path.join(args.outdir, "sensitivity_hn_results.json"), "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved to {args.outdir}/sensitivity_hn_results.json")


if __name__ == "__main__":
    main()
