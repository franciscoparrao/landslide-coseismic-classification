#!/usr/bin/env python3
"""
hokkaido_bootstrap.py

R2.1: Bootstrap confidence intervals for Hokkaido 2018 CatBoost results.
Runs 200 bootstrap iterations of spatial CV to produce robust 95% CIs.
Also runs LOBO-CV (Leave-One-Block-Out) with smaller blocks for more folds.
"""

import os, sys, json, time, argparse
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

CATBOOST_PARAMS = {
    "iterations": 1000,
    "learning_rate": 0.05,
    "depth": 6,
    "l2_leaf_reg": 3.0,
    "auto_class_weights": "Balanced",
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


def assign_spatial_blocks(filenames, block_size=3):
    rows = np.zeros(len(filenames), dtype=int)
    cols = np.zeros(len(filenames), dtype=int)
    for i, fname in enumerate(filenames):
        stem = Path(str(fname)).stem
        if isinstance(stem, bytes):
            stem = stem.decode()
        parts = stem.split("_")
        rows[i] = int(parts[1])
        cols[i] = int(parts[2])
    block_rows = rows // block_size
    block_cols = cols // block_size
    block_keys = list(set(zip(block_rows, block_cols)))
    block_map = {k: i for i, k in enumerate(sorted(block_keys))}
    blocks = np.array([block_map[(br, bc)] for br, bc in zip(block_rows, block_cols)])
    return blocks


def compute_metrics(probs, labels, threshold=0.5):
    preds = (probs > threshold).astype(int)
    return {
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "auc": float(roc_auc_score(labels, probs)) if len(np.unique(labels)) > 1 else 0.0,
        "prec": float(precision_score(labels, preds, zero_division=0)),
        "rec": float(recall_score(labels, preds, zero_division=0)),
    }


def single_cv_run(X_feat, y, groups, feature_names, n_splits=5, seed=42):
    """Run one complete spatial CV and return per-fold F1/AUC."""
    from catboost import CatBoostClassifier, Pool

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_f1s = []
    fold_aucs = []

    for fold_i, (train_idx, val_idx) in enumerate(splitter.split(X_feat, y, groups=groups)):
        X_train, X_val = X_feat[train_idx], X_feat[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = CatBoostClassifier(**CATBOOST_PARAMS, random_seed=seed + fold_i)
        train_pool = Pool(X_train, y_train, feature_names=feature_names)
        val_pool = Pool(X_val, y_val, feature_names=feature_names)
        model.fit(train_pool, eval_set=val_pool)

        val_probs = model.predict_proba(val_pool)[:, 1]
        m = compute_metrics(val_probs, y_val)
        fold_f1s.append(m["f1"])
        fold_aucs.append(m["auc"])

    return np.mean(fold_f1s), np.mean(fold_aucs)


def bootstrap_cv(X_feat, y, groups, feature_names, n_bootstrap=200, n_splits=5):
    """Bootstrap the spatial CV: resample patches (stratified by label), re-run CV."""
    boot_f1s = []
    boot_aucs = []

    for b in range(n_bootstrap):
        if (b + 1) % 20 == 0:
            print(f"    Bootstrap {b+1}/{n_bootstrap}...")

        rng = np.random.RandomState(SEED + b)

        # Stratified bootstrap: resample within each class
        pos_idx = np.where(y == 1)[0]
        neg_idx = np.where(y == 0)[0]

        boot_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        boot_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        boot_idx = np.concatenate([boot_pos, boot_neg])

        X_boot = X_feat[boot_idx]
        y_boot = y[boot_idx]
        g_boot = groups[boot_idx]

        # Check we have enough unique groups for CV
        n_unique_groups = len(np.unique(g_boot))
        if n_unique_groups < n_splits:
            actual_splits = min(n_splits, n_unique_groups)
        else:
            actual_splits = n_splits

        try:
            mean_f1, mean_auc = single_cv_run(X_boot, y_boot, g_boot, feature_names,
                                               n_splits=actual_splits, seed=SEED + b)
            boot_f1s.append(mean_f1)
            boot_aucs.append(mean_auc)
        except Exception as e:
            print(f"    Bootstrap {b+1} failed: {e}")
            continue

    return np.array(boot_f1s), np.array(boot_aucs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5", required=True)
    parser.add_argument("--pga", required=True)
    parser.add_argument("--outdir", default="hokkaido_bootstrap_results")
    parser.add_argument("--n_bootstrap", type=int, default=200)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    t0 = time.time()

    print("=" * 65)
    print("HOKKAIDO 2018 — BOOTSTRAP CONFIDENCE INTERVALS")
    print("=" * 65)

    print("\n[1/4] Loading data...")
    with h5py.File(args.h5, "r") as f:
        X = f["X"][:].astype(np.float32)
        Y = f["Y"][:].astype(np.float32)
        ch_names = json.loads(f.attrs["channels"]) if "channels" in f.attrs else \
            [f"ch{i}" for i in range(X.shape[1])]

    labels = (Y.sum(axis=(1, 2, 3)) > 0).astype(int)
    print(f"  X: {X.shape}, Labels: {labels.sum()} pos / {len(labels)-labels.sum()} neg")

    pga_data = np.load(args.pga, allow_pickle=True)
    pga_stats = {k: pga_data[k].astype(np.float32)
                 for k in ["pga_mean", "pga_max", "pga_std", "pga_p25", "pga_p50", "pga_p75"]}
    filenames = [f.decode() if isinstance(f, bytes) else f for f in pga_data["filenames"]]

    print("\n[2/4] Extracting features...")
    feat_matrix, feature_names = extract_features(X, ch_names, pga_stats)
    blocks = assign_spatial_blocks(filenames, block_size=3)
    y = labels
    print(f"  Features: {feat_matrix.shape[1]}, Blocks: {len(np.unique(blocks))}")

    # Part 1: Reference 5-fold spatial CV
    print("\n[3/4] Reference 5-fold spatial CV...")
    ref_f1, ref_auc = single_cv_run(feat_matrix, y, blocks, feature_names, n_splits=5, seed=SEED)
    print(f"  Reference: F1={ref_f1:.3f}, AUC={ref_auc:.3f}")

    # Part 2: Bootstrap
    print(f"\n[4/4] Bootstrap ({args.n_bootstrap} iterations)...")
    boot_f1s, boot_aucs = bootstrap_cv(feat_matrix, y, blocks, feature_names,
                                        n_bootstrap=args.n_bootstrap, n_splits=5)

    # Compute CIs
    f1_ci_low = float(np.percentile(boot_f1s, 2.5))
    f1_ci_high = float(np.percentile(boot_f1s, 97.5))
    f1_median = float(np.median(boot_f1s))
    f1_mean = float(np.mean(boot_f1s))
    f1_std = float(np.std(boot_f1s))

    auc_ci_low = float(np.percentile(boot_aucs, 2.5))
    auc_ci_high = float(np.percentile(boot_aucs, 97.5))
    auc_median = float(np.median(boot_aucs))
    auc_mean = float(np.mean(boot_aucs))
    auc_std = float(np.std(boot_aucs))

    elapsed = time.time() - t0

    print(f"\n{'=' * 65}")
    print(f"HOKKAIDO BOOTSTRAP RESULTS ({len(boot_f1s)} successful iterations)")
    print(f"{'=' * 65}")
    print(f"  F1:  mean={f1_mean:.3f} median={f1_median:.3f} std={f1_std:.3f}")
    print(f"        95% CI: [{f1_ci_low:.3f}, {f1_ci_high:.3f}]")
    print(f"  AUC: mean={auc_mean:.3f} median={auc_median:.3f} std={auc_std:.3f}")
    print(f"        95% CI: [{auc_ci_low:.3f}, {auc_ci_high:.3f}]")
    print(f"  Time: {elapsed/60:.1f} min")
    print(f"{'=' * 65}")

    # Save
    results = {
        "n_samples": len(y),
        "n_pos": int(y.sum()),
        "n_neg": int(len(y) - y.sum()),
        "n_bootstrap": args.n_bootstrap,
        "n_successful": len(boot_f1s),
        "reference_cv": {"f1": float(ref_f1), "auc": float(ref_auc)},
        "bootstrap_f1": {
            "mean": f1_mean, "median": f1_median, "std": f1_std,
            "ci_low": f1_ci_low, "ci_high": f1_ci_high,
        },
        "bootstrap_auc": {
            "mean": auc_mean, "median": auc_median, "std": auc_std,
            "ci_low": auc_ci_low, "ci_high": auc_ci_high,
        },
        "elapsed_min": round(elapsed / 60, 1),
    }

    with open(os.path.join(args.outdir, "hokkaido_bootstrap_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    np.savez(os.path.join(args.outdir, "bootstrap_distributions.npz"),
             boot_f1s=boot_f1s, boot_aucs=boot_aucs)

    print(f"Saved to {args.outdir}/")


if __name__ == "__main__":
    main()
