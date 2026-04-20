#!/usr/bin/env python3
"""
ablation_sar.py

SAR feature ablation experiment for reviewer response (R1.2/R2.5).

Trains CatBoost with and without SAR features to quantify the marginal
contribution of SAR backscatter to co-seismic landslide detection.

Two configurations:
  FULL:    All features (topo + PGA + SAR) — same as clean evaluation
  NO_SAR:  Only topographic + PGA features (SAR channels removed)

Runs for both Maule 2010 and Hokkaido 2018.
"""

import os, sys, json, time, argparse
import numpy as np
import h5py
from pathlib import Path
from scipy.ndimage import sobel, uniform_filter
from scipy.stats import skew, kurtosis

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

SEED = 42
np.random.seed(SEED)

# ── SAR feature name patterns ────────────────────────────────
SAR_PREFIXES = ("VV_dB_", "VH_dB_", "vv_grad_", "vv_vh_ratio_",
                "vv_localvar_", "vh_localvar_", "vv_skew", "vv_kurt",
                "vh_skew", "vh_kurt")

def is_sar_feature(name):
    """Return True if feature is derived from SAR channels."""
    return any(name.startswith(p) or name == p for p in SAR_PREFIXES)


# ── Feature extraction (from eval_catboost_clean.py / train_catboost_hokkaido.py)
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

    # Per-channel statistics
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

    # PGA statistics
    for key in ["pga_mean", "pga_max", "pga_std", "pga_p25", "pga_p50", "pga_p75"]:
        features.append(pga_stats[key])
        names.append(key)

    # Gradient features (Sobel)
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

    # Texture features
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

    # Lithology features (Maule only)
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

    # Topographic features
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

    # Interaction features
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


def run_spatial_cv(X_feat, y, groups, feature_names, catboost_params, n_splits=5, label=""):
    from catboost import CatBoostClassifier, Pool

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    split_iter = list(splitter.split(X_feat, y, groups=groups))

    oof_probs = np.zeros(len(y))
    fold_results = []

    for fold_i, (train_idx, val_idx) in enumerate(split_iter):
        X_train, X_val = X_feat[train_idx], X_feat[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = CatBoostClassifier(
            **catboost_params,
            random_seed=SEED + fold_i,
        )

        train_pool = Pool(X_train, y_train, feature_names=feature_names)
        val_pool = Pool(X_val, y_val, feature_names=feature_names)
        model.fit(train_pool, eval_set=val_pool)

        val_probs = model.predict_proba(val_pool)[:, 1]
        oof_probs[val_idx] = val_probs

        m = compute_metrics(val_probs, y_val)
        fold_results.append(m)
        print(f"    Fold {fold_i+1}: F1={m['f1']:.3f} P={m['prec']:.3f} "
              f"R={m['rec']:.3f} AUC={m['auc']:.3f}")

    m_oof = compute_metrics(oof_probs, y)
    mean_f1 = np.mean([r["f1"] for r in fold_results])
    std_f1 = np.std([r["f1"] for r in fold_results])
    mean_auc = np.mean([r["auc"] for r in fold_results])
    std_auc = np.std([r["auc"] for r in fold_results])

    print(f"\n  {label}")
    print(f"  OOF: F1={m_oof['f1']:.4f} P={m_oof['prec']:.4f} R={m_oof['rec']:.4f} AUC={m_oof['auc']:.4f}")
    print(f"  Per-fold: F1={mean_f1:.3f}±{std_f1:.3f}, AUC={mean_auc:.3f}±{std_auc:.3f}")

    return {
        "oof_metrics": m_oof,
        "mean_f1": float(mean_f1),
        "std_f1": float(std_f1),
        "mean_auc": float(mean_auc),
        "std_auc": float(std_auc),
        "per_fold": fold_results,
        "n_features": X_feat.shape[1],
    }


# ── Maule ablation ───────────────────────────────────────────

def run_maule(maule_h5, maule_pga):
    print("\n" + "=" * 65)
    print("SAR ABLATION — MAULE 2010")
    print("=" * 65)

    h5_path = maule_h5
    pga_path = maule_pga

    # Optuna HP (from clean evaluation)
    catboost_params = {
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

    print(f"\n[1/4] Loading data...")
    with h5py.File(h5_path, "r") as f:
        X = f["X"][:].astype(np.float32)
        Y = f["Y"][:].astype(np.float32)
        ch_names = json.loads(f.attrs["channels"])

    labels = (Y.sum(axis=(1, 2, 3)) > 0).astype(int)
    print(f"  X: {X.shape}, Labels: {labels.sum()} pos / {len(labels)-labels.sum()} neg")

    pga_data = np.load(pga_path)
    pga_stats = {k: pga_data[k].astype(np.float32)
                 for k in ["pga_mean", "pga_max", "pga_std", "pga_p25", "pga_p50", "pga_p75"]}
    filenames = [f.decode() if isinstance(f, bytes) else f for f in pga_data["filenames"]]

    print(f"\n[2/4] Extracting features...")
    feat_matrix, feature_names = extract_features(X, ch_names, pga_stats)
    blocks = assign_spatial_blocks(filenames, block_size=5)
    print(f"  Total features: {len(feature_names)}")

    # Hard negative mining (P25 fixed)
    print(f"\n[3/4] Hard Negative Mining (P25 fixed)...")
    keep_idx, slope_thr = select_hard_negatives(feat_matrix, feature_names, labels, slope_pct=25)
    X_hn = feat_matrix[keep_idx]
    y_hn = labels[keep_idx]
    g_hn = blocks[keep_idx]
    print(f"  Dataset: {len(y_hn)} ({int(y_hn.sum())} pos + {len(y_hn)-int(y_hn.sum())} neg)")

    # Identify SAR vs non-SAR features
    sar_mask = np.array([is_sar_feature(n) for n in feature_names])
    sar_names = [n for n, s in zip(feature_names, sar_mask) if s]
    nosar_names = [n for n, s in zip(feature_names, sar_mask) if not s]
    nosar_idx = np.where(~sar_mask)[0]

    print(f"\n  SAR features ({len(sar_names)}): {sar_names[:5]}...")
    print(f"  Non-SAR features ({len(nosar_names)}): {nosar_names[:5]}...")

    X_hn_nosar = X_hn[:, nosar_idx]

    print(f"\n[4/4] Running spatial CV...")

    print(f"\n  ━━━ FULL (all features, {X_hn.shape[1]}f) ━━━")
    res_full = run_spatial_cv(X_hn, y_hn, g_hn, feature_names,
                               catboost_params, label="FULL (Topo+PGA+SAR)")

    print(f"\n  ━━━ NO SAR (topo+PGA only, {X_hn_nosar.shape[1]}f) ━━━")
    res_nosar = run_spatial_cv(X_hn_nosar, y_hn, g_hn, nosar_names,
                                catboost_params, label="NO SAR (Topo+PGA only)")

    delta_f1 = res_full["mean_f1"] - res_nosar["mean_f1"]
    delta_auc = res_full["mean_auc"] - res_nosar["mean_auc"]

    print(f"\n{'=' * 60}")
    print(f"MAULE ABLATION SUMMARY")
    print(f"{'=' * 60}")
    print(f"  FULL:    F1={res_full['mean_f1']:.3f}±{res_full['std_f1']:.3f}  "
          f"AUC={res_full['mean_auc']:.3f}±{res_full['std_auc']:.3f}  ({res_full['n_features']}f)")
    print(f"  NO_SAR:  F1={res_nosar['mean_f1']:.3f}±{res_nosar['std_f1']:.3f}  "
          f"AUC={res_nosar['mean_auc']:.3f}±{res_nosar['std_auc']:.3f}  ({res_nosar['n_features']}f)")
    print(f"  Delta:   F1={delta_f1:+.3f}  AUC={delta_auc:+.3f}")
    print(f"{'=' * 60}")

    return {
        "event": "Maule 2010",
        "full": res_full,
        "no_sar": res_nosar,
        "delta_f1": float(delta_f1),
        "delta_auc": float(delta_auc),
        "sar_features": sar_names,
        "nosar_features": nosar_names,
        "n_samples": len(y_hn),
        "catboost_params": catboost_params,
    }


# ── Hokkaido ablation ────────────────────────────────────────

def run_hokkaido(hokkaido_h5, hokkaido_pga):
    print("\n" + "=" * 65)
    print("SAR ABLATION — HOKKAIDO 2018")
    print("=" * 65)

    h5_path = hokkaido_h5
    pga_path = hokkaido_pga

    # Default HP for Hokkaido (same as train_catboost_hokkaido.py)
    catboost_params = {
        "iterations": 1000,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 3.0,
        "auto_class_weights": "Balanced",
        "task_type": "CPU",
        "verbose": 0,
        "early_stopping_rounds": 50,
    }

    print(f"\n[1/3] Loading data...")
    with h5py.File(h5_path, "r") as f:
        X = f["X"][:].astype(np.float32)
        Y = f["Y"][:].astype(np.float32)
        ch_names = json.loads(f.attrs["channels"]) if "channels" in f.attrs else \
            [f"ch{i}" for i in range(X.shape[1])]

    labels = (Y.sum(axis=(1, 2, 3)) > 0).astype(int)
    print(f"  X: {X.shape}, Labels: {labels.sum()} pos / {len(labels)-labels.sum()} neg")
    print(f"  Channels: {ch_names}")

    pga_data = np.load(pga_path, allow_pickle=True)
    pga_stats = {k: pga_data[k].astype(np.float32)
                 for k in ["pga_mean", "pga_max", "pga_std", "pga_p25", "pga_p50", "pga_p75"]}
    filenames = [f.decode() if isinstance(f, bytes) else f for f in pga_data["filenames"]]

    print(f"\n[2/3] Extracting features...")
    feat_matrix, feature_names = extract_features(X, ch_names, pga_stats)
    blocks = assign_spatial_blocks(filenames, block_size=3)
    print(f"  Total features: {len(feature_names)}")

    # No hard negative mining for Hokkaido (N=102 too small)
    y = labels
    groups = blocks

    # Identify SAR vs non-SAR features
    sar_mask = np.array([is_sar_feature(n) for n in feature_names])
    sar_names = [n for n, s in zip(feature_names, sar_mask) if s]
    nosar_names = [n for n, s in zip(feature_names, sar_mask) if not s]
    nosar_idx = np.where(~sar_mask)[0]

    print(f"\n  SAR features ({len(sar_names)}): {sar_names[:5]}...")
    print(f"  Non-SAR features ({len(nosar_names)}): {nosar_names[:5]}...")

    X_nosar = feat_matrix[:, nosar_idx]

    print(f"\n[3/3] Running spatial CV...")

    print(f"\n  ━━━ FULL (all features, {feat_matrix.shape[1]}f) ━━━")
    res_full = run_spatial_cv(feat_matrix, y, groups, feature_names,
                               catboost_params, label="FULL (Topo+PGA+SAR)")

    print(f"\n  ━━━ NO SAR (topo+PGA only, {X_nosar.shape[1]}f) ━━━")
    res_nosar = run_spatial_cv(X_nosar, y, groups, nosar_names,
                                catboost_params, label="NO SAR (Topo+PGA only)")

    delta_f1 = res_full["mean_f1"] - res_nosar["mean_f1"]
    delta_auc = res_full["mean_auc"] - res_nosar["mean_auc"]

    print(f"\n{'=' * 60}")
    print(f"HOKKAIDO ABLATION SUMMARY")
    print(f"{'=' * 60}")
    print(f"  FULL:    F1={res_full['mean_f1']:.3f}±{res_full['std_f1']:.3f}  "
          f"AUC={res_full['mean_auc']:.3f}±{res_full['std_auc']:.3f}  ({res_full['n_features']}f)")
    print(f"  NO_SAR:  F1={res_nosar['mean_f1']:.3f}±{res_nosar['std_f1']:.3f}  "
          f"AUC={res_nosar['mean_auc']:.3f}±{res_nosar['std_auc']:.3f}  ({res_nosar['n_features']}f)")
    print(f"  Delta:   F1={delta_f1:+.3f}  AUC={delta_auc:+.3f}")
    print(f"{'=' * 60}")

    return {
        "event": "Hokkaido 2018",
        "full": res_full,
        "no_sar": res_nosar,
        "delta_f1": float(delta_f1),
        "delta_auc": float(delta_auc),
        "sar_features": sar_names,
        "nosar_features": nosar_names,
        "n_samples": len(y),
        "catboost_params": catboost_params,
    }


# ── Main ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SAR feature ablation experiment")
    parser.add_argument("--maule-h5", default="data/maule_training_dataset/maule_2010_dataset_v2.h5")
    parser.add_argument("--maule-pga", default="data/maule_training_dataset/pga_patch_stats.npz")
    parser.add_argument("--hokkaido-h5", default="data/hokkaido_2018/hokkaido_2018_dataset_sar2024.h5")
    parser.add_argument("--hokkaido-pga", default="data/hokkaido_2018/pga_patch_stats.npz")
    parser.add_argument("--outdir", default="ablation_sar_results")
    parser.add_argument("--dataset", default="both", choices=["maule", "hokkaido", "both"])
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    t0 = time.time()
    results = {}

    if args.dataset in ("maule", "both"):
        results["maule"] = run_maule(args.maule_h5, args.maule_pga)

    if args.dataset in ("hokkaido", "both"):
        results["hokkaido"] = run_hokkaido(args.hokkaido_h5, args.hokkaido_pga)

    elapsed = time.time() - t0

    # Final comparison
    print("\n" + "=" * 75)
    print("FINAL SAR ABLATION COMPARISON")
    print("=" * 75)
    print(f"{'Event':<14s} {'Config':<12s} {'Features':<10s} {'F1 (±std)':<18s} {'AUC (±std)':<18s}")
    print("-" * 75)
    for key in ["maule", "hokkaido"]:
        if key not in results:
            continue
        r = results[key]
        event = r["event"]
        for config, res in [("Full", r["full"]), ("No SAR", r["no_sar"])]:
            print(f"{event:<14s} {config:<12s} {res['n_features']:<10d} "
                  f"{res['mean_f1']:.3f} ± {res['std_f1']:.3f}{'':5s} "
                  f"{res['mean_auc']:.3f} ± {res['std_auc']:.3f}")
        print(f"{'':14s} {'Delta':<12s} {'':10s} "
              f"{r['delta_f1']:+.3f}{'':13s} {r['delta_auc']:+.3f}")
        print("-" * 75)
    print(f"\nTotal time: {elapsed/60:.1f} min")
    print("=" * 75)

    # Save
    results["elapsed_min"] = round(elapsed / 60, 1)
    outpath = os.path.join(args.outdir, "ablation_sar_results.json")
    with open(outpath, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {outpath}")


if __name__ == "__main__":
    main()
