#!/usr/bin/env python3
"""
eval_catboost_clean.py

Evaluación LIMPIA de CatBoost con hiperparámetros Optuna
pero hard negative mining FIJO (no optimizado).

Evalúa 3 escenarios:
  A) Hard neg slope_pct=25 (original) + Spatial CV
  B) Hard neg slope_pct=25 (original) + Random CV
  C) Sin hard neg mining (1455 parches completos) + Spatial CV

Hiperparámetros CatBoost: los mejores de Optuna (excluyendo hard_neg params).
"""

import os, sys, json, time
import numpy as np
import h5py
from pathlib import Path
from scipy.ndimage import sobel, uniform_filter
from scipy.stats import skew, kurtosis

from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

SEED = 42
np.random.seed(SEED)

# ── Hiperparámetros FIJOS de Optuna (solo modelo, NO data selection) ──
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


# ── Feature extraction (idéntico a train_catboost_spatial_cv.py) ──────

def extract_features(X, ch_names, pga_stats):
    N = X.shape[0]
    features = []
    names = []

    vv_ci = ch_names.index("VV_dB")
    vh_ci = ch_names.index("VH_dB")
    slope_ci = ch_names.index("Slope")
    aspect_ci = ch_names.index("Aspect")
    dem_ci = ch_names.index("DEM")
    litho_ci = ch_names.index("Litho")
    curv_ci = ch_names.index("Curvature")
    dist_ridge_ci = ch_names.index("DistRidge")
    dist_stream_ci = ch_names.index("DistStream")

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
    neg_slopes = feat_matrix[neg_idx, slope_fi]
    slope_thr = np.percentile(pos_slopes, slope_pct)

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


def find_optimal_threshold(probs, labels):
    best_f1, best_thr = 0, 0.5
    for thr in np.arange(0.20, 0.80, 0.01):
        f1 = f1_score(labels, (probs > thr).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return float(best_thr), float(best_f1)


# ── Entrenamiento con CV ──────────────────────────────────────

def run_cv(X_feat, y, groups, feature_names, cv_type="spatial", n_splits=5, label=""):
    from catboost import CatBoostClassifier, Pool

    if cv_type == "spatial":
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        split_iter = list(splitter.split(X_feat, y, groups=groups))
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        split_iter = list(splitter.split(X_feat, y))

    oof_probs = np.zeros(len(y))
    fold_results = []

    for fold_i, (train_idx, val_idx) in enumerate(split_iter):
        X_train, X_val = X_feat[train_idx], X_feat[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = CatBoostClassifier(
            **CATBOOST_PARAMS,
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
    opt_thr, _ = find_optimal_threshold(oof_probs, y)
    m_opt = compute_metrics(oof_probs, y, threshold=opt_thr)
    cm = confusion_matrix(y, (oof_probs > 0.5).astype(int))

    mean_f1 = np.mean([r["f1"] for r in fold_results])
    std_f1 = np.std([r["f1"] for r in fold_results])
    mean_auc = np.mean([r["auc"] for r in fold_results])
    std_auc = np.std([r["auc"] for r in fold_results])

    print(f"\n  {label}")
    print(f"  OOF (thr=0.5): F1={m_oof['f1']:.4f} P={m_oof['prec']:.4f} "
          f"R={m_oof['rec']:.4f} AUC={m_oof['auc']:.4f}")
    print(f"  OOF (thr={opt_thr:.2f}): F1={m_opt['f1']:.4f} P={m_opt['prec']:.4f} "
          f"R={m_opt['rec']:.4f}")
    print(f"  CM: TN={cm[0][0]} FP={cm[0][1]} FN={cm[1][0]} TP={cm[1][1]}")
    print(f"  Per-fold: F1={mean_f1:.3f}±{std_f1:.3f}, AUC={mean_auc:.3f}±{std_auc:.3f}")

    return {
        "oof_default": m_oof,
        "oof_optimized": m_opt,
        "oof_threshold": opt_thr,
        "confusion_matrix": cm.tolist(),
        "mean_f1": float(mean_f1),
        "std_f1": float(std_f1),
        "mean_auc": float(mean_auc),
        "std_auc": float(std_auc),
        "per_fold": fold_results,
    }, oof_probs


# ── Main ──────────────────────────────────────────────────────

def main():
    t0 = time.time()
    outdir = "results_catboost_clean"
    os.makedirs(outdir, exist_ok=True)

    print("=" * 65)
    print("EVALUACION LIMPIA — CatBoost Optuna HP + Hard Neg FIJO")
    print("=" * 65)
    print(f"  CatBoost HP: depth={CATBOOST_PARAMS['depth']}, "
          f"lr={CATBOOST_PARAMS['learning_rate']:.4f}, "
          f"iter={CATBOOST_PARAMS['iterations']}, "
          f"min_leaf={CATBOOST_PARAMS['min_data_in_leaf']}")

    # 1. Cargar datos
    print(f"\n[1/5] Cargando datos...")
    with h5py.File("maule_2010_dataset_v2.h5", "r") as f:
        X = f["X"][:].astype(np.float32)
        Y = f["Y"][:].astype(np.float32)
        ch_names = json.loads(f.attrs["channels"])

    labels = (Y.sum(axis=(1, 2, 3)) > 0).astype(int)
    print(f"  X: {X.shape}, Labels: {labels.sum()} pos / {len(labels)-labels.sum()} neg")

    pga_data = np.load("pga_patch_stats.npz")
    pga_stats = {k: pga_data[k].astype(np.float32)
                 for k in ["pga_mean", "pga_max", "pga_std", "pga_p25", "pga_p50", "pga_p75"]}
    filenames = list(pga_data["filenames"])

    # 2. Features
    print(f"\n[2/5] Extrayendo features...")
    feat_matrix, feature_names = extract_features(X, ch_names, pga_stats)
    blocks = assign_spatial_blocks(filenames, block_size=5)
    print(f"  Features: {feat_matrix.shape[1]}, Bloques: {len(np.unique(blocks))}")

    # 3. Hard neg mining con slope_pct=25 FIJO
    print(f"\n[3/5] Hard Negative Mining (slope_pct=25 FIJO)...")
    keep_idx, slope_thr = select_hard_negatives(feat_matrix, feature_names, labels, slope_pct=25)
    X_hn = feat_matrix[keep_idx]
    y_hn = labels[keep_idx]
    g_hn = blocks[keep_idx]
    n_pos = int(y_hn.sum())
    n_neg = len(y_hn) - n_pos
    print(f"  Slope threshold: {slope_thr:.1f}")
    print(f"  Dataset: {len(y_hn)} ({n_pos} pos + {n_neg} neg)")

    # 4. Evaluaciones
    print(f"\n[4/5] Evaluando 3 escenarios...")

    # A) Hard neg P25 + Spatial CV
    print(f"\n  ━━━ A) Hard Neg P25 + SPATIAL CV ━━━")
    res_a, oof_a = run_cv(X_hn, y_hn, g_hn, feature_names,
                           cv_type="spatial", label="Hard Neg P25 + Spatial CV")

    # B) Hard neg P25 + Random CV
    print(f"\n  ━━━ B) Hard Neg P25 + RANDOM CV ━━━")
    res_b, oof_b = run_cv(X_hn, y_hn, g_hn, feature_names,
                           cv_type="random", label="Hard Neg P25 + Random CV")

    # C) Sin hard neg (1455 parches) + Spatial CV
    print(f"\n  ━━━ C) SIN Hard Neg (1455) + SPATIAL CV ━━━")
    res_c, oof_c = run_cv(feat_matrix, labels, blocks, feature_names,
                           cv_type="spatial", label="Sin Hard Neg + Spatial CV")

    # 5. Tabla comparativa
    print(f"\n[5/5] Comparación final...")
    print(f"\n{'=' * 75}")
    print(f"{'Escenario':<40s} {'F1 (±std)':<18s} {'AUC (±std)':<18s}")
    print(f"{'-' * 75}")
    print(f"{'Baseline manual (P25, Spatial)':<40s} {'0.716 ± 0.054':<18s} {'0.783 ± 0.037':<18s}")
    print(f"{'A) Optuna HP + P25 fijo + Spatial':<40s} "
          f"{res_a['mean_f1']:.3f} ± {res_a['std_f1']:.3f}{'':5s} "
          f"{res_a['mean_auc']:.3f} ± {res_a['std_auc']:.3f}")
    print(f"{'B) Optuna HP + P25 fijo + Random':<40s} "
          f"{res_b['mean_f1']:.3f} ± {res_b['std_f1']:.3f}{'':5s} "
          f"{res_b['mean_auc']:.3f} ± {res_b['std_auc']:.3f}")
    print(f"{'C) Optuna HP + Sin HN + Spatial':<40s} "
          f"{res_c['mean_f1']:.3f} ± {res_c['std_f1']:.3f}{'':5s} "
          f"{res_c['mean_auc']:.3f} ± {res_c['std_auc']:.3f}")
    print(f"{'SE-ResNet18 v3 (P25, Random)':<40s} {'0.710 ± 0.020':<18s} {'0.710 ± 0.038':<18s}")
    print(f"{'Optuna raw (P49, Spatial)':<40s} {'0.855 (biased)':<18s} {'—':<18s}")
    print(f"{'=' * 75}")

    delta_a = res_a['mean_f1'] - 0.716
    delta_c = res_c['mean_f1'] - 0.716
    print(f"\n  Delta A vs baseline: {delta_a:+.3f} F1")
    print(f"  Delta C vs baseline: {delta_c:+.3f} F1")

    # Guardar
    elapsed = time.time() - t0
    summary = {
        "description": "Evaluacion limpia: HP de Optuna + hard neg FIJO a priori",
        "catboost_params": CATBOOST_PARAMS,
        "hard_neg_slope_pct_fixed": 25,
        "scenario_A_hn25_spatial": res_a,
        "scenario_B_hn25_random": res_b,
        "scenario_C_noHN_spatial": res_c,
        "baselines": {
            "catboost_manual_spatial": {"mean_f1": 0.716, "mean_auc": 0.783},
            "se_resnet18_v3_random": {"mean_f1": 0.710, "mean_auc": 0.710},
            "optuna_raw_p49": {"mean_f1": 0.855, "note": "biased, not comparable"},
        },
        "elapsed_min": round(elapsed / 60, 1),
    }

    with open(os.path.join(outdir, "summary_clean.json"), "w") as f:
        json.dump(summary, f, indent=2)

    np.savez(os.path.join(outdir, "oof_predictions.npz"),
             oof_a=oof_a, labels_a=y_hn,
             oof_c=oof_c, labels_c=labels)

    print(f"\n  Guardado en {outdir}/")
    print(f"  Tiempo: {elapsed/60:.1f} min")
    print(f"{'=' * 65}")


if __name__ == "__main__":
    main()
