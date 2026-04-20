#!/usr/bin/env python3
"""
optuna_catboost.py

Optimización de hiperparámetros CatBoost con Optuna (TPE sampler).
Usa Spatial CV (StratifiedGroupKFold) como objetivo.

Requiere: optuna, catboost, h5py, numpy, scipy, scikit-learn, matplotlib
Ejecutar en WORKER.

Uso:
  python3 optuna_catboost.py --data maule_2010_dataset_v2.h5 --pga pga_patch_stats.npz
  python3 optuna_catboost.py --n_trials 300 --timeout 1800
"""

import os, sys, json, argparse, time
import numpy as np
import h5py
from pathlib import Path
from scipy.ndimage import sobel, uniform_filter
from scipy.stats import skew, kurtosis

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, roc_auc_score

import optuna
from optuna.samplers import TPESampler

# ── Argumentos ────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--data", default="maule_2010_dataset_v2.h5")
parser.add_argument("--pga", default="pga_patch_stats.npz")
parser.add_argument("--outdir", default="results_optuna_catboost")
parser.add_argument("--n_trials", type=int, default=300)
parser.add_argument("--timeout", type=int, default=3600, help="Timeout en segundos")
parser.add_argument("--folds", type=int, default=5)
parser.add_argument("--block_size", type=int, default=5)
parser.add_argument("--metric", default="f1", choices=["f1", "auc"])
args = parser.parse_args()

SEED = 42
np.random.seed(SEED)


# ══════════════════════════════════════════════════════════════
# Feature Extraction (idéntico a train_catboost_spatial_cv.py)
# ══════════════════════════════════════════════════════════════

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
        stem = Path(fname).stem if hasattr(fname, 'stem') else Path(str(fname)).stem
        parts = stem.split("_")
        rows[i] = int(parts[1])
        cols[i] = int(parts[2])
    block_rows = rows // block_size
    block_cols = cols // block_size
    block_keys = list(set(zip(block_rows, block_cols)))
    block_map = {k: i for i, k in enumerate(sorted(block_keys))}
    blocks = np.array([block_map[(br, bc)] for br, bc in zip(block_rows, block_cols)])
    return blocks, rows, cols


def select_hard_negatives(feat_matrix, feature_names, labels, mode="slope_litho",
                           slope_pct=25):
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    if mode == "none":
        return np.arange(len(labels))

    slope_fi = feature_names.index("Slope_mean")
    pos_slopes = feat_matrix[pos_idx, slope_fi]
    neg_slopes = feat_matrix[neg_idx, slope_fi]
    slope_thr = np.percentile(pos_slopes, slope_pct)

    if mode == "slope_litho":
        litho_fi = feature_names.index("dominant_litho")
        neg_lithos = feat_matrix[neg_idx, litho_fi].astype(int)
        valid_litho = np.isin(neg_lithos, [4, 6, 7])
        valid_slope = neg_slopes >= slope_thr
        hard_mask = valid_slope & valid_litho
        keep_neg = neg_idx[hard_mask]
    elif mode == "slope_only":
        hard_mask = neg_slopes >= slope_thr
        keep_neg = neg_idx[hard_mask]
    else:
        keep_neg = neg_idx

    return np.concatenate([pos_idx, keep_neg])


# ══════════════════════════════════════════════════════════════
# Optuna Objective
# ══════════════════════════════════════════════════════════════

def create_objective(X_feat, y, groups, feature_names, n_folds, metric):
    """Crea la función objetivo para Optuna."""

    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    folds = list(splitter.split(X_feat, y, groups=groups))

    def objective(trial):
        from catboost import CatBoostClassifier, Pool

        # Hiperparámetros a optimizar
        params = {
            "iterations": trial.suggest_int("iterations", 100, 2000),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
            "depth": trial.suggest_int("depth", 3, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.1, 30.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 10.0),
            "random_strength": trial.suggest_float("random_strength", 0.0, 10.0),
            "border_count": trial.suggest_int("border_count", 32, 254),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 50),
            "auto_class_weights": trial.suggest_categorical(
                "auto_class_weights", ["Balanced", "SqrtBalanced", "None"]),
        }

        # Hard negative mining params
        hn_mode = trial.suggest_categorical("hard_neg_mode",
                                            ["slope_litho", "slope_only", "none"])
        hn_slope_pct = trial.suggest_int("hard_neg_slope_pct", 5, 50) if hn_mode != "none" else 25

        # Aplicar hard neg mining
        keep_idx = select_hard_negatives(X_feat_full, feature_names, y_full,
                                          mode=hn_mode, slope_pct=hn_slope_pct)
        X_hn = X_feat_full[keep_idx]
        y_hn = y_full[keep_idx]
        groups_hn = groups_full[keep_idx]

        # Re-crear folds con el dataset filtrado
        splitter_hn = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
        folds_hn = list(splitter_hn.split(X_hn, y_hn, groups=groups_hn))

        fold_scores = []
        for fold_i, (train_idx, val_idx) in enumerate(folds_hn):
            X_train, X_val = X_hn[train_idx], X_hn[val_idx]
            y_train, y_val = y_hn[train_idx], y_hn[val_idx]

            if params["auto_class_weights"] == "None":
                params["auto_class_weights"] = None

            model = CatBoostClassifier(
                **{k: v for k, v in params.items() if v is not None},
                task_type="CPU",
                random_seed=SEED + fold_i,
                verbose=0,
                early_stopping_rounds=50,
            )

            train_pool = Pool(X_train, y_train, feature_names=feature_names)
            val_pool = Pool(X_val, y_val, feature_names=feature_names)
            model.fit(train_pool, eval_set=val_pool)

            val_probs = model.predict_proba(val_pool)[:, 1]

            if metric == "f1":
                score = f1_score(y_val, (val_probs > 0.5).astype(int), zero_division=0)
            else:
                score = roc_auc_score(y_val, val_probs) if len(np.unique(y_val)) > 1 else 0
            fold_scores.append(score)

            # Poda: si el promedio parcial es muy bajo, abortar
            if fold_i >= 1:
                mean_so_far = np.mean(fold_scores)
                trial.report(mean_so_far, fold_i)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        return np.mean(fold_scores)

    return objective


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════

# Variables globales para la función objetivo (necesarias para hard neg mining dinámico)
X_feat_full = None
y_full = None
groups_full = None

def main():
    global X_feat_full, y_full, groups_full

    t0 = time.time()
    os.makedirs(args.outdir, exist_ok=True)

    print("=" * 60)
    print("OPTUNA — CATBOOST HYPERPARAMETER OPTIMIZATION")
    print("=" * 60)
    print(f"  Trials:   {args.n_trials}")
    print(f"  Timeout:  {args.timeout}s")
    print(f"  Metric:   {args.metric}")
    print(f"  Folds:    {args.folds}")

    # ── 1. Cargar datos ───────────────────────────────────────
    print(f"\n[1/3] Cargando datos y extrayendo features...")
    with h5py.File(args.data, "r") as f:
        X = f["X"][:].astype(np.float32)
        Y = f["Y"][:].astype(np.float32)
        ch_names = json.loads(f.attrs["channels"]) if "channels" in f.attrs else \
            [f"ch{i}" for i in range(X.shape[1])]

    labels_raw = (Y.sum(axis=(1, 2, 3)) > 0).astype(np.float32)

    pga_data = np.load(args.pga)
    pga_stats = {k: pga_data[k].astype(np.float32)
                 for k in ["pga_mean", "pga_max", "pga_std", "pga_p25", "pga_p50", "pga_p75"]}
    filenames = list(pga_data["filenames"])

    feat_matrix, feature_names = extract_features(X, ch_names, pga_stats)
    blocks, rows, cols = assign_spatial_blocks(filenames, block_size=args.block_size)

    # Guardar completo (sin hard neg) para que objective lo filtre dinámicamente
    X_feat_full = feat_matrix
    y_full = labels_raw.astype(int)
    groups_full = blocks

    n_pos = int(y_full.sum())
    n_neg = len(y_full) - n_pos
    print(f"  Dataset: {len(y_full)} ({n_pos} pos + {n_neg} neg), {feat_matrix.shape[1]} features")
    print(f"  Bloques: {len(np.unique(blocks))}")

    # ── 2. Optimización ───────────────────────────────────────
    print(f"\n[2/3] Optimizando ({args.n_trials} trials, timeout {args.timeout}s)...")

    objective = create_objective(feat_matrix, y_full, blocks, feature_names,
                                  args.folds, args.metric)

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=SEED, n_startup_trials=20),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1),
        study_name="catboost_landslide",
    )

    study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout,
                   show_progress_bar=True)

    # ── 3. Resultados ─────────────────────────────────────────
    print(f"\n[3/3] Resultados...")

    best = study.best_trial
    print(f"\n  Mejor trial #{best.number}:")
    print(f"    {args.metric.upper()}: {best.value:.4f}")
    print(f"    Params:")
    for k, v in best.params.items():
        print(f"      {k}: {v}")

    # Top 10 trials
    trials_sorted = sorted(study.trials, key=lambda t: t.value if t.value else 0, reverse=True)
    print(f"\n  Top 10 trials:")
    print(f"  {'#':<5s} {'Score':<10s} {'LR':<10s} {'Depth':<6s} {'Iter':<6s} {'L2':<8s} {'HN_mode':<12s}")
    for i, t in enumerate(trials_sorted[:10]):
        if t.value is None:
            continue
        p = t.params
        print(f"  {t.number:<5d} {t.value:<10.4f} {p.get('learning_rate', 0):<10.4f} "
              f"{p.get('depth', 0):<6d} {p.get('iterations', 0):<6d} "
              f"{p.get('l2_leaf_reg', 0):<8.2f} {p.get('hard_neg_mode', '?'):<12s}")

    # Stats del estudio
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    scores = [t.value for t in complete]

    print(f"\n  Estadísticas del estudio:")
    print(f"    Trials completados: {len(complete)}")
    print(f"    Trials podados:     {len(pruned)}")
    print(f"    Mejor score:        {max(scores):.4f}")
    print(f"    Mediana scores:     {np.median(scores):.4f}")
    print(f"    Peor score:         {min(scores):.4f}")

    # Comparación con baseline
    baseline_f1 = 0.716
    baseline_auc = 0.783
    if args.metric == "f1":
        delta = best.value - baseline_f1
        print(f"\n  vs Baseline CatBoost (Spatial CV):")
        print(f"    F1 baseline: {baseline_f1:.3f}")
        print(f"    F1 Optuna:   {best.value:.3f} ({delta:+.3f})")
    else:
        delta = best.value - baseline_auc
        print(f"\n  vs Baseline CatBoost (Spatial CV):")
        print(f"    AUC baseline: {baseline_auc:.3f}")
        print(f"    AUC Optuna:   {best.value:.3f} ({delta:+.3f})")

    # ── Guardar resultados ────────────────────────────────────
    elapsed = time.time() - t0

    summary = {
        "study_name": "catboost_landslide",
        "metric": args.metric,
        "n_trials": len(study.trials),
        "n_complete": len(complete),
        "n_pruned": len(pruned),
        "best_trial": best.number,
        "best_score": float(best.value),
        "best_params": best.params,
        "baseline": {"f1": baseline_f1, "auc": baseline_auc},
        "top_10": [
            {"trial": t.number, "score": float(t.value), "params": t.params}
            for t in trials_sorted[:10] if t.value is not None
        ],
        "all_scores": [float(s) for s in scores],
        "elapsed_min": round(elapsed / 60, 1),
        "config": vars(args),
    }

    with open(os.path.join(args.outdir, "optuna_catboost_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # Plot optimization history
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Optimization history
        ax = axes[0]
        trial_numbers = [t.number for t in complete]
        trial_scores = [t.value for t in complete]
        ax.scatter(trial_numbers, trial_scores, s=8, alpha=0.5, c="steelblue")
        best_so_far = np.maximum.accumulate(trial_scores)
        ax.plot(trial_numbers, best_so_far, c="red", lw=2, label="Best so far")
        ax.axhline(y=baseline_f1 if args.metric == "f1" else baseline_auc,
                   color="green", ls="--", lw=1, label="Baseline")
        ax.set_xlabel("Trial")
        ax.set_ylabel(args.metric.upper())
        ax.set_title("Optimization History")
        ax.legend()

        # Parameter importance (top params)
        ax = axes[1]
        param_imp = optuna.importance.get_param_importances(study)
        params_sorted = sorted(param_imp.items(), key=lambda x: x[1], reverse=True)[:12]
        pnames = [p[0] for p in params_sorted][::-1]
        pvals = [p[1] for p in params_sorted][::-1]
        ax.barh(range(len(pnames)), pvals, color="#FF9800")
        ax.set_yticks(range(len(pnames)))
        ax.set_yticklabels(pnames, fontsize=9)
        ax.set_xlabel("Importance")
        ax.set_title("Hyperparameter Importance")

        plt.tight_layout()
        fig.savefig(os.path.join(args.outdir, "optuna_catboost_plots.png"), dpi=150)
        plt.close(fig)
        print(f"  Plots guardados")
    except Exception as e:
        print(f"  Warning: no se pudieron crear plots: {e}")

    print(f"\n  Outputs en {args.outdir}/")
    print(f"  Tiempo total: {elapsed/60:.1f} min")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
