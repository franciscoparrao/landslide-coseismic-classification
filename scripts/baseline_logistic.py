#!/usr/bin/env python3
"""
Simple baselines — runs locally. Same as baseline_logistic.py but with local paths.
"""

import sys, json, os
import numpy as np
import h5py
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, roc_auc_score
from scipy.ndimage import sobel

sys.stdout.reconfigure(line_buffering=True)

BASE = Path("/home/franciscoparrao/proyectos/landslide_dataset")
H5_PATH = BASE / "data" / "maule_training_dataset" / "maule_2010_dataset_v2.h5"
PGA_PATH = BASE / "data" / "maule_training_dataset" / "pga_patch_stats.npz"
OUT_DIR = BASE / "data" / "baseline_logistic"
os.makedirs(OUT_DIR, exist_ok=True)

BLOCK_SIZE = 5
HN_SLOPE_PCT = 25

print("=" * 70)
print("SIMPLE BASELINES — LOGISTIC / RF vs CatBoost")
print("=" * 70)

print("\n[1] Loading data...")
with h5py.File(str(H5_PATH), 'r') as f:
    X_raw = f['X'][:]
    Y_raw = f['Y'][:]
    ch_str = f.attrs.get('channels', '[]')
    if isinstance(ch_str, bytes):
        ch_str = ch_str.decode()
    channels = json.loads(ch_str)

labels = (Y_raw[:, 0].max(axis=(1, 2)) > 0).astype(int)
print(f"  {X_raw.shape[0]} patches, {labels.sum()} pos, {len(labels)-labels.sum()} neg")
del Y_raw  # free memory

print("\n[2] Extracting features...")
feats = {}
for ci, ch in enumerate(channels):
    d = X_raw[:, ci]
    feats[f"{ch}_mean"] = np.nanmean(d, axis=(1, 2))
    feats[f"{ch}_std"] = np.nanstd(d, axis=(1, 2))
    feats[f"{ch}_min"] = np.nanmin(d, axis=(1, 2))
    feats[f"{ch}_max"] = np.nanmax(d, axis=(1, 2))
    feats[f"{ch}_p25"] = np.nanpercentile(d, 25, axis=(1, 2))
    feats[f"{ch}_p50"] = np.nanpercentile(d, 50, axis=(1, 2))
    feats[f"{ch}_p75"] = np.nanpercentile(d, 75, axis=(1, 2))

# Slope gradients
si = channels.index("Slope")
for i in range(X_raw.shape[0]):
    sx = sobel(X_raw[i, si], axis=0)
    sy = sobel(X_raw[i, si], axis=1)
    g = np.sqrt(sx**2 + sy**2)
    if i == 0:
        sg_mean = np.zeros(X_raw.shape[0])
        sg_std = np.zeros(X_raw.shape[0])
        sg_max = np.zeros(X_raw.shape[0])
    sg_mean[i] = np.nanmean(g)
    sg_std[i] = np.nanstd(g)
    sg_max[i] = np.nanmax(g)
feats["slope_grad_mean"] = sg_mean
feats["slope_grad_std"] = sg_std
feats["slope_grad_max"] = sg_max

# Steep fraction, relief
sd = X_raw[:, si]
feats["steep_frac_25"] = np.mean(sd > 25, axis=(1, 2))
di = channels.index("DEM")
dd = X_raw[:, di]
feats["dem_relief"] = np.nanmax(dd, axis=(1, 2)) - np.nanmin(dd, axis=(1, 2))

# PGA
if PGA_PATH.exists():
    pga = np.load(str(PGA_PATH), allow_pickle=True)
    for k in pga.files:
        arr = pga[k]
        if arr.dtype.kind in ('f', 'i', 'u'):  # numeric only
            feats[f"pga_{k}"] = arr
    print(f"  PGA: {[k for k in pga.files if pga[k].dtype.kind in ('f','i','u')]}")

del X_raw  # free ~2.5 GB

feat_names = sorted(feats.keys())
X_tab = np.column_stack([feats[fn] for fn in feat_names])
X_tab = np.nan_to_num(X_tab, nan=0, posinf=0, neginf=0)
print(f"  {X_tab.shape[1]} features")

print("\n[3] Hard negatives P25...")
slope_mean = feats["Slope_mean"]
thr = np.percentile(slope_mean[labels == 1], HN_SLOPE_PCT)
keep = (labels == 1) | (slope_mean >= thr)
X_hn = X_tab[keep]
y_hn = labels[keep]
print(f"  {keep.sum()} patches ({y_hn.sum()} pos, {(1-y_hn).sum()} neg)")

print("\n[4] Spatial blocks...")
n = len(X_tab)
nc = int(np.sqrt(n * 1.5))
groups_all = (np.arange(n) // nc // BLOCK_SIZE) * 1000 + (np.arange(n) % nc // BLOCK_SIZE)
groups_hn = groups_all[keep]

# Top features (from CatBoost Table 5)
TOP3 = ["Slope_mean", "TRI_mean", "slope_grad_std"]
TOP5 = TOP3 + ["TPI_min", "TRI_p75"]
TOP10 = TOP5 + ["Slope_p75", "Curvature_max", "slope_grad_max", "Slope_p50", "Slope_std"]

def idx(names):
    return [feat_names.index(n) for n in names if n in feat_names]

baselines = [
    ("Slope threshold", "thr", None),
    ("LogReg top-3", "lr", idx(TOP3)),
    ("LogReg top-5", "lr", idx(TOP5)),
    ("LogReg top-10", "lr", idx(TOP10)),
    ("LogReg ALL", "lr", None),
    ("RF top-5", "rf", idx(TOP5)),
]

print(f"\n[5] Running baselines...")
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
results = []

for name, mtype, fidx in baselines:
    X_use = X_hn[:, fidx] if fidx else X_hn
    f1s, aucs = [], []

    for tri, vai in cv.split(X_use, y_hn, groups_hn):
        Xt, Xv = X_use[tri], X_use[vai]
        yt, yv = y_hn[tri], y_hn[vai]

        if mtype == "thr":
            sc = feat_names.index("Slope_mean")
            st, sv = X_hn[tri, sc], X_hn[vai, sc]
            best_f, best_t = 0, 0
            for t in np.percentile(st, np.arange(10, 90, 5)):
                f = f1_score(yt, (st >= t).astype(int))
                if f > best_f:
                    best_f, best_t = f, t
            yp = (sv >= best_t).astype(int)
            ypr = sv / (sv.max() + 1e-9)
        elif mtype == "lr":
            sc = StandardScaler()
            Xts, Xvs = sc.fit_transform(Xt), sc.transform(Xv)
            m = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
            m.fit(Xts, yt)
            yp = m.predict(Xvs)
            ypr = m.predict_proba(Xvs)[:, 1]
        elif mtype == "rf":
            m = RandomForestClassifier(n_estimators=200, max_depth=6,
                                       random_state=42, class_weight="balanced", n_jobs=-1)
            m.fit(Xt, yt)
            yp = m.predict(Xv)
            ypr = m.predict_proba(Xv)[:, 1]

        f1s.append(f1_score(yv, yp))
        try:
            aucs.append(roc_auc_score(yv, ypr))
        except:
            aucs.append(0.5)

    mf1, sf1 = np.mean(f1s), np.std(f1s)
    mauc, sauc = np.mean(aucs), np.std(aucs)
    nf = len(fidx) if fidx else X_hn.shape[1]
    print(f"  {name:<25} {nf:>3}f  F1={mf1:.3f}±{sf1:.3f}  AUC={mauc:.3f}±{sauc:.3f}")
    results.append({"name": name, "f1": mf1, "f1_std": sf1, "auc": mauc,
                     "auc_std": sauc, "n_feat": nf})

print(f"\n  {'CatBoost (reference)':<25} 115f  F1=0.743±0.027  AUC=0.776±0.014")

with open(str(OUT_DIR / "baseline_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {OUT_DIR}/")
print("=" * 70)
