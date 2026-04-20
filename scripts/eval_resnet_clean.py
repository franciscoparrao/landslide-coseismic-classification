#!/usr/bin/env python3
"""
eval_resnet_clean.py

Evaluación LIMPIA de SE-ResNet18 con hiperparámetros Optuna
pero hard negative mining FIJO (no optimizado).

Evalúa 3 escenarios:
  A) Hard neg slope_litho pct=25 (original) + Spatial CV  (5 folds)
  B) Hard neg slope_litho pct=25 (original) + Random CV   (5 folds)
  C) Sin hard neg mining (1455 parches completos) + Spatial CV (5 folds)

HP del modelo: los mejores de Optuna trial #40 (excluyendo hard_neg params).
"""

import os, sys, json, time
import numpy as np
import h5py
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Hiperparámetros FIJOS de Optuna trial #40 (solo modelo) ──
RESNET_PARAMS = {
    "lr": 6.940566451246901e-05,
    "batch_size": 8,
    "dropout": 0.5800716119546141,
    "focal_alpha": 0.4228003749721726,
    "focal_gamma": 0.5134972638078554,
    "label_smooth": 0.07495271445528345,
    "mixup_alpha": 0.07891428388702312,
    "weight_decay": 8.172455793328194e-05,
    "noise_std": 0.009608009368883511,
    "channel_drop": 0.10465405459261043,
}

MAX_EPOCHS = 100
PATIENCE = 20


# ══════════════════════════════════════════════════════════════
# SE-ResNet18
# ══════════════════════════════════════════════════════════════

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, max(channels // reduction, 4)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 4), channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(x).unsqueeze(2).unsqueeze(3)
        return x * w


class SEResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, reduction=16):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch, reduction)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out += self.shortcut(x)
        return F.relu(out)


class SEResNet18(nn.Module):
    def __init__(self, in_channels, dropout=0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 64, 2)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(512, 1),
        )

    def _make_layer(self, in_ch, out_ch, blocks, stride=1):
        layers = [SEResBlock(in_ch, out_ch, stride)]
        for _ in range(1, blocks):
            layers.append(SEResBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return self.classifier(x)


# ══════════════════════════════════════════════════════════════
# Focal Loss
# ══════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = p * targets + (1 - p) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (alpha_t * focal_weight * ce).mean()


# ══════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════

class PatchDataset(Dataset):
    def __init__(self, X, labels, augment=False, noise_std=0.01, channel_drop_prob=0.1):
        self.X = torch.from_numpy(X)
        self.labels = torch.from_numpy(labels)
        self.augment = augment
        self.noise_std = noise_std
        self.channel_drop_prob = channel_drop_prob

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].clone()
        y = self.labels[idx]
        if self.augment:
            k = np.random.randint(0, 4)
            x = torch.rot90(x, k, [1, 2])
            if np.random.rand() > 0.5:
                x = torch.flip(x, [2])
            if np.random.rand() > 0.5:
                x = torch.flip(x, [1])
            if np.random.rand() > 0.3:
                x = x + torch.randn_like(x) * self.noise_std
            if np.random.rand() < self.channel_drop_prob:
                ch = np.random.randint(0, x.shape[0])
                x[ch] = 0.0
        return x, y


# ══════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════

def normalize(X, stats=None):
    if stats is None:
        stats = {}
        for c in range(X.shape[1]):
            ch = X[:, c]
            stats[c] = {"mean": float(ch.mean()), "std": float(ch.std())}
    X_norm = np.zeros_like(X, dtype=np.float32)
    for c in range(X.shape[1]):
        mu, sigma = stats[c]["mean"], stats[c]["std"]
        X_norm[:, c] = (X[:, c] - mu) / max(sigma, 1e-8)
    return X_norm, stats


def select_hard_negatives(X, labels, ch_names, slope_pct=25):
    """Hard neg: slope >= P(slope_pct) of positivos AND litho in {4,6,7}."""
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]

    slope_ci = ch_names.index("Slope")
    litho_ci = ch_names.index("Litho")

    pos_slopes = X[pos_idx, slope_ci].mean(axis=(1, 2))
    neg_slopes = X[neg_idx, slope_ci].mean(axis=(1, 2))
    slope_thr = np.percentile(pos_slopes, slope_pct)

    neg_lithos = []
    for i in neg_idx:
        vals = X[i, litho_ci].astype(int)
        vals_nz = vals[vals > 0]
        if len(vals_nz) > 0:
            uniq, counts = np.unique(vals_nz, return_counts=True)
            neg_lithos.append(uniq[np.argmax(counts)])
        else:
            neg_lithos.append(0)
    neg_lithos = np.array(neg_lithos)

    hard_mask = (neg_slopes >= slope_thr) & np.isin(neg_lithos, [4, 6, 7])
    keep_neg = neg_idx[hard_mask]
    keep = np.concatenate([pos_idx, keep_neg])
    return keep, slope_thr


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


# ══════════════════════════════════════════════════════════════
# Training one fold
# ══════════════════════════════════════════════════════════════

def train_one_fold(X_train, y_train, X_val, y_val, in_ch, fold_seed):
    """Train and return val probs (best epoch by F1)."""
    params = RESNET_PARAMS

    model = SEResNet18(in_channels=in_ch, dropout=params["dropout"]).to(device)
    criterion = FocalLoss(alpha=params["focal_alpha"], gamma=params["focal_gamma"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"],
                                   weight_decay=params["weight_decay"])

    warmup_epochs = 3
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS - warmup_epochs, eta_min=1e-6)

    ls = params["label_smooth"]
    y_train_smooth = np.where(y_train == 1, 1.0 - ls, ls)

    train_ds = PatchDataset(X_train, y_train_smooth.astype(np.float32),
                             augment=True, noise_std=params["noise_std"],
                             channel_drop_prob=params["channel_drop"])
    val_ds = PatchDataset(X_val, y_val.astype(np.float32), augment=False)

    train_loader = DataLoader(train_ds, batch_size=params["batch_size"],
                               shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=params["batch_size"],
                             shuffle=False, num_workers=0, pin_memory=True)

    best_f1 = 0
    best_probs = None
    no_improve = 0

    torch.manual_seed(fold_seed)

    for epoch in range(1, MAX_EPOCHS + 1):
        # LR warmup
        if epoch <= warmup_epochs:
            for pg in optimizer.param_groups:
                pg["lr"] = params["lr"] * epoch / warmup_epochs
        else:
            scheduler.step()

        # Train
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device).unsqueeze(1)

            if params["mixup_alpha"] > 0 and np.random.rand() > 0.5:
                lam = np.random.beta(params["mixup_alpha"], params["mixup_alpha"])
                lam = max(lam, 1 - lam)
                idx = torch.randperm(X_batch.size(0))
                mixed_x = lam * X_batch + (1 - lam) * X_batch[idx]
                logits = model(mixed_x)
                loss = lam * criterion(logits, y_batch) + (1 - lam) * criterion(logits, y_batch[idx])
            else:
                logits = model(X_batch)
                loss = criterion(logits, y_batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # Eval
        model.eval()
        all_probs, all_labels = [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                logits = model(X_batch.to(device))
                probs = torch.sigmoid(logits).cpu().numpy().flatten()
                all_probs.extend(probs)
                all_labels.extend(y_batch.numpy().flatten())

        probs_arr = np.array(all_probs)
        labels_arr = np.array(all_labels).astype(int)
        f1 = f1_score(labels_arr, (probs_arr > 0.5).astype(int), zero_division=0)

        if f1 > best_f1:
            best_f1 = f1
            best_probs = probs_arr.copy()
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= PATIENCE:
            break

    del model
    torch.cuda.empty_cache()
    return best_probs, epoch


# ══════════════════════════════════════════════════════════════
# CV runner
# ══════════════════════════════════════════════════════════════

def run_cv(X, labels, groups, ch_names, cv_type="spatial", n_splits=5, label=""):
    # Drop Angle
    angle_idx = ch_names.index("Angle")
    keep_ch = [i for i in range(X.shape[1]) if i != angle_idx]
    X_sel = X[:, keep_ch]
    in_ch = X_sel.shape[1]

    # Normalize on full set (consistent stats)
    X_norm, _ = normalize(X_sel)

    if cv_type == "spatial":
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        split_iter = list(splitter.split(X_norm, labels, groups=groups))
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        split_iter = list(splitter.split(X_norm, labels))

    oof_probs = np.zeros(len(labels))
    fold_results = []

    for fold_i, (train_idx, val_idx) in enumerate(split_iter):
        fold_t0 = time.time()
        X_train, X_val = X_norm[train_idx], X_norm[val_idx]
        y_train, y_val = labels[train_idx], labels[val_idx]

        best_probs, last_epoch = train_one_fold(
            X_train, y_train, X_val, y_val, in_ch,
            fold_seed=SEED + fold_i
        )
        oof_probs[val_idx] = best_probs

        m = compute_metrics(best_probs, y_val)
        fold_results.append(m)
        elapsed_fold = time.time() - fold_t0
        print(f"    Fold {fold_i+1}: F1={m['f1']:.3f} P={m['prec']:.3f} "
              f"R={m['rec']:.3f} AUC={m['auc']:.3f} "
              f"(ep={last_epoch}, {elapsed_fold/60:.1f} min)")

    m_oof = compute_metrics(oof_probs, labels)
    opt_thr, _ = find_optimal_threshold(oof_probs, labels)
    m_opt = compute_metrics(oof_probs, labels, threshold=opt_thr)
    cm = confusion_matrix(labels, (oof_probs > 0.5).astype(int))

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


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════

def main():
    t0 = time.time()
    outdir = "results_resnet_clean"
    os.makedirs(outdir, exist_ok=True)

    print("=" * 65)
    print("EVALUACION LIMPIA — SE-ResNet18 Optuna HP + Hard Neg FIJO")
    print("=" * 65)
    print(f"  Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  ResNet HP: lr={RESNET_PARAMS['lr']:.6f}, "
          f"dropout={RESNET_PARAMS['dropout']:.3f}, "
          f"focal_gamma={RESNET_PARAMS['focal_gamma']:.3f}")
    print(f"  Max epochs: {MAX_EPOCHS}, Patience: {PATIENCE}")

    # 1. Cargar datos
    print(f"\n[1/5] Cargando datos...")
    with h5py.File("maule_2010_dataset_v2.h5", "r") as f:
        X = f["X"][:].astype(np.float32)
        Y = f["Y"][:].astype(np.float32)
        ch_names = json.loads(f.attrs["channels"])

    labels = (Y.sum(axis=(1, 2, 3)) > 0).astype(int)
    print(f"  X: {X.shape}, Labels: {labels.sum()} pos / {len(labels)-labels.sum()} neg")

    pga_data = np.load("pga_patch_stats.npz")
    filenames = list(pga_data["filenames"])
    blocks = assign_spatial_blocks(filenames, block_size=5)
    print(f"  Bloques: {len(np.unique(blocks))}")

    # 2. Hard neg mining con slope_pct=25 FIJO (slope_litho)
    print(f"\n[2/5] Hard Negative Mining (slope_litho, pct=25 FIJO)...")
    keep_idx, slope_thr = select_hard_negatives(X, labels, ch_names, slope_pct=25)
    X_hn = X[keep_idx]
    y_hn = labels[keep_idx]
    g_hn = blocks[keep_idx]
    n_pos = int(y_hn.sum())
    n_neg = len(y_hn) - n_pos
    print(f"  Slope threshold: {slope_thr:.1f}")
    print(f"  Dataset: {len(y_hn)} ({n_pos} pos + {n_neg} neg)")

    # 3. Evaluaciones
    print(f"\n[3/5] Evaluando 3 escenarios (5-fold CV cada uno)...")

    # A) Hard neg P25 + Spatial CV
    print(f"\n  ━━━ A) Hard Neg P25 (slope_litho) + SPATIAL CV ━━━")
    res_a, oof_a = run_cv(X_hn, y_hn, g_hn, ch_names,
                           cv_type="spatial", label="Hard Neg P25 + Spatial CV")

    # B) Hard neg P25 + Random CV
    print(f"\n  ━━━ B) Hard Neg P25 (slope_litho) + RANDOM CV ━━━")
    res_b, oof_b = run_cv(X_hn, y_hn, g_hn, ch_names,
                           cv_type="random", label="Hard Neg P25 + Random CV")

    # C) Sin hard neg (1455 parches) + Spatial CV
    print(f"\n  ━━━ C) SIN Hard Neg (1455) + SPATIAL CV ━━━")
    res_c, oof_c = run_cv(X, labels, blocks, ch_names,
                           cv_type="spatial", label="Sin Hard Neg + Spatial CV")

    # 4. Tabla comparativa
    print(f"\n[4/5] Comparación final...")
    print(f"\n{'=' * 75}")
    print(f"{'Escenario':<45s} {'F1 (±std)':<18s} {'AUC (±std)':<18s}")
    print(f"{'-' * 75}")
    print(f"{'Baseline SE-ResNet18 v3 (P25, Random)':<45s} {'0.710 ± 0.020':<18s} {'0.710 ± 0.038':<18s}")
    print(f"{'A) Optuna HP + P25 fijo + Spatial':<45s} "
          f"{res_a['mean_f1']:.3f} ± {res_a['std_f1']:.3f}{'':5s} "
          f"{res_a['mean_auc']:.3f} ± {res_a['std_auc']:.3f}")
    print(f"{'B) Optuna HP + P25 fijo + Random':<45s} "
          f"{res_b['mean_f1']:.3f} ± {res_b['std_f1']:.3f}{'':5s} "
          f"{res_b['mean_auc']:.3f} ± {res_b['std_auc']:.3f}")
    print(f"{'C) Optuna HP + Sin HN + Spatial':<45s} "
          f"{res_c['mean_f1']:.3f} ± {res_c['std_f1']:.3f}{'':5s} "
          f"{res_c['mean_auc']:.3f} ± {res_c['std_auc']:.3f}")
    print(f"{'CatBoost Optuna clean (P25, Spatial)':<45s} {'0.743 ± 0.027':<18s} {'0.776 ± 0.014':<18s}")
    print(f"{'Optuna raw ResNet (P42, Spatial 3-fold)':<45s} {'0.854 (biased)':<18s} {'—':<18s}")
    print(f"{'=' * 75}")

    delta_a = res_a['mean_f1'] - 0.710
    print(f"\n  Delta A vs baseline v3: {delta_a:+.3f} F1")

    # 5. Guardar
    print(f"\n[5/5] Guardando...")
    elapsed = time.time() - t0
    summary = {
        "description": "Evaluacion limpia: HP de Optuna ResNet + hard neg FIJO a priori",
        "resnet_params": {k: v for k, v in RESNET_PARAMS.items()},
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "hard_neg_mode": "slope_litho",
        "hard_neg_slope_pct_fixed": 25,
        "scenario_A_hn25_spatial": res_a,
        "scenario_B_hn25_random": res_b,
        "scenario_C_noHN_spatial": res_c,
        "baselines": {
            "se_resnet18_v3_random": {"mean_f1": 0.710, "mean_auc": 0.710},
            "catboost_optuna_clean_spatial": {"mean_f1": 0.743, "mean_auc": 0.776},
            "optuna_raw_resnet_p42": {"mean_f1": 0.854, "note": "biased, 3-fold"},
        },
        "elapsed_min": round(elapsed / 60, 1),
    }

    with open(os.path.join(outdir, "summary_clean.json"), "w") as f:
        json.dump(summary, f, indent=2)

    np.savez(os.path.join(outdir, "oof_predictions.npz"),
             oof_a=oof_a, labels_a=y_hn,
             oof_b=oof_b,
             oof_c=oof_c, labels_c=labels)

    print(f"\n  Guardado en {outdir}/")
    print(f"  Tiempo total: {elapsed/60:.1f} min ({elapsed/3600:.1f}h)")
    print(f"{'=' * 65}")


if __name__ == "__main__":
    main()
