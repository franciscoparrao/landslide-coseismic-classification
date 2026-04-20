#!/usr/bin/env python3
"""
optuna_resnet.py

Optimización de hiperparámetros SE-ResNet18 con Optuna.
Usa Spatial CV (StratifiedGroupKFold) — 1 fold por trial para velocidad.

Requiere: optuna, torch, h5py, numpy, scikit-learn
Ejecutar en WORKER (GPU).

Uso:
  python3 optuna_resnet.py --data maule_2010_dataset_v2.h5 --pga pga_patch_stats.npz
  python3 optuna_resnet.py --n_trials 50 --timeout 43200
"""

import os, sys, json, argparse, time
import numpy as np
import h5py
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score

import optuna
from optuna.samplers import TPESampler

# ── Argumentos ────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--data", default="maule_2010_dataset_v2.h5")
parser.add_argument("--pga", default="pga_patch_stats.npz")
parser.add_argument("--outdir", default="results_optuna_resnet")
parser.add_argument("--n_trials", type=int, default=50)
parser.add_argument("--timeout", type=int, default=43200, help="Timeout en segundos (12h default)")
parser.add_argument("--folds_per_trial", type=int, default=3,
                    help="Folds por trial (3 para velocidad, 5 para precisión)")
parser.add_argument("--folds_total", type=int, default=5)
parser.add_argument("--block_size", type=int, default=5)
parser.add_argument("--max_epochs", type=int, default=60, help="Max epochs por trial (reducido para velocidad)")
parser.add_argument("--metric", default="f1", choices=["f1", "auc"])
args = parser.parse_args()

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")


# ══════════════════════════════════════════════════════════════
# SE-ResNet18 (idéntico a v3)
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
# Dataset + Training
# ══════════════════════════════════════════════════════════════

class PatchDataset(Dataset):
    def __init__(self, X, labels, augment=False, noise_std=0.1, channel_drop_prob=0.15):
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


def mixup_data(x, y, alpha=0.2):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    lam = max(lam, 1 - lam)
    idx = torch.randperm(x.size(0))
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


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


def train_one_fold(model, X_train, y_train, X_val, y_val, params, max_epochs):
    """Entrena un fold y devuelve el mejor F1 y AUC de validación."""
    criterion = FocalLoss(alpha=params["focal_alpha"], gamma=params["focal_gamma"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"],
                                   weight_decay=params["weight_decay"])

    warmup_epochs = 3
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs - warmup_epochs, eta_min=1e-6)

    # Label smoothing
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
    best_auc = 0
    patience = params.get("patience", 20)
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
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

        probs = np.array(all_probs)
        labels = np.array(all_labels).astype(int)
        f1 = f1_score(labels, (probs > 0.5).astype(int), zero_division=0)
        auc = roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else 0

        if f1 > best_f1:
            best_f1 = f1
            best_auc = auc
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    return best_f1, best_auc


# ══════════════════════════════════════════════════════════════
# Hard Negative Mining
# ══════════════════════════════════════════════════════════════

def select_hard_negatives(X, labels, ch_names, mode="slope_litho", slope_pct=25):
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    if mode == "none":
        return np.arange(len(labels))

    slope_ci = ch_names.index("Slope")
    pos_slopes = X[pos_idx, slope_ci].mean(axis=(1, 2))
    neg_slopes = X[neg_idx, slope_ci].mean(axis=(1, 2))
    slope_thr = np.percentile(pos_slopes, slope_pct)

    if mode == "slope_litho":
        litho_ci = ch_names.index("Litho")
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
    elif mode == "slope_only":
        keep_neg = neg_idx[neg_slopes >= slope_thr]
    else:
        keep_neg = neg_idx

    return np.concatenate([pos_idx, keep_neg])


# ══════════════════════════════════════════════════════════════
# Spatial Block Assignment
# ══════════════════════════════════════════════════════════════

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


# ══════════════════════════════════════════════════════════════
# Optuna Objective
# ══════════════════════════════════════════════════════════════

X_global = None
Y_global = None
ch_names_global = None
blocks_global = None

def create_objective(folds_per_trial, folds_total, max_epochs, metric):

    def objective(trial):
        global X_global, Y_global, ch_names_global, blocks_global

        # Hiperparámetros a optimizar
        params = {
            "lr": trial.suggest_float("lr", 5e-5, 2e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [8, 16, 32]),
            "dropout": trial.suggest_float("dropout", 0.1, 0.7),
            "focal_alpha": trial.suggest_float("focal_alpha", 0.1, 0.5),
            "focal_gamma": trial.suggest_float("focal_gamma", 0.5, 4.0),
            "label_smooth": trial.suggest_float("label_smooth", 0.0, 0.15),
            "mixup_alpha": trial.suggest_float("mixup_alpha", 0.0, 0.5),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
            "noise_std": trial.suggest_float("noise_std", 0.0, 0.2),
            "channel_drop": trial.suggest_float("channel_drop", 0.0, 0.3),
            "patience": 20,
        }

        # Hard negative mining params
        hn_mode = trial.suggest_categorical("hard_neg_mode",
                                            ["slope_litho", "slope_only", "none"])
        hn_slope_pct = trial.suggest_int("hard_neg_slope_pct", 5, 50) if hn_mode != "none" else 25

        # Aplicar hard neg mining
        keep_idx = select_hard_negatives(X_global, Y_global, ch_names_global,
                                          mode=hn_mode, slope_pct=hn_slope_pct)
        X_sel = X_global[keep_idx]
        labels = Y_global[keep_idx]
        groups_sel = blocks_global[keep_idx]

        # Drop Angle
        angle_idx = ch_names_global.index("Angle")
        keep_ch = [i for i in range(X_sel.shape[1]) if i != angle_idx]
        X_sel = X_sel[:, keep_ch]
        in_ch = X_sel.shape[1]

        # Normalizar
        X_norm, _ = normalize(X_sel)

        # Spatial CV
        splitter = StratifiedGroupKFold(n_splits=folds_total, shuffle=True, random_state=SEED)
        folds = list(splitter.split(X_norm, labels, groups=groups_sel))

        # Solo evaluar folds_per_trial folds para velocidad
        fold_scores = []
        for fold_i in range(min(folds_per_trial, len(folds))):
            train_idx, val_idx = folds[fold_i]

            X_train = X_norm[train_idx]
            X_val = X_norm[val_idx]
            y_train = labels[train_idx]
            y_val = labels[val_idx]

            model = SEResNet18(in_channels=in_ch, dropout=params["dropout"]).to(device)

            f1, auc = train_one_fold(model, X_train, y_train, X_val, y_val,
                                      params, max_epochs)
            score = f1 if metric == "f1" else auc
            fold_scores.append(score)

            # Poda temprana
            trial.report(np.mean(fold_scores), fold_i)
            if trial.should_prune():
                raise optuna.TrialPruned()

            # Liberar GPU
            del model
            torch.cuda.empty_cache()

        return np.mean(fold_scores)

    return objective


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════

def main():
    global X_global, Y_global, ch_names_global, blocks_global

    t0 = time.time()
    os.makedirs(args.outdir, exist_ok=True)

    print("=" * 60)
    print("OPTUNA — SE-ResNet18 HYPERPARAMETER OPTIMIZATION")
    print("=" * 60)
    print(f"  Trials:          {args.n_trials}")
    print(f"  Timeout:         {args.timeout}s ({args.timeout/3600:.1f}h)")
    print(f"  Folds/trial:     {args.folds_per_trial}")
    print(f"  Max epochs:      {args.max_epochs}")
    print(f"  Metric:          {args.metric}")

    # ── 1. Cargar datos ───────────────────────────────────────
    print(f"\n[1/3] Cargando datos...")
    with h5py.File(args.data, "r") as f:
        X = f["X"][:].astype(np.float32)
        Y = f["Y"][:].astype(np.float32)
        ch_names = json.loads(f.attrs["channels"]) if "channels" in f.attrs else \
            [f"ch{i}" for i in range(X.shape[1])]

    labels_raw = (Y.sum(axis=(1, 2, 3)) > 0).astype(np.float32)

    pga_data = np.load(args.pga)
    filenames = list(pga_data["filenames"])
    blocks = assign_spatial_blocks(filenames, block_size=args.block_size)

    X_global = X
    Y_global = labels_raw
    ch_names_global = ch_names
    blocks_global = blocks

    n_pos = int(labels_raw.sum())
    n_neg = len(labels_raw) - n_pos
    print(f"  Dataset: {len(labels_raw)} ({n_pos} pos + {n_neg} neg)")
    print(f"  Bloques: {len(np.unique(blocks))}")

    # ── 2. Optimización ───────────────────────────────────────
    print(f"\n[2/3] Optimizando ({args.n_trials} trials)...")

    objective = create_objective(args.folds_per_trial, args.folds_total,
                                  args.max_epochs, args.metric)

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=SEED, n_startup_trials=10),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0),
        study_name="resnet_landslide",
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
        if isinstance(v, float):
            print(f"      {k}: {v:.6f}")
        else:
            print(f"      {k}: {v}")

    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    scores = [t.value for t in complete]

    trials_sorted = sorted(complete, key=lambda t: t.value, reverse=True)
    print(f"\n  Top 10 trials:")
    for i, t in enumerate(trials_sorted[:10]):
        p = t.params
        print(f"    #{t.number}: {args.metric}={t.value:.4f} | "
              f"lr={p.get('lr',0):.5f} dropout={p.get('dropout',0):.2f} "
              f"focal_a={p.get('focal_alpha',0):.2f} focal_g={p.get('focal_gamma',0):.1f} "
              f"hn={p.get('hard_neg_mode','?')}")

    print(f"\n  Estadísticas:")
    print(f"    Completados: {len(complete)}")
    print(f"    Podados:     {len(pruned)}")
    print(f"    Mejor:       {max(scores):.4f}")
    print(f"    Mediana:     {np.median(scores):.4f}")

    baseline_f1 = 0.710
    delta = best.value - baseline_f1
    print(f"\n  vs Baseline SE-ResNet18 v3 (Random CV):")
    print(f"    F1 baseline: {baseline_f1:.3f}")
    print(f"    F1 Optuna:   {best.value:.3f} ({delta:+.3f})")

    # ── Guardar ───────────────────────────────────────────────
    elapsed = time.time() - t0

    summary = {
        "study_name": "resnet_landslide",
        "metric": args.metric,
        "n_trials": len(study.trials),
        "n_complete": len(complete),
        "n_pruned": len(pruned),
        "best_trial": best.number,
        "best_score": float(best.value),
        "best_params": best.params,
        "baseline": {"f1": 0.710, "auc": 0.710},
        "top_10": [
            {"trial": t.number, "score": float(t.value), "params": t.params}
            for t in trials_sorted[:10]
        ],
        "all_scores": [float(s) for s in scores],
        "elapsed_min": round(elapsed / 60, 1),
        "config": vars(args),
    }

    with open(os.path.join(args.outdir, "optuna_resnet_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # Plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        ax = axes[0]
        trial_numbers = [t.number for t in complete]
        trial_scores = [t.value for t in complete]
        ax.scatter(trial_numbers, trial_scores, s=10, alpha=0.5, c="steelblue")
        best_so_far = np.maximum.accumulate(trial_scores)
        ax.plot(trial_numbers, best_so_far, c="red", lw=2, label="Best so far")
        ax.axhline(y=baseline_f1, color="green", ls="--", lw=1, label="Baseline v3")
        ax.set_xlabel("Trial")
        ax.set_ylabel(args.metric.upper())
        ax.set_title("Optimization History")
        ax.legend()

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
        fig.savefig(os.path.join(args.outdir, "optuna_resnet_plots.png"), dpi=150)
        plt.close(fig)
    except Exception as e:
        print(f"  Warning: plots failed: {e}")

    print(f"\n  Tiempo total: {elapsed/60:.1f} min ({elapsed/3600:.1f}h)")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
