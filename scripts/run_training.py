#!/usr/bin/env python3
"""Wrapper para ejecutar entrenamiento en el worker."""
import subprocess, sys, os

os.chdir(os.path.expanduser("~/worker/maule_training"))

cmd = [
    sys.executable, "train_patch_classifier_64.py",
    "--data", "maule_2010_64x64.h5",
    "--outdir", "results_clf_64",
    "--epochs", "80",
    "--batch_size", "32",
    "--lr", "5e-4",
    "--folds", "5",
    "--tta", "8",
    "--mixup_alpha", "0.2",
]

print(f"CWD: {os.getcwd()}")
print(f"CMD: {' '.join(cmd)}")
print("=" * 60)
sys.stdout.flush()

result = subprocess.run(cmd)
sys.exit(result.returncode)
