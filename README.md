# Patch-level co-seismic landslide classification

Code accompanying the paper:

> Parra, F., Gil-Costa, V., Bonacic, C., Marín, M. (2026). Patch-level co-seismic landslide classification from SAR and topographic features: data dredging bias, scale-dependent feature importance, and cross-event applicability for the 2010 Maule (Chile) and 2018 Hokkaido (Japan) earthquakes. *Computers & Geosciences*. [DOI pending]

## Overview

This repository contains the complete pipeline for patch-level co-seismic landslide classification using Sentinel-1 C-band SAR, Copernicus DEM, and USGS ShakeMap PGA data. The code reproduces all results reported in the paper, including:

- Dataset construction from Planetary Computer data sources
- CatBoost gradient boosting training with Optuna hyperparameter optimization
- SE-ResNet18 deep learning training
- Spatial block cross-validation (StratifiedGroupKFold)
- Data dredging quantification under clean evaluation protocol
- SAR feature ablation
- Hard negative threshold sensitivity analysis
- Bootstrap confidence intervals for Hokkaido
- Simple baseline comparison (logistic regression, random forest, slope threshold)

## Requirements

Python 3.10+ recommended. Install dependencies:

```bash
pip install -r requirements.txt
```

Main libraries: `catboost`, `torch`, `scikit-learn`, `optuna`, `rasterio`, `geopandas`, `pystac-client`, `planetary-computer`, `h5py`.

## Data

Processed H5 datasets and feature tables are deposited at Zenodo:

- **DOI**: [10.5281/zenodo.XXXXXXX](https://doi.org/10.5281/zenodo.XXXXXXX) (pending)

Source data (publicly available):

- **Maule 2010 inventory**: Serey et al. (2019), *Landslides*, DOI: 10.1007/s10346-019-01150-6
- **Hokkaido 2018 inventory**: [Kita 2018 GitHub](https://github.com/koukita/2018_09_06_atumatyou)
- **Sentinel-1 RTC**: [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com)
- **Copernicus DEM GLO-30**: [Copernicus Space Component](https://spacedata.copernicus.eu)
- **USGS ShakeMap**: [earthquake.usgs.gov/data/shakemap](https://earthquake.usgs.gov/data/shakemap/)

## Repository structure

```
.
├── scripts/
│   ├── build_maule_dataset.py          # Dataset construction for Maule 2010
│   ├── build_hokkaido_dataset.py       # Dataset construction for Hokkaido 2018
│   ├── download_pga_shakemap.py        # USGS ShakeMap download
│   ├── optuna_catboost.py              # CatBoost HP optimization
│   ├── optuna_resnet.py                # ResNet18 HP optimization
│   ├── eval_catboost_clean.py          # Clean evaluation protocol (CatBoost)
│   ├── eval_resnet_clean.py            # Clean evaluation protocol (ResNet)
│   ├── ablation_sar.py                 # SAR feature ablation
│   ├── sensitivity_hn_threshold.py     # Hard negative threshold sweep
│   ├── hokkaido_bootstrap.py           # Bootstrap CIs for Hokkaido
│   └── baseline_logistic.py            # Simple baselines (LogReg, RF, threshold)
├── docs/                                # Additional documentation
├── requirements.txt
├── LICENSE                              # MIT
├── CITATION.cff                         # Machine-readable citation
└── README.md
```

## Reproduction pipeline

### 1. Build datasets

```bash
# Maule 2010 (requires Serey et al. 2019 inventory shapefiles)
python scripts/build_maule_dataset.py

# Hokkaido 2018 (fetches inventory from Kita 2018 repo)
python scripts/build_hokkaido_dataset.py --sar_year 2024

# PGA ShakeMap
python scripts/download_pga_shakemap.py
```

Outputs: `maule_2010_dataset_v2.h5`, `hokkaido_2018_dataset_sar2024.h5`, `pga_patch_stats.npz`.

### 2. Hyperparameter optimization (reproduces the data dredging analysis)

```bash
python scripts/optuna_catboost.py --n_trials 300
python scripts/optuna_resnet.py --n_trials 42
```

### 3. Clean evaluation (main results, Scenario A)

```bash
python scripts/eval_catboost_clean.py --hn_slope_pct 25 --cv spatial
python scripts/eval_resnet_clean.py --hn_slope_pct 25 --cv spatial
```

### 4. SAR ablation

```bash
python scripts/ablation_sar.py \
    --maule-h5 maule_2010_dataset_v2.h5 \
    --hokkaido-h5 hokkaido_2018_dataset_sar2024.h5
```

### 5. Hard negative threshold sensitivity

```bash
python scripts/sensitivity_hn_threshold.py
```

### 6. Hokkaido bootstrap CIs

```bash
python scripts/hokkaido_bootstrap.py --n_iterations 200
```

### 7. Baseline comparison

```bash
python scripts/baseline_logistic.py
```

## Main results

| Model | Features | F1 (±std) | AUC (±std) |
|---|---:|---:|---:|
| Slope threshold | 1 | 0.604 ± 0.020 | 0.481 ± 0.033 |
| Logistic regression (top-3) | 3 | 0.639 ± 0.027 | 0.658 ± 0.032 |
| Logistic regression (all) | 95 | 0.674 ± 0.011 | 0.717 ± 0.014 |
| Random forest (top-5) | 5 | 0.675 ± 0.031 | 0.782 ± 0.021 |
| SE-ResNet18 | 11 ch | 0.741 ± 0.030 | 0.715 ± 0.012 |
| **CatBoost (Scenario A)** | **115** | **0.743 ± 0.027** | **0.776 ± 0.014** |

Full results for all scenarios (A/B/C × both models) and both study areas are in the paper.

## Citation

If you use this code, please cite:

```bibtex
@article{parra2026landslide,
  author  = {Parra, F. and Gil-Costa, V. and Bonacic, C. and Mar{\'i}n, M.},
  title   = {Patch-level co-seismic landslide classification from {SAR} and topographic features:
             data dredging bias, scale-dependent feature importance, and cross-event applicability
             for the 2010 {Maule} (Chile) and 2018 {Hokkaido} (Japan) earthquakes},
  journal = {Computers \& Geosciences},
  year    = {2026},
  note    = {Submitted}
}
```

## License

MIT License — see [LICENSE](LICENSE).

## Funding

This research was supported by the DICYT Postdoctoral Project, Code 062619MC_POSTDOC, Vicerrectoría de Investigación, Innovación y Creación, Universidad de Santiago de Chile.

## Contact

Francisco Parra — [francisco.parra.o@usach.cl](mailto:francisco.parra.o@usach.cl)
Departamento de Ingeniería Informática, Universidad de Santiago de Chile
