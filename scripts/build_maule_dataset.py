#!/usr/bin/env python3
"""
build_maule_dataset.py

Construye dataset de entrenamiento para deslizamientos sísmicos Maule 2010.
Formato compatible con pipeline PALDI:
  X: (N, 8, 128, 128) float32 — channels-first
  Y: (N, 1, 128, 128) float32 — binary mask

Canales: [VV_dB, VH_dB, Angle, Slope, Aspect, DEM, TPI, TRI]

Pipeline:
  1. Cargar 1,227 puntos del inventario (4 shapefiles)
  2. Asignar puntos a grilla 128×128 px @ 30m (3.84 km)
  3. Para cada celda con puntos:
     - Descargar S1 RTC (VV, VH) → Lee filter → dB
     - Descargar DEM Copernicus GLO-30 → slope, aspect, TPI, TRI
     - Crear máscara de etiquetas (buffer 100 m alrededor de puntos)
  4. Generar parches negativos (celdas vacías cercanas)
  5. Exportar H5 + metadatos
"""

import os, sys, json, time, warnings
import numpy as np
import geopandas as gpd
import pandas as pd
from pathlib import Path
from shapely.geometry import Point, MultiPoint
from scipy.ndimage import uniform_filter, generic_filter
import h5py
import pystac_client
import planetary_computer
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
from pyproj import Transformer

warnings.filterwarnings("ignore")

# ── Configuración ──────────────────────────────────────────────
PATCH_SIZE   = 128
SCALE        = 30            # m/px
PATCH_M      = PATCH_SIZE * SCALE   # 3840 m
LABEL_BUF_M  = 100          # radio buffer etiquetas (m)
ANGLE_CONST  = 39.0         # ángulo incidencia medio S1 IW (°)
LEE_WIN      = 5            # ventana filtro Lee

CRS_UTM      = "EPSG:32719"
CRS_WGS      = "EPSG:4326"
SAR_DATES    = "2024-01-01/2024-12-31"
S1_COL       = "sentinel-1-rtc"
DEM_COL      = "cop-dem-glo-30"

NEG_RATIO    = 1.5           # negativos por cada positivo
NEG_RING     = 3             # celdas de distancia para muestreo negativo

BASE    = Path("/home/franciscoparrao/proyectos/landslide_dataset")
OUTD    = BASE / "data" / "maule_training_dataset"
CACHED  = OUTD / "cache"
H5OUT   = OUTD / "maule_2010_dataset.h5"
INV_DIR = (BASE / "landslide_earthquake_2010" /
           "Comprehensive earthquake-induced landslide inventory dataset"
           " of the 2010 Chile megathrust earthquake")
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

_tf = Transformer.from_crs(CRS_UTM, CRS_WGS, always_xy=True)


# ── Helpers ────────────────────────────────────────────────────

def bbox_wgs(bbox_utm):
    """Convierte bbox UTM → WGS84."""
    x1, y1 = _tf.transform(bbox_utm[0], bbox_utm[1])
    x2, y2 = _tf.transform(bbox_utm[2], bbox_utm[3])
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def lee_filter(img, size=LEE_WIN):
    """Filtro Lee adaptativo para speckle SAR."""
    mu  = uniform_filter(img, size=size)
    sq  = uniform_filter(img ** 2, size=size)
    var = np.clip(sq - mu ** 2, 0, None)
    noise = np.mean(var)
    if noise <= 0:
        return mu
    w = np.clip(var / (var + noise), 0, 1)
    return mu + w * (img - mu)


def read_reprojected(href, bbox_utm, nodata=np.nan):
    """Lee raster remoto, reproyecta a UTM 30 m y recorta al bbox."""
    dst_tf = from_bounds(*bbox_utm, PATCH_SIZE, PATCH_SIZE)
    out = np.full((PATCH_SIZE, PATCH_SIZE), nodata, dtype=np.float32)
    with rasterio.open(href) as src:
        reproject(
            rasterio.band(src, 1), out,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=dst_tf, dst_crs=CRS_UTM,
            resampling=Resampling.bilinear, dst_nodata=nodata,
        )
    return out


def topo_derivatives(dem):
    """Calcula slope, aspect, TPI, TRI (compatibles con pipeline original)."""
    dy, dx = np.gradient(dem, SCALE)
    slope  = np.degrees(np.arctan(np.sqrt(dx**2 + dy**2)))
    aspect = np.degrees(np.arctan2(-dy, dx))
    aspect = np.where(aspect < 0, aspect + 360, aspect)

    lmean = uniform_filter(dem, size=3, mode="reflect")
    tpi   = dem - lmean

    def _tri(v):
        c = v[len(v) // 2]
        return np.sqrt(np.sum((v - c) ** 2))
    tri = generic_filter(dem, _tri, size=3, mode="reflect")

    return slope, aspect, tpi, tri


# ── Carga de datos ─────────────────────────────────────────────

def load_inventory():
    """Carga y fusiona las 4 capas del inventario Maule 2010."""
    shps = sorted(INV_DIR.glob("*.shp"))
    gdfs = [gpd.read_file(s).to_crs(CRS_UTM) for s in shps]
    gdf  = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True), crs=CRS_UTM)
    print(f"  Inventario: {len(gdf)} puntos ({len(shps)} archivos)")
    return gdf


def assign_grid(gdf):
    """Asigna cada punto a una celda de grilla PATCH_M × PATCH_M."""
    xs, ys = gdf.geometry.x.values, gdf.geometry.y.values
    x0 = xs.min() - PATCH_M
    y0 = ys.min() - PATCH_M

    cols = ((xs - x0) / PATCH_M).astype(int)
    rows = ((ys - y0) / PATCH_M).astype(int)

    gdf = gdf.copy()
    gdf["_cell"] = [f"{r}_{c}" for r, c in zip(rows, cols)]

    cells = {}
    for cid, grp in gdf.groupby("_cell"):
        r, c = map(int, cid.split("_"))
        xmin = x0 + c * PATCH_M
        ymin = y0 + r * PATCH_M
        cells[cid] = {
            "bbox": (xmin, ymin, xmin + PATCH_M, ymin + PATCH_M),
            "points": grp,
            "n": len(grp),
        }
    print(f"  {len(cells)} celdas con puntos")
    return cells, x0, y0


# ── Descarga SAR y DEM ─────────────────────────────────────────

def get_s1(catalog, bbox_utm):
    """S1 RTC: VV, VH → Lee filter → dB.  Retorna (vv_db, vh_db) o None."""
    bw = bbox_wgs(bbox_utm)
    items = list(catalog.search(
        collections=[S1_COL], bbox=bw, datetime=SAR_DATES, limit=20,
    ).items())
    if not items:
        return None

    items.sort(key=lambda x: x.datetime, reverse=True)
    item = planetary_computer.sign(items[0])

    vv_lin = read_reprojected(item.assets["vv"].href, bbox_utm)
    vh_lin = read_reprojected(item.assets["vh"].href, bbox_utm)

    # Lee filter en potencia lineal
    vv_f = lee_filter(np.nan_to_num(vv_lin, nan=0))
    vh_f = lee_filter(np.nan_to_num(vh_lin, nan=0))

    with np.errstate(divide="ignore", invalid="ignore"):
        vv_db = 10 * np.log10(np.where(vv_f > 0, vv_f, np.nan))
        vh_db = 10 * np.log10(np.where(vh_f > 0, vh_f, np.nan))

    return vv_db, vh_db


def get_dem(catalog, bbox_utm):
    """DEM Copernicus GLO-30 reproyectado a 30 m UTM."""
    bw = bbox_wgs(bbox_utm)
    items = list(catalog.search(
        collections=[DEM_COL], bbox=bw, limit=4,
    ).items())
    if not items:
        return None

    signed = planetary_computer.sign(items[0])
    dem = read_reprojected(signed.assets["data"].href, bbox_utm)

    # Rellenar huecos con tiles adicionales
    if np.isnan(dem).any() and len(items) > 1:
        for extra in items[1:]:
            s = planetary_computer.sign(extra)
            d2 = read_reprojected(s.assets["data"].href, bbox_utm)
            fill = np.isnan(dem) & ~np.isnan(d2)
            dem[fill] = d2[fill]

    return dem


# ── Construcción de parches ────────────────────────────────────

def build_stack(catalog, bbox_utm):
    """Descarga SAR + DEM y construye stack de 8 canales (8, 128, 128)."""
    sar = get_s1(catalog, bbox_utm)
    if sar is None:
        return None
    vv, vh = sar

    dem = get_dem(catalog, bbox_utm)
    if dem is None:
        return None

    # Cobertura mínima
    valid = np.isfinite(vv) & np.isfinite(vh) & np.isfinite(dem)
    if valid.mean() < 0.5:
        return None

    dem_clean = np.nan_to_num(dem, nan=0)
    slope, aspect, tpi, tri = topo_derivatives(dem_clean)
    angle = np.full((PATCH_SIZE, PATCH_SIZE), ANGLE_CONST, np.float32)

    return np.stack([
        np.nan_to_num(vv, nan=0).astype(np.float32),   # 0: VV dB
        np.nan_to_num(vh, nan=0).astype(np.float32),   # 1: VH dB
        angle,                                           # 2: Angle
        slope.astype(np.float32),                        # 3: Slope
        aspect.astype(np.float32),                       # 4: Aspect
        dem_clean.astype(np.float32),                    # 5: DEM
        tpi.astype(np.float32),                          # 6: TPI
        tri.astype(np.float32),                          # 7: TRI
    ], axis=0)


def make_label(points_gdf, bbox_utm):
    """Máscara binaria: círculos de LABEL_BUF_M alrededor de puntos."""
    tf = from_bounds(*bbox_utm, PATCH_SIZE, PATCH_SIZE)
    shapes = [(g.buffer(LABEL_BUF_M), 1) for g in points_gdf.geometry]
    return rasterize(
        shapes, (PATCH_SIZE, PATCH_SIZE),
        transform=tf, fill=0, dtype=np.float32,
    )


# ── Procesamiento principal ────────────────────────────────────

def process_positives(cells, catalog):
    """Descarga y procesa celdas con deslizamientos (con cache)."""
    X, Y, fail = [], [], []
    total = len(cells)

    for i, (cid, info) in enumerate(cells.items()):
        cache_f = CACHED / f"pos_{cid}.npz"

        # Resumir desde cache si existe
        if cache_f.exists():
            d = np.load(cache_f)
            X.append(d["X"]); Y.append(d["Y"])
            print(f"\r  [{i+1}/{total}] {cid} (cache)", end="", flush=True)
            continue

        t0 = time.time()
        print(f"\r  [{i+1}/{total}] {cid} ({info['n']} pts) ...",
              end="", flush=True)

        try:
            stack = build_stack(catalog, info["bbox"])
            if stack is None:
                fail.append((cid, "datos insuficientes"))
                continue

            mask = make_label(info["points"], info["bbox"])
            mask = mask.reshape(1, PATCH_SIZE, PATCH_SIZE)

            # Guardar cache
            np.savez_compressed(cache_f, X=stack, Y=mask)
            X.append(stack); Y.append(mask)

            dt = time.time() - t0
            print(f" OK {dt:.1f}s", end="", flush=True)

        except Exception as e:
            fail.append((cid, str(e)[:80]))

    print(f"\n  Positivos: {len(X)} | Fallidos: {len(fail)}")
    for cid, reason in fail[:5]:
        print(f"    ✗ {cid}: {reason}")
    return X, Y, fail


def get_negative_candidates(cells, x0, y0):
    """Genera bboxes candidatas para parches negativos (celdas vecinas vacías)."""
    occupied = set()
    for cid in cells:
        r, c = map(int, cid.split("_"))
        occupied.add((r, c))

    candidates = set()
    for r, c in occupied:
        for dr in range(-NEG_RING, NEG_RING + 1):
            for dc in range(-NEG_RING, NEG_RING + 1):
                if (dr, dc) == (0, 0):
                    continue
                nr, nc = r + dr, c + dc
                if (nr, nc) not in occupied:
                    candidates.add((nr, nc))

    result = []
    for r, c in candidates:
        xmin = x0 + c * PATCH_M
        ymin = y0 + r * PATCH_M
        result.append((f"neg_{r}_{c}",
                        (xmin, ymin, xmin + PATCH_M, ymin + PATCH_M)))

    np.random.shuffle(result)
    return result


def process_negatives(neg_candidates, n_target, catalog):
    """Descarga parches negativos (sin deslizamientos)."""
    X, Y = [], []

    for cid, bbox in neg_candidates:
        if len(X) >= n_target:
            break

        cache_f = CACHED / f"{cid}.npz"
        if cache_f.exists():
            d = np.load(cache_f)
            X.append(d["X"]); Y.append(d["Y"])
            print(f"\r  Negativos: {len(X)}/{n_target} (cache)", end="", flush=True)
            continue

        try:
            stack = build_stack(catalog, bbox)
            if stack is None:
                continue

            mask = np.zeros((1, PATCH_SIZE, PATCH_SIZE), np.float32)
            np.savez_compressed(cache_f, X=stack, Y=mask)
            X.append(stack); Y.append(mask)
            print(f"\r  Negativos: {len(X)}/{n_target}", end="", flush=True)

        except Exception:
            continue

    print(f"\n  Negativos generados: {len(X)}")
    return X, Y


def export_h5(X_list, Y_list, path):
    """Exporta dataset como H5 comprimido."""
    Xa = np.stack(X_list)
    Ya = np.stack(Y_list)
    print(f"  Shape: X={Xa.shape}, Y={Ya.shape}")

    with h5py.File(path, "w") as f:
        f.create_dataset("X", data=Xa, dtype="float32",
                         compression="gzip", chunks=(1, 8, 128, 128))
        f.create_dataset("Y", data=Ya, dtype="float32",
                         compression="gzip", chunks=(1, 1, 128, 128))
        f.attrs["channels"] = json.dumps(
            ["VV_dB", "VH_dB", "Angle", "Slope", "Aspect", "DEM", "TPI", "TRI"])
        f.attrs["patch_size"]      = PATCH_SIZE
        f.attrs["scale_m"]         = SCALE
        f.attrs["label_buffer_m"]  = LABEL_BUF_M
        f.attrs["sar_source"]      = f"Sentinel-1 RTC {SAR_DATES}"
        f.attrs["dem_source"]      = "Copernicus GLO-30"
        f.attrs["speckle_filter"]  = f"Lee {LEE_WIN}x{LEE_WIN}"
        f.attrs["inventory"]       = "Maule 2010 earthquake (1227 pts)"

    mb = os.path.getsize(path) / 1024 / 1024
    print(f"  Guardado: {path} ({mb:.1f} MB)")


# ── Test de acceso ─────────────────────────────────────────────

def test_access(catalog, sample_bbox_utm):
    """Verifica acceso a S1 RTC y DEM antes de procesar todo."""
    print("  Verificando acceso a Planetary Computer...")
    bw = bbox_wgs(sample_bbox_utm)

    # S1
    items = list(catalog.search(
        collections=[S1_COL], bbox=bw, datetime=SAR_DATES, limit=1,
    ).items())
    if not items:
        print("  ✗ Sin cobertura S1 para el punto de prueba")
        return False
    item = planetary_computer.sign(items[0])
    print(f"  ✓ S1 RTC: {item.id} ({item.datetime.date()})")
    print(f"    Assets: {list(item.assets.keys())}")

    # DEM
    items_d = list(catalog.search(
        collections=[DEM_COL], bbox=bw, limit=1,
    ).items())
    if not items_d:
        print("  ✗ Sin cobertura DEM")
        return False
    d = planetary_computer.sign(items_d[0])
    print(f"  ✓ DEM: {items_d[0].id}")

    # Test download
    t0 = time.time()
    vv = read_reprojected(item.assets["vv"].href, sample_bbox_utm)
    dem = read_reprojected(d.assets["data"].href, sample_bbox_utm)
    dt = time.time() - t0
    print(f"  ✓ Test download OK ({dt:.1f}s)")
    print(f"    VV: {np.nanmin(vv):.2f} – {np.nanmax(vv):.4f}  "
          f"valid={np.isfinite(vv).mean():.0%}")
    print(f"    DEM: {np.nanmin(dem):.0f} – {np.nanmax(dem):.0f} m  "
          f"valid={np.isfinite(dem).mean():.0%}")
    return True


# ── Main ───────────────────────────────────────────────────────

def main():
    t_start = time.time()
    print("=" * 60)
    print("DATASET MAULE 2010 — DESLIZAMIENTOS SÍSMICOS")
    print("=" * 60)

    OUTD.mkdir(parents=True, exist_ok=True)
    CACHED.mkdir(parents=True, exist_ok=True)

    # 1. Inventario
    print("\n[1/6] Cargando inventario...")
    gdf = load_inventory()

    # 2. Grilla
    print("\n[2/6] Asignando a grilla...")
    cells, x0, y0 = assign_grid(gdf)

    # 3. Test de acceso
    print("\n[3/6] Test de acceso...")
    catalog = pystac_client.Client.open(STAC_URL)
    first_cell = next(iter(cells.values()))
    if not test_access(catalog, first_cell["bbox"]):
        print("\n✗ No se pudo acceder a los datos. Abortando.")
        sys.exit(1)

    # 4. Positivos
    print(f"\n[4/6] Procesando {len(cells)} parches positivos...")
    Xp, Yp, fail = process_positives(cells, catalog)

    if not Xp:
        print("\n✗ No se generaron parches positivos. Abortando.")
        sys.exit(1)

    # 5. Negativos
    n_neg = int(len(Xp) * NEG_RATIO)
    print(f"\n[5/6] Generando ~{n_neg} parches negativos...")
    neg_cands = get_negative_candidates(cells, x0, y0)
    print(f"  Candidatos disponibles: {len(neg_cands)}")
    Xn, Yn = process_negatives(neg_cands, n_neg, catalog)

    # 6. Exportar
    print(f"\n[6/6] Exportando H5...")
    export_h5(Xp + Xn, Yp + Yn, H5OUT)

    # Metadatos
    elapsed = time.time() - t_start
    meta = {
        "n_positive": len(Xp),
        "n_negative": len(Xn),
        "n_total": len(Xp) + len(Xn),
        "n_failed": len(fail),
        "n_inventory_points": len(gdf),
        "n_grid_cells": len(cells),
        "elapsed_minutes": round(elapsed / 60, 1),
        "failed_cells": [(c, r) for c, r in fail[:30]],
        "config": {
            "patch_size": PATCH_SIZE,
            "scale_m": SCALE,
            "label_buffer_m": LABEL_BUF_M,
            "sar_dates": SAR_DATES,
            "neg_ratio": NEG_RATIO,
            "neg_ring_cells": NEG_RING,
            "angle_constant_deg": ANGLE_CONST,
            "lee_filter_win": LEE_WIN,
            "speckle_filter": f"Lee {LEE_WIN}x{LEE_WIN}",
            "crs": CRS_UTM,
        },
    }
    with open(OUTD / "dataset_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Resumen
    print(f"\n{'=' * 60}")
    print(f"RESUMEN")
    print(f"  Positivos:  {len(Xp)}")
    print(f"  Negativos:  {len(Xn)}")
    print(f"  Total:      {len(Xp) + len(Xn)}")
    print(f"  Fallidos:   {len(fail)}")
    print(f"  Tiempo:     {elapsed/60:.1f} min")
    print(f"  Archivo:    {H5OUT}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
