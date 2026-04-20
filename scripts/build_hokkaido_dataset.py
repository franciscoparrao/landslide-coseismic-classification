#!/usr/bin/env python3
"""
build_hokkaido_dataset.py

Construye dataset de entrenamiento para deslizamientos sísmicos
Hokkaido Eastern Iburi 2018 (Mw 6.6).

Misma metodología que Maule 2010 para validación cruzada de eventos.
Diferencias clave:
  - Inventario basado en POLÍGONOS (6,116 slides) vs puntos
  - CRS: UTM 54N (EPSG:32654)
  - Área de estudio compacta (~65×72 km con buffer 20 km)
  - Sin litología (no hay mapa geológico japonés disponible)

Canales: [VV_dB, VH_dB, Angle, Slope, Aspect, DEM, TPI, TRI,
          Curvature, DistRidge, DistStream]  (11 canales)

Pipeline:
  1. Cargar 6,116 polígonos del inventario (GeoJSON de GitHub/Kita)
  2. Asignar centroides a grilla 128×128 px @ 30m (3.84 km)
  3. Extender área de estudio (+20 km buffer)
  4. Para cada celda con slides:
     - Descargar S1 RTC (VV, VH) → Lee filter → dB
     - Descargar DEM Copernicus GLO-30 → slope, aspect, TPI, TRI
     - Curvatura, dist_ridge, dist_stream
     - Rasterizar polígonos como máscara
  5. Generar parches negativos
  6. Exportar H5 + metadatos

Uso:
  python3 build_hokkaido_dataset.py
  python3 build_hokkaido_dataset.py --sar_year 2018  # post-event SAR
  python3 build_hokkaido_dataset.py --sar_year 2024  # retroactive (default)
"""

import os, sys, json, time, argparse, warnings
import numpy as np
import geopandas as gpd
from pathlib import Path
from scipy.ndimage import (uniform_filter, generic_filter, laplace,
                           maximum_filter, minimum_filter,
                           distance_transform_edt)
import h5py
import pystac_client
import planetary_computer
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
from pyproj import Transformer

warnings.filterwarnings("ignore")

# ── Argumentos ──────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Build Hokkaido 2018 dataset")
parser.add_argument("--sar_year", type=int, default=2024,
                    choices=[2018, 2024],
                    help="SAR year: 2018=post-event, 2024=retroactive")
parser.add_argument("--buffer_km", type=int, default=20,
                    help="Buffer around inventory (km, default=20)")
parser.add_argument("--neg_ratio", type=float, default=1.5,
                    help="Negatives per positive (default=1.5)")
parser.add_argument("--neg_ring", type=int, default=3,
                    help="Ring distance for negative sampling (cells, default=3)")
parser.add_argument("--ridge_win", type=int, default=11,
                    help="Ridge detection window (px, default=11)")
parser.add_argument("--stream_win", type=int, default=15,
                    help="Stream detection window (px, default=15)")
args = parser.parse_args()

# ── Configuración ──────────────────────────────────────────
PATCH_SIZE   = 128
SCALE        = 30            # m/px
PATCH_M      = PATCH_SIZE * SCALE   # 3840 m
ANGLE_CONST  = 39.0         # ángulo incidencia medio S1 IW
LEE_WIN      = 5

CRS_UTM      = "EPSG:32654"   # UTM 54N for Hokkaido
CRS_WGS      = "EPSG:4326"

if args.sar_year == 2018:
    SAR_DATES = "2018-09-15/2018-12-31"  # Post-earthquake (Sept 6)
else:
    SAR_DATES = "2024-06-01/2024-09-30"  # Summer 2024 (retroactive)

S1_COL       = "sentinel-1-rtc"
DEM_COL      = "cop-dem-glo-30"

BASE    = Path("/home/franciscoparrao/proyectos/landslide_dataset")
OUTD    = BASE / "data" / "hokkaido_2018"
CACHED  = OUTD / "cache"
INV_FILE = OUTD / "sanpuku.geojson"
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

CHANNELS = ["VV_dB", "VH_dB", "Angle", "Slope", "Aspect", "DEM",
            "TPI", "TRI", "Curvature", "DistRidge", "DistStream"]
N_CH = len(CHANNELS)

_tf = Transformer.from_crs(CRS_UTM, CRS_WGS, always_xy=True)


# ── Helpers ────────────────────────────────────────────────

def bbox_wgs(bbox_utm):
    x1, y1 = _tf.transform(bbox_utm[0], bbox_utm[1])
    x2, y2 = _tf.transform(bbox_utm[2], bbox_utm[3])
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def lee_filter(img, size=LEE_WIN):
    mu  = uniform_filter(img, size=size)
    sq  = uniform_filter(img ** 2, size=size)
    var = np.clip(sq - mu ** 2, 0, None)
    noise = np.mean(var)
    if noise <= 0:
        return mu
    w = np.clip(var / (var + noise), 0, 1)
    return mu + w * (img - mu)


def read_reprojected(href, bbox_utm, nodata=np.nan):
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


def compute_curvature(dem):
    return (laplace(dem) / (SCALE ** 2)).astype(np.float32)


def compute_dist_to_ridge(dem, win=11):
    local_max = maximum_filter(dem, size=win)
    ridge_mask = (dem >= local_max) & np.isfinite(dem)
    if ridge_mask.sum() == 0 or ridge_mask.all():
        return np.zeros_like(dem, dtype=np.float32)
    return (distance_transform_edt(~ridge_mask) * SCALE).astype(np.float32)


def compute_dist_to_stream(dem, win=15):
    local_min = minimum_filter(dem, size=win)
    stream_mask = (dem <= local_min) & np.isfinite(dem)
    if stream_mask.sum() == 0 or stream_mask.all():
        return np.zeros_like(dem, dtype=np.float32)
    return (distance_transform_edt(~stream_mask) * SCALE).astype(np.float32)


# ── Carga de datos ─────────────────────────────────────────

def load_inventory():
    gdf = gpd.read_file(str(INV_FILE))
    gdf = gdf.to_crs(CRS_UTM)
    print(f"  Inventario: {len(gdf)} polígonos")
    print(f"  Area total slides: {gdf.geometry.area.sum()/1e6:.1f} km²")
    return gdf


def assign_grid(gdf):
    """Asigna cada polígono a celda via su centroide."""
    centroids = gdf.geometry.centroid
    xs = centroids.x.values
    ys = centroids.y.values

    x0 = xs.min() - args.buffer_km * 1000
    y0 = ys.min() - args.buffer_km * 1000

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
            "polygons": grp,
            "n": len(grp),
        }

    # Grid extent
    x1 = xs.max() + args.buffer_km * 1000
    y1 = ys.max() + args.buffer_km * 1000
    n_cols = int(np.ceil((x1 - x0) / PATCH_M))
    n_rows = int(np.ceil((y1 - y0) / PATCH_M))

    print(f"  {len(cells)} celdas con slides")
    print(f"  Grid: {n_rows}×{n_cols} ({n_rows*n_cols} total)")
    print(f"  Extensión: {(x1-x0)/1000:.0f} × {(y1-y0)/1000:.0f} km")
    return cells, x0, y0


# ── SAR y DEM ──────────────────────────────────────────────

def get_s1(catalog, bbox_utm):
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

    vv_f = lee_filter(np.nan_to_num(vv_lin, nan=0))
    vh_f = lee_filter(np.nan_to_num(vh_lin, nan=0))

    with np.errstate(divide="ignore", invalid="ignore"):
        vv_db = 10 * np.log10(np.where(vv_f > 0, vv_f, np.nan))
        vh_db = 10 * np.log10(np.where(vh_f > 0, vh_f, np.nan))

    return vv_db, vh_db


def get_dem(catalog, bbox_utm):
    bw = bbox_wgs(bbox_utm)
    items = list(catalog.search(
        collections=[DEM_COL], bbox=bw, limit=4,
    ).items())
    if not items:
        return None

    signed = planetary_computer.sign(items[0])
    dem = read_reprojected(signed.assets["data"].href, bbox_utm)

    if np.isnan(dem).any() and len(items) > 1:
        for extra in items[1:]:
            s = planetary_computer.sign(extra)
            d2 = read_reprojected(s.assets["data"].href, bbox_utm)
            fill = np.isnan(dem) & ~np.isnan(d2)
            dem[fill] = d2[fill]

    return dem


# ── Construcción de parches ────────────────────────────────

def build_stack(catalog, bbox_utm):
    """11 canales: VV, VH, Angle, Slope, Aspect, DEM, TPI, TRI, Curv, DistRidge, DistStream"""
    sar = get_s1(catalog, bbox_utm)
    if sar is None:
        return None
    vv, vh = sar

    dem = get_dem(catalog, bbox_utm)
    if dem is None:
        return None

    valid = np.isfinite(vv) & np.isfinite(vh) & np.isfinite(dem)
    if valid.mean() < 0.5:
        return None

    dem_clean = np.nan_to_num(dem, nan=0)
    slope, aspect, tpi, tri = topo_derivatives(dem_clean)
    angle = np.full((PATCH_SIZE, PATCH_SIZE), ANGLE_CONST, np.float32)
    curvature = compute_curvature(dem_clean)
    dist_ridge = compute_dist_to_ridge(dem_clean, win=args.ridge_win)
    dist_stream = compute_dist_to_stream(dem_clean, win=args.stream_win)

    return np.stack([
        np.nan_to_num(vv, nan=0).astype(np.float32),
        np.nan_to_num(vh, nan=0).astype(np.float32),
        angle,
        slope.astype(np.float32),
        aspect.astype(np.float32),
        dem_clean.astype(np.float32),
        tpi.astype(np.float32),
        tri.astype(np.float32),
        curvature,
        dist_ridge,
        dist_stream,
    ], axis=0)


def make_label_polygon(polygons_gdf, bbox_utm):
    """Máscara binaria de polígonos reales (no buffers)."""
    tf = from_bounds(*bbox_utm, PATCH_SIZE, PATCH_SIZE)
    from shapely.geometry import box as sbox
    bbox_geom = sbox(*bbox_utm)

    # Clip polygons to bbox
    clipped = polygons_gdf[polygons_gdf.intersects(bbox_geom)]
    if len(clipped) == 0:
        return np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.float32)

    shapes = [(geom, 1) for geom in clipped.geometry if geom is not None]
    if not shapes:
        return np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.float32)

    return rasterize(
        shapes, (PATCH_SIZE, PATCH_SIZE),
        transform=tf, fill=0, dtype=np.float32,
    )


# ── Procesamiento ─────────────────────────────────────────

def process_positives(cells, catalog, inventory_gdf):
    X, Y, fail = [], [], []
    total = len(cells)

    for i, (cid, info) in enumerate(cells.items()):
        cache_f = CACHED / f"pos_{cid}.npz"

        if cache_f.exists():
            d = np.load(cache_f)
            X.append(d["X"]); Y.append(d["Y"])
            print(f"\r  [{i+1}/{total}] {cid} (cache)", end="", flush=True)
            continue

        t0 = time.time()
        print(f"\r  [{i+1}/{total}] {cid} ({info['n']} slides) ...",
              end="", flush=True)

        try:
            stack = build_stack(catalog, info["bbox"])
            if stack is None:
                fail.append((cid, "datos insuficientes"))
                continue

            # Use ALL inventory polygons (not just assigned ones) to catch
            # polygons that straddle patch boundaries
            mask = make_label_polygon(inventory_gdf, info["bbox"])
            mask = mask.reshape(1, PATCH_SIZE, PATCH_SIZE)

            np.savez_compressed(cache_f, X=stack, Y=mask)
            X.append(stack); Y.append(mask)

            dt = time.time() - t0
            print(f" OK {dt:.1f}s (cover={mask.mean():.3f})", end="", flush=True)

        except Exception as e:
            fail.append((cid, str(e)[:80]))

    print(f"\n  Positivos: {len(X)} | Fallidos: {len(fail)}")
    for cid, reason in fail[:5]:
        print(f"    x {cid}: {reason}")
    return X, Y, fail


def get_negative_candidates(cells, x0, y0):
    occupied = set()
    for cid in cells:
        r, c = map(int, cid.split("_"))
        occupied.add((r, c))

    candidates = set()
    for r, c in occupied:
        for dr in range(-args.neg_ring, args.neg_ring + 1):
            for dc in range(-args.neg_ring, args.neg_ring + 1):
                if (dr, dc) == (0, 0):
                    continue
                nr, nc = r + dr, c + dc
                if nr >= 0 and nc >= 0 and (nr, nc) not in occupied:
                    candidates.add((nr, nc))

    result = []
    for r, c in candidates:
        xmin = x0 + c * PATCH_M
        ymin = y0 + r * PATCH_M
        result.append((f"neg_{r}_{c}",
                        (xmin, ymin, xmin + PATCH_M, ymin + PATCH_M)))

    np.random.seed(42)
    np.random.shuffle(result)
    return result


def process_negatives(neg_candidates, n_target, catalog):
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


def export_h5(X_list, Y_list, path, n_pos, n_neg):
    Xa = np.stack(X_list)
    Ya = np.stack(Y_list)
    print(f"  Shape: X={Xa.shape}, Y={Ya.shape}")

    # Stats per channel
    for ch_idx, ch_name in enumerate(CHANNELS):
        ch = Xa[:, ch_idx]
        print(f"  {ch_name:12s}: mean={ch.mean():10.3f}  std={ch.std():10.3f}  "
              f"min={ch.min():10.2f}  max={ch.max():10.2f}")

    with h5py.File(path, "w") as f:
        f.create_dataset("X", data=Xa, dtype="float32",
                         compression="gzip", chunks=(1, N_CH, 128, 128))
        f.create_dataset("Y", data=Ya, dtype="float32",
                         compression="gzip", chunks=(1, 1, 128, 128))
        f.attrs["channels"] = json.dumps(CHANNELS)
        f.attrs["n_channels"] = N_CH
        f.attrs["patch_size"]      = PATCH_SIZE
        f.attrs["scale_m"]         = SCALE
        f.attrs["sar_source"]      = f"Sentinel-1 RTC {SAR_DATES}"
        f.attrs["dem_source"]      = "Copernicus GLO-30"
        f.attrs["inventory"]       = f"Hokkaido 2018 Iburi (6116 polygons, Kita/GitHub)"
        f.attrs["earthquake"]      = "2018-09-06 Mw 6.6 Hokkaido Eastern Iburi"

    mb = os.path.getsize(path) / 1024 / 1024
    print(f"  Guardado: {path.name} ({mb:.1f} MB)")


# ── Test de acceso ────────────────────────────────────────

def test_access(catalog, sample_bbox_utm):
    print("  Verificando acceso a Planetary Computer...")
    bw = bbox_wgs(sample_bbox_utm)

    items = list(catalog.search(
        collections=[S1_COL], bbox=bw, datetime=SAR_DATES, limit=1,
    ).items())
    if not items:
        print(f"  x Sin cobertura S1 para SAR_DATES={SAR_DATES}")
        return False
    item = planetary_computer.sign(items[0])
    print(f"  + S1 RTC: {item.id} ({item.datetime.date()})")

    items_d = list(catalog.search(
        collections=[DEM_COL], bbox=bw, limit=1,
    ).items())
    if not items_d:
        print("  x Sin cobertura DEM")
        return False
    d = planetary_computer.sign(items_d[0])
    print(f"  + DEM: {items_d[0].id}")

    t0 = time.time()
    vv = read_reprojected(item.assets["vv"].href, sample_bbox_utm)
    dem = read_reprojected(d.assets["data"].href, sample_bbox_utm)
    dt = time.time() - t0
    print(f"  + Test download OK ({dt:.1f}s)")
    print(f"    VV: {np.nanmin(vv):.4f} – {np.nanmax(vv):.4f}  "
          f"valid={np.isfinite(vv).mean():.0%}")
    print(f"    DEM: {np.nanmin(dem):.0f} – {np.nanmax(dem):.0f} m  "
          f"valid={np.isfinite(dem).mean():.0%}")
    return True


# ── Main ──────────────────────────────────────────────────

def main():
    t_start = time.time()
    h5_name = f"hokkaido_2018_dataset_sar{args.sar_year}.h5"
    H5OUT = OUTD / h5_name

    print("=" * 60)
    print("DATASET HOKKAIDO 2018 — DESLIZAMIENTOS SÍSMICOS")
    print(f"  SAR: {SAR_DATES}")
    print(f"  Buffer: {args.buffer_km} km")
    print(f"  Canales: {N_CH} ({', '.join(CHANNELS)})")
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
        print("\nx No se pudo acceder a los datos. Abortando.")
        sys.exit(1)

    # 4. Positivos
    print(f"\n[4/6] Procesando {len(cells)} parches positivos...")
    Xp, Yp, fail = process_positives(cells, catalog, gdf)

    if not Xp:
        print("\nx No se generaron parches positivos. Abortando.")
        sys.exit(1)

    # Label coverage stats
    coverages = [y.mean() for y in Yp]
    print(f"  Label coverage: mean={np.mean(coverages):.4f}, "
          f"max={np.max(coverages):.4f}, "
          f"median={np.median(coverages):.4f}")

    # 5. Negativos
    n_neg = int(len(Xp) * args.neg_ratio)
    print(f"\n[5/6] Generando ~{n_neg} parches negativos...")
    neg_cands = get_negative_candidates(cells, x0, y0)
    print(f"  Candidatos disponibles: {len(neg_cands)}")
    Xn, Yn = process_negatives(neg_cands, n_neg, catalog)

    # 6. Exportar
    print(f"\n[6/6] Exportando H5...")
    export_h5(Xp + Xn, Yp + Yn, H5OUT, len(Xp), len(Xn))

    # Metadatos
    elapsed = time.time() - t_start
    meta = {
        "earthquake": "2018-09-06 Mw 6.6 Hokkaido Eastern Iburi",
        "inventory_source": "GitHub koukita/2018_09_06_atumatyou (Kita, 2018)",
        "n_inventory_polygons": len(gdf),
        "n_positive": len(Xp),
        "n_negative": len(Xn),
        "n_total": len(Xp) + len(Xn),
        "n_failed": len(fail),
        "n_channels": N_CH,
        "channels": CHANNELS,
        "elapsed_minutes": round(elapsed / 60, 1),
        "failed_cells": [(c, r) for c, r in fail[:30]],
        "config": {
            "patch_size": PATCH_SIZE,
            "scale_m": SCALE,
            "sar_dates": SAR_DATES,
            "sar_year": args.sar_year,
            "buffer_km": args.buffer_km,
            "neg_ratio": args.neg_ratio,
            "neg_ring_cells": args.neg_ring,
            "angle_constant_deg": ANGLE_CONST,
            "lee_filter_win": LEE_WIN,
            "ridge_win_px": args.ridge_win,
            "stream_win_px": args.stream_win,
            "crs": CRS_UTM,
        },
        "label_stats": {
            "mean_coverage": float(np.mean(coverages)),
            "median_coverage": float(np.median(coverages)),
            "max_coverage": float(np.max(coverages)),
        },
    }
    meta_path = OUTD / f"dataset_metadata_sar{args.sar_year}.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"RESUMEN")
    print(f"  Positivos:  {len(Xp)}")
    print(f"  Negativos:  {len(Xn)}")
    print(f"  Total:      {len(Xp) + len(Xn)}")
    print(f"  Fallidos:   {len(fail)}")
    print(f"  Canales:    {N_CH}")
    print(f"  SAR:        {SAR_DATES}")
    print(f"  Tiempo:     {elapsed/60:.1f} min")
    print(f"  Archivo:    {H5OUT}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
