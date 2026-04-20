#!/usr/bin/env python3
"""
download_pga_shakemap.py

Descarga ShakeMap PGA del terremoto Maule 2010 (USGS), crea GeoTIFF WGS84,
y extrae estadísticas PGA por parche sampleando directamente en WGS84.

NO reproyecta a UTM (el ShakeMap es ~1 km, reproyectar a 30m infla RAM sin
agregar información). En su lugar, convierte cada bbox UTM a WGS84 con pyproj
y lee la ventana correspondiente del raster PGA.

Pipeline:
  1. Descarga grid.xml del USGS ShakeMap (evento Maule 2010)
  2. Parsea XML → extrae grid PGA (%g)
  3. Crea GeoTIFF WGS84
  4. Extrae stats PGA por parche (UTM → WGS84 → window read)

Requiere: rasterio, geopandas, pyproj, numpy, requests
Ejecutar LOCAL (no worker).

Uso:
  python3 download_pga_shakemap.py
"""

import os, sys, json, time, warnings
import numpy as np
import requests
import xml.etree.ElementTree as ET
from pathlib import Path

import rasterio
from rasterio.transform import from_origin
from pyproj import Transformer
import geopandas as gpd
import pandas as pd

warnings.filterwarnings("ignore")

# ── Configuración ──────────────────────────────────────────────
PATCH_SIZE  = 128
SCALE       = 30           # m/px
PATCH_M     = PATCH_SIZE * SCALE   # 3840 m
CRS_UTM     = "EPSG:32719"
CRS_WGS     = "EPSG:4326"

BASE    = Path("/home/franciscoparrao/proyectos/landslide_dataset")
OUTD    = BASE / "data" / "maule_training_dataset"
CACHED  = OUTD / "cache"
INV_DIR = (BASE / "landslide_earthquake_2010" /
           "Comprehensive earthquake-induced landslide inventory dataset"
           " of the 2010 Chile megathrust earthquake")

EVENT_ID = "official20100227063411530_30"
USGS_DETAIL_URL = f"https://earthquake.usgs.gov/fdsnws/event/1/query?eventid={EVENT_ID}&format=geojson"

# Transformer UTM 19S → WGS84 (reutilizable)
_utm_to_wgs = Transformer.from_crs(CRS_UTM, CRS_WGS, always_xy=True)


# ── Helpers ────────────────────────────────────────────────────

def get_grid_origin():
    """Recalcula x0, y0 del grid desde el inventario (misma lógica que build_maule_dataset.py)."""
    shps = sorted(INV_DIR.glob("*.shp"))
    gdfs = [gpd.read_file(s).to_crs(CRS_UTM) for s in shps]
    gdf  = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True), crs=CRS_UTM)
    xs = gdf.geometry.x.values
    ys = gdf.geometry.y.values
    x0 = xs.min() - PATCH_M
    y0 = ys.min() - PATCH_M
    print(f"  Inventario: {len(gdf)} puntos")
    print(f"  Grid origin: x0={x0:.0f}, y0={y0:.0f}")
    return x0, y0


def parse_cache_filename(fname):
    """pos_113_77.npz → ('pos', 113, 77)"""
    stem = Path(fname).stem
    parts = stem.split("_")
    return parts[0], int(parts[1]), int(parts[2])


# ── Step 1: Descargar grid.xml ────────────────────────────────

def download_shakemap_grid():
    """Descarga grid.xml del USGS ShakeMap para Maule 2010."""
    grid_path = OUTD / "shakemap_grid.xml"

    if grid_path.exists():
        print(f"  grid.xml ya existe: {grid_path} ({grid_path.stat().st_size / 1e6:.1f} MB)")
        return grid_path

    # 1. Obtener detalle del evento para encontrar URL del shakemap
    print("  Consultando USGS event API...")
    resp = requests.get(USGS_DETAIL_URL, timeout=30)
    resp.raise_for_status()
    event = resp.json()

    products = event["properties"]["products"]
    if "shakemap" not in products:
        print("  ERROR: No se encontró shakemap para este evento")
        sys.exit(1)

    shakemap = products["shakemap"][0]
    contents = shakemap["contents"]

    # Buscar grid.xml en los contenidos del shakemap
    grid_url = None
    for key, val in contents.items():
        if key.endswith("grid.xml"):
            grid_url = val["url"]
            break

    if grid_url is None:
        # Fallback: construir URL directamente
        code = shakemap["code"]
        source = shakemap["source"]
        update_time = shakemap["updateTime"]
        grid_url = (f"https://earthquake.usgs.gov/product/shakemap/"
                    f"{code}/{source}/{update_time}/download/grid.xml")
        print(f"  Intentando URL construida: {grid_url}")

    print(f"  Descargando: {grid_url}")
    t0 = time.time()
    resp = requests.get(grid_url, timeout=120)
    resp.raise_for_status()
    dt = time.time() - t0

    with open(grid_path, "wb") as f:
        f.write(resp.content)

    print(f"  Descargado: {len(resp.content) / 1e6:.1f} MB en {dt:.1f}s")
    return grid_path


# ── Step 2: Parsear grid.xml ─────────────────────────────────

def parse_grid_xml(grid_path):
    """Parsea grid.xml → extrae PGA como array 2D + metadata del grid.

    Usa iterparse para no cargar todo el DOM en memoria.
    Solo retiene grid_specification attrs y el texto de grid_data.
    """
    print(f"  Parseando {grid_path.name}...")

    grid_info = {}
    pga_idx = None
    grid_text = None

    # iterparse: consume eventos sin retener todo el árbol
    for event, elem in ET.iterparse(grid_path, events=("end",)):
        tag = elem.tag
        # Quitar namespace
        if "}" in tag:
            tag = tag.split("}")[1]

        if tag == "grid_specification":
            grid_info = {
                "lon_min":     float(elem.get("lon_min")),
                "lon_max":     float(elem.get("lon_max")),
                "lat_min":     float(elem.get("lat_min")),
                "lat_max":     float(elem.get("lat_max")),
                "nlon":        int(elem.get("nlon")),
                "nlat":        int(elem.get("nlat")),
                "lon_spacing": float(elem.get("nominal_lon_spacing")),
                "lat_spacing": float(elem.get("nominal_lat_spacing")),
            }
            elem.clear()

        elif tag == "grid_field":
            name = elem.get("name")
            idx = int(elem.get("index")) - 1  # 0-based
            if name == "PGA":
                pga_idx = idx
                print(f"  PGA column: index {idx} (units: {elem.get('units', '?')})")
            elem.clear()

        elif tag == "grid_data":
            grid_text = elem.text
            elem.clear()

    if pga_idx is None:
        print("  ERROR: No se encontró columna PGA")
        sys.exit(1)

    nlon = grid_info["nlon"]
    nlat = grid_info["nlat"]
    print(f"  Grid: {nlon}x{nlat}, lon=[{grid_info['lon_min']},{grid_info['lon_max']}], "
          f"lat=[{grid_info['lat_min']},{grid_info['lat_max']}]")
    print(f"  Spacing: {grid_info['lon_spacing']}° x {grid_info['lat_spacing']}°")

    # Parsear solo la columna PGA (no todas las columnas)
    lines = grid_text.strip().split("\n")
    print(f"  Lineas de datos: {len(lines)}")

    pga = np.empty(len(lines), dtype=np.float32)
    for i, line in enumerate(lines):
        parts = line.split()
        pga[i] = float(parts[pga_idx])

    # Liberar texto crudo
    del grid_text, lines

    pga_grid = pga.reshape(nlat, nlon)
    print(f"  PGA range: {pga.min():.4f} - {pga.max():.4f} %g")
    print(f"  PGA grid shape: {pga_grid.shape}")
    print(f"  RAM PGA grid: {pga_grid.nbytes / 1e6:.1f} MB")

    return pga_grid, grid_info


# ── Step 3: Crear GeoTIFF WGS84 ──────────────────────────────

def create_geotiff_wgs84(pga_grid, grid_info, out_path):
    """Crea GeoTIFF WGS84 desde el grid PGA."""
    nlat = grid_info["nlat"]
    nlon = grid_info["nlon"]

    # Transform: origin is top-left (lon_min, lat_max)
    transform = from_origin(
        grid_info["lon_min"],
        grid_info["lat_max"],
        grid_info["lon_spacing"],
        grid_info["lat_spacing"],
    )

    with rasterio.open(
        out_path, "w",
        driver="GTiff",
        height=nlat, width=nlon,
        count=1, dtype="float32",
        crs=CRS_WGS,
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(pga_grid.astype(np.float32), 1)

    print(f"  GeoTIFF WGS84: {out_path}")
    print(f"    Shape: {nlat}x{nlon}, Transform: {transform}")
    return out_path


# ── Step 4: Extraer PGA por parche (directo desde WGS84) ─────

def extract_pga_stats(wgs_path, x0, y0, cache_dir):
    """Extrae estadísticas PGA por parche.

    Convierte cada bbox UTM a WGS84 y lee ventana del raster PGA.
    El ShakeMap es ~1 km, así que cada parche de 3.84 km contiene ~4x4 píxeles PGA.
    """
    cache_files = sorted(Path(cache_dir).glob("*.npz"))
    n = len(cache_files)
    print(f"  Parches en cache: {n}")

    stats = {
        "pga_mean": np.full(n, np.nan, dtype=np.float32),
        "pga_max":  np.full(n, np.nan, dtype=np.float32),
        "pga_std":  np.full(n, np.nan, dtype=np.float32),
        "pga_p25":  np.full(n, np.nan, dtype=np.float32),
        "pga_p50":  np.full(n, np.nan, dtype=np.float32),
        "pga_p75":  np.full(n, np.nan, dtype=np.float32),
    }
    filenames = []
    n_valid = 0
    n_empty = 0

    with rasterio.open(wgs_path) as src:
        nodata = src.nodata if src.nodata is not None else -9999.0

        for i, cf in enumerate(cache_files):
            kind, row, col = parse_cache_filename(cf.name)
            filenames.append(cf.name)

            # Bbox del parche en UTM
            xmin_utm = x0 + col * PATCH_M
            ymin_utm = y0 + row * PATCH_M
            xmax_utm = xmin_utm + PATCH_M
            ymax_utm = ymin_utm + PATCH_M

            # Convertir esquinas UTM → WGS84
            lon1, lat1 = _utm_to_wgs.transform(xmin_utm, ymin_utm)
            lon2, lat2 = _utm_to_wgs.transform(xmax_utm, ymax_utm)
            lon_min = min(lon1, lon2)
            lon_max = max(lon1, lon2)
            lat_min = min(lat1, lat2)
            lat_max = max(lat1, lat2)

            try:
                window = rasterio.windows.from_bounds(
                    lon_min, lat_min, lon_max, lat_max,
                    transform=src.transform,
                )
                # Clip to raster extent
                window = window.intersection(
                    rasterio.windows.Window(0, 0, src.width, src.height)
                )

                if window.width < 1 or window.height < 1:
                    n_empty += 1
                    continue

                patch = src.read(1, window=window)
                valid = patch[(patch != nodata) & np.isfinite(patch)]

                if len(valid) == 0:
                    n_empty += 1
                    continue

                stats["pga_mean"][i] = valid.mean()
                stats["pga_max"][i]  = valid.max()
                stats["pga_std"][i]  = valid.std() if len(valid) > 1 else 0.0
                stats["pga_p25"][i]  = np.percentile(valid, 25)
                stats["pga_p50"][i]  = np.percentile(valid, 50)
                stats["pga_p75"][i]  = np.percentile(valid, 75)
                n_valid += 1

            except Exception as e:
                n_empty += 1
                if n_empty <= 5:
                    print(f"\n    Warning: {cf.name}: {e}")

            if (i + 1) % 200 == 0 or (i + 1) == n:
                print(f"\r  [{i+1}/{n}] valid={n_valid}, empty={n_empty}",
                      end="", flush=True)

    print()
    print(f"  Estadísticas extraídas: {n_valid} valid, {n_empty} sin cobertura PGA")

    # Rellenar parches sin PGA con mediana global
    valid_mask = np.isfinite(stats["pga_mean"])
    if n_empty > 0 and n_valid > 0:
        global_median = float(np.nanmedian(stats["pga_mean"]))
        print(f"  Rellenando {n_empty} parches sin PGA con mediana: {global_median:.4f}")
        stats["pga_mean"][~valid_mask] = global_median
        stats["pga_max"][~valid_mask]  = global_median
        stats["pga_std"][~valid_mask]  = 0.0
        stats["pga_p25"][~valid_mask]  = global_median
        stats["pga_p50"][~valid_mask]  = global_median
        stats["pga_p75"][~valid_mask]  = global_median

    return stats, filenames


# ── Main ──────────────────────────────────────────────────────

def main():
    t0 = time.time()
    print("=" * 60)
    print("DOWNLOAD PGA SHAKEMAP — MAULE 2010")
    print("=" * 60)

    OUTD.mkdir(parents=True, exist_ok=True)

    # 1. Descargar grid.xml
    print("\n[1/4] Descargando ShakeMap grid.xml...")
    grid_path = download_shakemap_grid()

    # 2. Parsear PGA
    print("\n[2/4] Parseando grid PGA...")
    pga_grid, grid_info = parse_grid_xml(grid_path)

    # 3. GeoTIFF WGS84
    print("\n[3/4] Creando GeoTIFF WGS84...")
    wgs_path = OUTD / "pga_shakemap_wgs84.tif"
    create_geotiff_wgs84(pga_grid, grid_info, wgs_path)

    # Liberar grid de RAM
    del pga_grid

    # 4. Extraer stats por parche (directo desde WGS84)
    print("\n[4/4] Extrayendo PGA por parche...")
    x0, y0 = get_grid_origin()
    stats, filenames = extract_pga_stats(wgs_path, x0, y0, CACHED)

    # Guardar
    out_npz = OUTD / "pga_patch_stats.npz"
    np.savez(out_npz,
             pga_mean=stats["pga_mean"],
             pga_max=stats["pga_max"],
             pga_std=stats["pga_std"],
             pga_p25=stats["pga_p25"],
             pga_p50=stats["pga_p50"],
             pga_p75=stats["pga_p75"],
             filenames=np.array(filenames))

    # Resumen
    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print("RESUMEN")
    print(f"  PGA GeoTIFF WGS84: {wgs_path}")
    print(f"  PGA Stats:         {out_npz}")
    print(f"  Parches:           {len(filenames)}")
    print(f"  PGA mean range:    {np.nanmin(stats['pga_mean']):.4f} - "
          f"{np.nanmax(stats['pga_mean']):.4f} %g")
    print(f"  PGA max range:     {np.nanmin(stats['pga_max']):.4f} - "
          f"{np.nanmax(stats['pga_max']):.4f} %g")
    print(f"  Tiempo:            {elapsed:.1f}s")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
