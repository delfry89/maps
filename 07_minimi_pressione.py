import gzip
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
import warnings
import xml.etree.ElementTree as ET

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import eccodes
from herbie import Herbie
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from scipy.spatial import cKDTree
import xarray as xr

xr.set_options(use_new_combine_kwarg_defaults=True)
warnings.filterwarnings('ignore')

# =========================================================
# 1. CONFIGURAZIONE PARAMETRI E PESI
# =========================================================
PESI = {'ECMWF': 0.50, 'GFS': 0.25, 'ICON': 0.25}

# Dominio leggermente più ampio dell'Italia per non tagliare i cicloni sul Golfo del Leone o sull'Adriatico
lon_min, lon_max = -2.0, 24.0
lat_min, lat_max = 33.0, 51.0

grid_lon = np.linspace(lon_min, lon_max, 360)
grid_lat = np.linspace(lat_min, lat_max, 280)
TARGET_SHAPE = (len(grid_lat), len(grid_lon))

# Step di 3 ore tra 00 e 72 ore (allineati alla dashboard HTML)
scadenze = [
    {'fxx': h, 'filename': f'mappa_minimi_pressione_{h:03d}h.png', 'label': f'+{h:02d}h'}
    for h in range(0, 73, 3)
]

run_date_dt = pd.Timestamp.now(tz='UTC').floor('D')
run_date = run_date_dt.strftime('%Y-%m-%d 00:00')

BASE_ICON_PMSL_V1_URLS = [
    "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/PMSL/r",
    "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/MSL/r",
]
DWD_GRIDS_XML_URLS = [
    "https://icon-downloads.mpimet.mpg.de/dwd_grids.xml",
    "http://icon-downloads.mpimet.mpg.de/dwd_grids.xml",
]

ICON_GRID_DIR = os.environ.get("ICON_EU_GRID_DIR", ".cache")
ICON_GRID_PATH_OVERRIDE = os.environ.get("ICON_EU_GRID_PATH", "").strip()
ICON_GRID_URL_OVERRIDE = os.environ.get("ICON_EU_GRID_URL", "").strip()
_ICON_GRID_MEM = {}

MODEL_COLORS = {
    'ECMWF': '#0057b8',
    'GFS': '#e67e22',
    'ICON': '#16a34a',
}


# =========================================================
# FUNZIONI DI UTILITÀ
# =========================================================
def _norm_uuid(u):
    return re.sub(r'[^0-9a-fA-F]', '', (u or '')).lower()


def get_pressure_var(ds):
    candidates = ['msl', 'prmsl', 'pmsl', 'mslet', 'MSL', 'PRMSL', 'PMSL', 'unknown']
    if isinstance(ds, list):
        for sub in ds:
            if sub is None or not hasattr(sub, 'data_vars'):
                continue
            for v in candidates:
                if v in sub.data_vars:
                    return sub[v]
        for sub in ds:
            if sub is not None and hasattr(sub, 'data_vars') and len(sub.data_vars) > 0:
                return sub[list(sub.data_vars.keys())[0]]
        raise ValueError("Lista Dataset cfgrib vuota.")
    for v in candidates:
        if v in ds.data_vars:
            return ds[v]
    return ds[list(ds.data_vars.keys())[0]]


def standardize_coords(da):
    rename_dict = {}
    for col in da.coords:
        if col in ['lon', 'long', 'x', 'gridlon']:
            rename_dict[col] = 'longitude'
        elif col in ['lat', 'y', 'gridlat']:
            rename_dict[col] = 'latitude'
    if rename_dict:
        da = da.rename(rename_dict)
    if 'longitude' in da.coords and da['longitude'].ndim == 1 and (da['longitude'].values > 180).any():
        da = da.assign_coords(longitude=(((da['longitude'] + 180) % 360) - 180)).sortby('longitude')
    if 'latitude' in da.coords and da['latitude'].ndim == 1:
        da = da.sortby('latitude')
    return da


def reduce_extra_dims(da):
    for dim in list(da.dims):
        if dim not in ('latitude', 'longitude'):
            da = da.isel({dim: -1})
    return da


def to_hpa(arr):
    arr = np.asarray(arr, dtype=float)
    if np.nanmedian(arr) > 2000.0:
        arr = arr / 100.0
    return arr


def fetch_herbie_with_fallback(model, product, fxx, searches, fallback_hours=(0, 6, 12, 24)):
    last_err = None
    for hours_back in fallback_hours:
        dt = run_date_dt - pd.Timedelta(hours=hours_back)
        run_str = dt.strftime('%Y-%m-%d %H:00')
        for search in searches:
            try:
                H = Herbie(date=run_str, fxx=fxx, model=model, product=product)
                if getattr(H, 'grib', None) is None:
                    raise RuntimeError("GRIB non trovato")
                ds = H.xarray(search)
                return ds, run_str, hours_back
            except Exception as e:
                last_err = e
    raise RuntimeError(f"Nessun run per {model}/{product} (+{fxx}h): {last_err}")


def _download_bytes_with_fallbacks(urls, timeout=30):
    last_err = None
    headers = {"User-Agent": "Mozilla/5.0 (GitHubActions; ICON-MSL-Fetcher)"}
    for url in urls:
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as e:
            last_err = e
            if shutil.which("curl"):
                try:
                    res = subprocess.run(
                        ["curl", "-fsSL", "--max-time", str(timeout), "-A", headers["User-Agent"], url],
                        capture_output=True,
                        check=True,
                    )
                    return res.stdout
                except Exception as ce:
                    last_err = ce
    raise RuntimeError(f"Download fallito ({last_err})")


def _download_file_with_fallbacks(url, dst_path, timeout=60):
    candidates = [url]
    if url.startswith("https://"):
        candidates.append("http://" + url[len("https://"):])
    last_err = None
    headers = {"User-Agent": "Mozilla/5.0 (GitHubActions; ICON-MSL-Fetcher)"}
    for cand in candidates:
        req = urllib.request.Request(cand, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(dst_path, "wb") as out:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out.write(chunk)
            return
        except Exception as e:
            last_err = e
            if shutil.which("curl"):
                try:
                    subprocess.run(
                        ["curl", "-fsSL", "--max-time", str(timeout), "-A", headers["User-Agent"], "-o", dst_path, cand],
                        check=True,
                    )
                    return
                except Exception as ce:
                    last_err = ce
    raise RuntimeError(f"Download fallito ({last_err})")


def _decompress_if_needed(src_path, dst_path):
    with open(src_path, "rb") as f:
        magic = f.read(4)
    if magic.startswith(b"BZh"):
        import bz2
        with bz2.open(src_path, "rb") as f_in, open(dst_path, "wb") as f_out:
            f_out.write(f_in.read())
    elif magic.startswith(b"\x1f\x8b"):
        with gzip.open(src_path, "rb") as f_in, open(dst_path, "wb") as f_out:
            f_out.write(f_in.read())
    else:
        os.replace(src_path, dst_path)


def resolve_icon_v1_run_dir(base_url, dt_utc):
    candidates = [
        dt_utc.strftime('%Y-%m-%dT%H%%3A00'),
        dt_utc.strftime('%Y-%m-%dT%H:00'),
    ]
    for cand in candidates:
        try:
            req = urllib.request.Request(f"{base_url}/{cand}/s/", method='HEAD')
            with urllib.request.urlopen(req, timeout=15):
                return cand
        except Exception:
            continue
    html = _download_bytes_with_fallbacks([f"{base_url}/"], timeout=20).decode('utf-8', errors='ignore')
    dirs = sorted(set(re.findall(r'href="([^"/]+/)"', html)))
    dirs = [d.rstrip('/') for d in dirs if d.startswith('20')]
    if not dirs:
        raise RuntimeError(f"Nessuna cartella run trovata in {base_url}")
    return dirs[-1]


def find_icon_v1_file_url(base_url, run_dir, fxx):
    step_token = f"PT{fxx:03d}H"
    s_url = f"{base_url}/{run_dir}/s/"
    html = _download_bytes_with_fallbacks([s_url], timeout=20).decode('utf-8', errors='ignore')
    files = sorted(set(re.findall(r'href="([^"]+\.grib2(?:\.(?:bz2|gz))?)"', html)))
    matches = [f for f in files if step_token in f]
    if not matches:
        raise FileNotFoundError(f"Nessun file GRIB2 per {step_token} in {s_url}")
    return s_url + matches[0]


def inspect_icon_grib_meta_and_values(grib_path):
    uuid_val = ""
    grid_used = None
    with open(grib_path, "rb") as f:
        msgid = eccodes.codes_grib_new_from_file(f)
        if msgid is None:
            raise ValueError("Messaggio GRIB2 ICON vuoto.")
        try:
            for key in ("uuidOfHGrid", "gridDescriptionSectionUuid"):
                try:
                    u = str(eccodes.codes_get_string(msgid, key)).strip()
                    if u and u.lower() != "unknown":
                        uuid_val = u.lower()
                        break
                except Exception:
                    continue
            try:
                grid_used = int(eccodes.codes_get(msgid, "numberOfGridUsed"))
            except Exception:
                grid_used = None
            values = np.asarray(eccodes.codes_get_values(msgid), dtype=float).ravel()
        finally:
            eccodes.codes_release(msgid)
    return uuid_val, grid_used, values


def discover_icon_grid_url_from_xml(uuid_val="", grid_used=None):
    xml_bytes = _download_bytes_with_fallbacks(DWD_GRIDS_XML_URLS, timeout=20)
    root = ET.fromstring(xml_bytes)
    norm_target = _norm_uuid(uuid_val)
    candidates = []
    for elem in root.iter():
        blob = " ".join([elem.text or ""] + [f"{k}={v}" for k, v in elem.attrib.items()])
        urls = re.findall(r'https?://\S+\.nc(?:\.(?:bz2|gz))?', blob)
        if not urls and elem.text:
            m = re.search(r'(\S+\.nc(?:\.(?:bz2|gz))?)', elem.text.strip())
            if m:
                raw = m.group(1)
                urls = [raw if raw.startswith("http") else f"https://icon-downloads.mpimet.mpg.de/{raw.lstrip('/')}"]
        if not urls:
            continue
        score = 0
        blob_low = blob.lower()
        if norm_target and norm_target in _norm_uuid(blob_low):
            score += 100
        if grid_used is not None and re.search(rf'\b{int(grid_used)}\b', blob_low):
            score += 20
        if "eu" in blob_low or "europe" in blob_low:
            score += 10
        for u in urls:
            candidates.append((score, u))
    if not candidates:
        raise RuntimeError("Nessun URL di griglia .nc trovato in dwd_grids.xml.")
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def ensure_icon_grid_nc(uuid_val="", grid_used=None):
    os.makedirs(ICON_GRID_DIR, exist_ok=True)
    suffix = _norm_uuid(uuid_val)[:12] or (str(grid_used) if grid_used is not None else "default")
    target_nc = ICON_GRID_PATH_OVERRIDE or os.path.join(ICON_GRID_DIR, f"icon_eu_grid_{suffix}.nc")
    if os.path.exists(target_nc):
        return target_nc
    grid_url = ICON_GRID_URL_OVERRIDE or discover_icon_grid_url_from_xml(uuid_val=uuid_val, grid_used=grid_used)
    tmp_dl = os.path.join(tempfile.gettempdir(), f"icon_msl_grid_dl_{suffix}")
    tmp_nc = target_nc + ".tmp"
    try:
        _download_file_with_fallbacks(grid_url, tmp_dl, timeout=90)
        _decompress_if_needed(tmp_dl, tmp_nc)
        os.replace(tmp_nc, target_nc)
        return target_nc
    finally:
        for p in (tmp_dl, tmp_nc):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def load_icon_grid_coords(uuid_val="", grid_used=None):
    cache_key = _norm_uuid(uuid_val) or str(grid_used) or "default"
    if cache_key in _ICON_GRID_MEM:
        return _ICON_GRID_MEM[cache_key]
    pad = 0.8
    cache_npz = os.path.join(tempfile.gettempdir(), f"icon_eu_msl_grid_{cache_key[:12]}.npz")
    if os.path.exists(cache_npz):
        cached = np.load(cache_npz)
        res = (int(cached["total_cells"]), cached["mask_idx"], cached["sub_lons"], cached["sub_lats"])
        _ICON_GRID_MEM[cache_key] = res
        return res
    nc_path = ensure_icon_grid_nc(uuid_val=uuid_val, grid_used=grid_used)
    with xr.open_dataset(nc_path) as ds_grid:
        lon_name = next((k for k in ("clon", "lon", "longitude") if k in ds_grid.variables), None)
        lat_name = next((k for k in ("clat", "lat", "latitude") if k in ds_grid.variables), None)
        all_lons = (((np.degrees(np.asarray(ds_grid[lon_name].values, dtype=float)) + 180.0) % 360.0) - 180.0).ravel()
        all_lats = np.degrees(np.asarray(ds_grid[lat_name].values, dtype=float)).ravel()
    total_cells = int(all_lons.shape[0])
    mask = (
        (all_lons >= lon_min - pad) & (all_lons <= lon_max + pad) &
        (all_lats >= lat_min - pad) & (all_lats <= lat_max + pad) &
        np.isfinite(all_lons) & np.isfinite(all_lats)
    )
    mask_idx = np.flatnonzero(mask)
    sub_lons, sub_lats = all_lons[mask_idx], all_lats[mask_idx]
    np.savez_compressed(
        cache_npz,
        total_cells=np.array(total_cells, dtype=np.int64),
        mask_idx=mask_idx,
        sub_lons=sub_lons,
        sub_lats=sub_lats,
    )
    res = (total_cells, mask_idx, sub_lons, sub_lats)
    _ICON_GRID_MEM[cache_key] = res
    return res


def remap_icon_msl_to_grid_hpa(grib_path):
    uuid_val, grid_used, values = inspect_icon_grib_meta_and_values(grib_path)
    total_cells, mask_idx, sub_lons, sub_lats = load_icon_grid_coords(uuid_val=uuid_val, grid_used=grid_used)
    if values.shape[0] == mask_idx.shape[0]:
        sub_vals = to_hpa(values)
    elif values.shape[0] == total_cells:
        sub_vals = to_hpa(values[mask_idx])
    else:
        raise ValueError(f"Lunghezza ICON ({values.shape[0]}) incompatibile con griglia ({total_cells}).")
    valid = np.isfinite(sub_lons) & np.isfinite(sub_lats) & np.isfinite(sub_vals)
    lon_2d, lat_2d = np.meshgrid(grid_lon, grid_lat)
    tree = cKDTree(np.column_stack([sub_lons[valid], sub_lats[valid]]))
    dists, idxs = tree.query(np.column_stack([lon_2d.ravel(), lat_2d.ravel()]), k=min(4, int(valid.sum())))
    vals_valid = sub_vals[valid]
    if dists.ndim == 1:
        grid_vals = vals_valid[idxs]
    else:
        weights = 1.0 / np.maximum(dists, 1e-9) ** 2
        weights /= np.sum(weights, axis=1, keepdims=True)
        grid_vals = np.sum(weights * vals_valid[idxs], axis=1)
    return grid_vals.reshape(TARGET_SHAPE)


# =========================================================
# 2. FETCH MULTI-MODEL PRESSIONE AL SUOLO (hPa)
# =========================================================
def fetch_msl_models(fxx):
    fields = {}

    try:
        ds_ecm, _, _ = fetch_herbie_with_fallback('ifs', 'oper', fxx, ['msl', 'MSL'])
        da_ecm = reduce_extra_dims(standardize_coords(get_pressure_var(ds_ecm)))
        interp_ecm = da_ecm.interp(longitude=grid_lon, latitude=grid_lat, method='linear')
        fields['ECMWF'] = to_hpa(interp_ecm.values)
        print(f"  ✅ ECMWF MSL (+{fxx}h)")
    except Exception as e:
        print(f"  ⚠️ Errore ECMWF MSL (+{fxx}h): {e}")

    try:
        ds_gfs, _, _ = fetch_herbie_with_fallback('gfs', 'pgrb2.0p25', fxx, ['PRMSL', 'mslet'])
        da_gfs = reduce_extra_dims(standardize_coords(get_pressure_var(ds_gfs)))
        interp_gfs = da_gfs.interp(longitude=grid_lon, latitude=grid_lat, method='linear')
        fields['GFS'] = to_hpa(interp_gfs.values)
        print(f"  ✅ GFS PRMSL (+{fxx}h)")
    except Exception as e:
        print(f"  ⚠️ Errore GFS PRMSL (+{fxx}h): {e}")

    tmp_dl = os.path.join(tempfile.gettempdir(), f"icon_msl_{fxx}h.dl")
    tmp_grib = os.path.join(tempfile.gettempdir(), f"icon_msl_{fxx}h.grib2")
    loaded = False
    last_err = None
    for base_url in BASE_ICON_PMSL_V1_URLS:
        try:
            run_dir = resolve_icon_v1_run_dir(base_url, run_date_dt)
            url = find_icon_v1_file_url(base_url, run_dir, fxx)
            _download_file_with_fallbacks(url, tmp_dl, timeout=60)
            _decompress_if_needed(tmp_dl, tmp_grib)
            fields['ICON'] = remap_icon_msl_to_grid_hpa(tmp_grib)
            loaded = True
            print(f"  ✅ ICON PMSL (+{fxx}h) via DWD v1 ({run_dir})")
            break
        except Exception as e:
            last_err = e
        finally:
            for p in (tmp_dl, tmp_grib):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
    if not loaded:
        print(f"  ⚠️ Errore ICON PMSL (+{fxx}h): {last_err}")

    return fields


# =========================================================
# 3. RILEVAMENTO E CONSENSO DEI MINIMI DEPRESSIONARI
# =========================================================
def find_lows(p_hpa, smooth_sigma=2.0, neighborhood_cells=18, min_prominence_hpa=1.5, max_pressure_hpa=1016.0):
    p_smooth = gaussian_filter(np.asarray(p_hpa, dtype=float), sigma=smooth_sigma)
    local_min = (p_smooth == minimum_filter(p_smooth, size=neighborhood_cells, mode='nearest'))
    ring_max = maximum_filter(p_smooth, size=neighborhood_cells * 2 + 1, mode='nearest')
    prominence = ring_max - p_smooth

    iy, ix = np.where(local_min & (p_smooth <= max_pressure_hpa) & (prominence >= min_prominence_hpa))
    lon_2d, lat_2d = np.meshgrid(grid_lon, grid_lat)

    lows = []
    for y, x in zip(iy, ix):
        if y < 2 or y >= p_hpa.shape[0] - 2 or x < 2 or x >= p_hpa.shape[1] - 2:
            continue
        lows.append({
            'lon': float(lon_2d[y, x]),
            'lat': float(lat_2d[y, x]),
            'p': float(p_hpa[y, x]),
            'prom': float(prominence[y, x]),
        })
    return lows


def consensus_lows(model_lows, weights, radius_deg=3.0):
    points = []
    for model, lows in model_lows.items():
        w = weights.get(model, 1.0)
        for low in lows:
            points.append((model, w, low['lon'], low['lat'], low['p']))
    if not points:
        return []

    coords = np.array([[p[2], p[3]] for p in points])
    tree = cKDTree(coords)
    visited = set()
    clusters = []

    for i, (_, _, lon_i, lat_i, _) in enumerate(points):
        if i in visited:
            continue
        idxs = tree.query_ball_point(coords[i], r=radius_deg)
        members = [points[k] for k in idxs if k not in visited]
        if not members:
            continue
        for k in idxs:
            visited.add(k)

        models_present = sorted({m for m, _, _, _, _ in members})
        w_sum = sum(w for _, w, _, _, _ in members)
        clusters.append({
            'lon': sum(w * lon for _, w, lon, _, _ in members) / w_sum,
            'lat': sum(w * lat for _, w, _, lat, _ in members) / w_sum,
            'p': sum(w * p for _, w, _, _, p in members) / w_sum,
            'n_models': len(models_present),
            'models': models_present,
            'members': members,
        })

    clusters.sort(key=lambda c: c['p'])
    return clusters


# =========================================================
# 4. CICLO DI ELABORAZIONE, GRAFICA E JSON CONSENSO
# =========================================================
print(f"=== MINIMI DEPRESSIONARI MULTI-MODEL | Run {run_date} UTC ===")
lon_2d, lat_2d = np.meshgrid(grid_lon, grid_lat)

for step in scadenze:
    fxx = step['fxx']
    print(f"\n--- Scadenza {step['label']} ---")
    fields = fetch_msl_models(fxx)
    if not fields:
        print("  ⚠️ Nessun modello disponibile, salto.")
        continue

    active_w = {m: PESI.get(m, 1.0) for m in fields}
    tot_w = sum(active_w.values())
    p_mean_hpa = sum((active_w[m] / tot_w) * fields[m] for m in fields)

    model_lows = {m: find_lows(arr) for m, arr in fields.items()}
    lows_cons = consensus_lows(model_lows, PESI, radius_deg=3.0)
    print(f"  🌀 Minimi consensuali trovati: {len(lows_cons)}")

    fig = plt.figure(figsize=(12, 10), dpi=120)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.COASTLINE.with_scale('10m'), linewidth=0.8)
    ax.add_feature(cfeature.BORDERS.with_scale('10m'), linewidth=0.8)
    ax.add_feature(cfeature.LAKES.with_scale('10m'), facecolor='none', edgecolor='black', linewidth=0.3)

    cf = ax.contourf(lon_2d, lat_2d, p_mean_hpa, levels=np.arange(965, 1041, 3), cmap='coolwarm', alpha=0.45, transform=ccrs.PlateCarree())
    cbar = plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.05, shrink=0.82, aspect=30)
    cbar.set_label('Pressione media ponderata al livello del mare [hPa]', fontsize=10, fontweight='bold')

    cs = ax.contour(lon_2d, lat_2d, p_mean_hpa, levels=np.arange(960, 1044, 4), colors='black', linewidths=0.9, transform=ccrs.PlateCarree())
    ax.clabel(cs, fmt='%d', fontsize=8, inline=True)

    n_total_models = len(fields)
    for c in lows_cons:
        clon, clat, cp = c['lon'], c['lat'], c['p']
        models_tag = "+".join(c['models'])

        for m, _, mlon, mlat, _ in c['members']:
            ax.plot([clon, mlon], [clat, mlat], linestyle='--', linewidth=0.9, color=MODEL_COLORS.get(m, '#333333'), alpha=0.75, transform=ccrs.PlateCarree())
            ax.scatter(mlon, mlat, s=28, color=MODEL_COLORS.get(m, '#333333'), edgecolors='white', linewidths=0.6, zorder=6, transform=ccrs.PlateCarree())

        ax.scatter(clon, clat, s=420, facecolor='white', edgecolor='#111827', linewidths=2.0, zorder=8, transform=ccrs.PlateCarree())
        ax.text(clon, clat, 'L', color='#dc2626', fontsize=15, fontweight='bold', ha='center', va='center', zorder=9, transform=ccrs.PlateCarree())

        ax.text(
            clon, clat - 0.65,
            f"L\n{cp:.0f} hPa ({c['n_models']}/{n_total_models})\n{models_tag}",
            fontsize=8.0, fontweight='bold', color='#111827', ha='center', va='top', zorder=10,
            bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor='#dc2626', alpha=0.92, linewidth=0.8),
            transform=ccrs.PlateCarree(),
        )

    for m, col in MODEL_COLORS.items():
        if m in fields:
            ax.scatter([], [], s=35, color=col, edgecolors='white', linewidths=0.6, label=f"{m} ({int((active_w[m]/tot_w)*100)}%)")
    ax.legend(loc='lower left', framealpha=0.9, fontsize=8.5, title='Pesi modelli', title_fontsize=8.5)

    plt.title(f"MINIMI DEPRESSIONARI CONSENSUALI - EUROPA / ITALIA ({step['label']})\nRun: {run_date} UTC", fontsize=11, fontweight='bold', pad=12)
    ax.text(0.99, 0.01, 'Elab. & grafica Delfry', transform=ax.transAxes, fontsize=8, fontweight='bold', color='black', ha='right', va='bottom', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.75, edgecolor='none'))

    plt.savefig(step['filename'], bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  🗺️ Salvata: {step['filename']}")

    json_path = f"minimi_consenso_{fxx:03d}h.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "fxx": fxx,
                "run_utc": run_date,
                "total_models": n_total_models,
                "lows": [
                    {
                        "lon": c["lon"],
                        "lat": c["lat"],
                        "p": c["p"],
                        "n_models": c["n_models"],
                        "models": c["models"],
                    }
                    for c in lows_cons
                ],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"  📄 Salvato: {json_path}")

print("\n🎉 Elaborazione minimi depressionari completata!")
