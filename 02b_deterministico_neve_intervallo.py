import bz2
from datetime import datetime
import gzip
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
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import xarray as xr

# Silenzia warning
xr.set_options(use_new_combine_kwarg_defaults=True)
warnings.filterwarnings('ignore')

# =========================================================
# 1. CONFIGURAZIONE PARAMETRI E PESI (NEVE)
# =========================================================
peso_ECMWF = 0.50
peso_GFS = 0.25
peso_ICON = 0.25

intervalli = [
    {'target': 24, 'filename': 'mappa_neve_deterministico_24h.png', 'label': '01 - 24 ore'},
    {'target': 48, 'filename': 'mappa_neve_deterministico_48h.png', 'label': '25 - 48 ore'},
    {'target': 72, 'filename': 'mappa_neve_deterministico_72h.png', 'label': '49 - 72 ore'},
]

finestra_ore = 24

run_date_dt = pd.Timestamp.now(tz='UTC').floor('D')
run_date = run_date_dt.strftime('%Y-%m-%d 00:00')

lon_min, lon_max = 6.0, 19.0
lat_min, lat_max = 35.5, 47.5

grid_lon = np.linspace(lon_min, lon_max, 350)
grid_lat = np.linspace(lat_min, lat_max, 350)
TARGET_SHAPE = (len(grid_lat), len(grid_lon))

# DWD OpenData v1 neve + catalogo griglie MPI-M/DWD
BASE_ICON_SNOW_V1_URLS = [
    "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/TOT_SNOW/r",
    "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/SNOW_CON/r",
]
DWD_GRIDS_XML_URLS = [
    "https://icon-downloads.mpimet.mpg.de/dwd_grids.xml",
    "http://icon-downloads.mpimet.mpg.de/dwd_grids.xml",
]

ICON_GRID_DIR = os.environ.get("ICON_EU_GRID_DIR", ".cache")
ICON_GRID_PATH_OVERRIDE = os.environ.get("ICON_EU_GRID_PATH", "").strip()
ICON_GRID_URL_OVERRIDE = os.environ.get("ICON_EU_GRID_URL", "").strip()
_ICON_GRID_MEM = {}


# =========================================================
# FUNZIONI UTILI
# =========================================================
def _norm_uuid(u):
    return re.sub(r'[^0-9a-fA-F]', '', (u or '')).lower()


def _log_stats(prefix, arr):
    clean = np.asarray(arr, dtype=float)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        print(f"  📊 {prefix}: nessun dato valido")
        return
    print(f"  📊 {prefix}: max={np.max(clean):.2f} cm | p99={np.percentile(clean, 99):.2f} cm")


def get_snow_var(ds):
    candidates = [
        'sf', 'asnow', 'WEASD', 'weasd', 'SNOW', 'snow',
        'sd', 'sde', 'TOT_SNOW', 'snow_depth', 'unknown', 'tp_snow'
    ]
    if isinstance(ds, list):
        for sub in ds:
            if sub is None or not hasattr(sub, 'data_vars'):
                continue
            for var in candidates:
                if var in sub.data_vars:
                    return sub[var]
        for sub in ds:
            if sub is not None and hasattr(sub, 'data_vars') and len(sub.data_vars) > 0:
                keys = list(sub.data_vars.keys())
                return sub[keys[0]]
        raise ValueError("Lista di Dataset cfgrib vuota o senza variabili neve.")

    for var in candidates:
        if var in ds.data_vars:
            return ds[var]
    keys = list(ds.data_vars.keys())
    return ds[keys[0]]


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


def mm_we_to_snow_cm(arr_mm_we):
    """Converte mm di acqua equivalente (kg/m2) in cm di neve fresca (rapporto 10:1)."""
    return np.clip(np.nan_to_num(np.asarray(arr_mm_we, dtype=float), nan=0.0), 0.0, None) * 0.1


def to_mm_we_snow(da, model_name):
    """Normalizza l'accumulo nevoso del modello in mm w.e. (kg/m2)."""
    arr = np.asarray(da.values, dtype=float)
    units = str(da.attrs.get('units', '')).lower().strip()

    if model_name == 'ECMWF' or units in ('m', 'm of water equivalent'):
        # ECMWF IFS 'sf' è in metri w.e. (1 m = 1000 mm w.e.)
        if np.nanmax(arr) < 5.0:
            arr = arr * 1000.0
    return np.clip(np.nan_to_num(arr, nan=0.0), 0.0, None)


def fetch_herbie_with_fallback(model, product, fxx, search, fallback_hours=(0, 12, 24)):
    last_err = None
    for hours_back in fallback_hours:
        dt = run_date_dt - pd.Timedelta(hours=hours_back)
        run_str = dt.strftime('%Y-%m-%d %H:00')
        try:
            H = Herbie(date=run_str, fxx=fxx, model=model, product=product)
            if getattr(H, 'grib', None) is None:
                raise RuntimeError("GRIB non trovato")
            ds = H.xarray(search)
            return ds, run_str, hours_back
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Nessun run disponibile per {model}/{product} (+{fxx}h): {last_err}")


def _download_bytes_with_fallbacks(urls, timeout=30):
    last_err = None
    headers = {"User-Agent": "Mozilla/5.0 (GitHubActions; ICON-Snow-Fetcher)"}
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
            continue
    raise RuntimeError(f"Download fallito ({last_err})")


def _download_file_with_fallbacks(url, dst_path, timeout=60):
    candidates = [url]
    if url.startswith("https://"):
        candidates.append("http://" + url[len("https://"):])

    last_err = None
    headers = {"User-Agent": "Mozilla/5.0 (GitHubActions; ICON-Snow-Fetcher)"}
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
            continue
    raise RuntimeError(f"Download fallito ({last_err})")


def _decompress_if_needed(src_path, dst_path):
    with open(src_path, "rb") as f:
        magic = f.read(4)
    if magic.startswith(b"BZh"):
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
        for child in elem:
            tag = child.tag.split("}")[-1].lower()
            if tag in ("file", "url", "uri", "grid_file", "filename") and child.text and ".nc" in child.text:
                raw = child.text.strip()
                urls.append(raw if raw.startswith("http") else f"https://icon-downloads.mpimet.mpg.de/{raw.lstrip('/')}")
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
    tmp_dl = os.path.join(tempfile.gettempdir(), f"icon_snow_grid_dl_{suffix}")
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


def _rad_to_deg_lon(lon_rad):
    deg = np.degrees(np.asarray(lon_rad, dtype=float))
    return ((deg + 180.0) % 360.0) - 180.0


def load_icon_grid_coords(uuid_val="", grid_used=None):
    cache_key = _norm_uuid(uuid_val) or str(grid_used) or "default"
    if cache_key in _ICON_GRID_MEM:
        return _ICON_GRID_MEM[cache_key]

    pad = 0.6
    cache_npz = os.path.join(tempfile.gettempdir(), f"icon_eu_italy_grid_{cache_key[:12]}.npz")
    if os.path.exists(cache_npz):
        cached = np.load(cache_npz)
        res = (int(cached["total_cells"]), cached["mask_idx"], cached["sub_lons"], cached["sub_lats"])
        _ICON_GRID_MEM[cache_key] = res
        return res

    nc_path = ensure_icon_grid_nc(uuid_val=uuid_val, grid_used=grid_used)
    with xr.open_dataset(nc_path) as ds_grid:
        lon_name = next((k for k in ("clon", "lon", "longitude") if k in ds_grid.variables), None)
        lat_name = next((k for k in ("clat", "lat", "latitude") if k in ds_grid.variables), None)
        if not lon_name or not lat_name:
            raise KeyError(f"Variabili clon/clat non trovate in {nc_path}: {list(ds_grid.variables)}")

        all_lons = _rad_to_deg_lon(ds_grid[lon_name].values).ravel()
        all_lats = np.degrees(np.asarray(ds_grid[lat_name].values, dtype=float)).ravel()

    total_cells = int(all_lons.shape[0])
    mask = (
        (all_lons >= lon_min - pad) & (all_lons <= lon_max + pad) &
        (all_lats >= lat_min - pad) & (all_lats <= lat_max + pad) &
        np.isfinite(all_lons) & np.isfinite(all_lats)
    )
    mask_idx = np.flatnonzero(mask)
    sub_lons = all_lons[mask_idx]
    sub_lats = all_lats[mask_idx]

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


def remap_icon_snow_grib_to_italy_mm_we(grib_path):
    """Rimappa ICON neve su griglia Italia restituendo mm w.e. (senza conversione in cm)."""
    uuid_val, grid_used, values = inspect_icon_grib_meta_and_values(grib_path)
    total_cells, mask_idx, sub_lons, sub_lats = load_icon_grid_coords(uuid_val=uuid_val, grid_used=grid_used)

    if values.shape[0] == mask_idx.shape[0]:
        sub_vals = np.clip(values, 0.0, None)
    elif values.shape[0] == total_cells:
        sub_vals = np.clip(values[mask_idx], 0.0, None)
    else:
        raise ValueError(
            f"Lunghezza dati ICON ({values.shape[0]}) incompatibile con la griglia "
            f"(totale={total_cells}, ritaglio={mask_idx.shape[0]})."
        )

    valid = np.isfinite(sub_lons) & np.isfinite(sub_lats) & np.isfinite(sub_vals)
    if not np.any(valid):
        raise ValueError("Nessun punto ICON valido sul dominio Italia.")

    lon_2d, lat_2d = np.meshgrid(grid_lon, grid_lat)
    tree = cKDTree(np.column_stack([sub_lons[valid], sub_lats[valid]]))
    dists, idxs = tree.query(
        np.column_stack([lon_2d.ravel(), lat_2d.ravel()]),
        k=min(4, int(valid.sum())),
    )

    vals_valid = sub_vals[valid]
    if dists.ndim == 1:
        grid_vals = vals_valid[idxs]
    else:
        weights = 1.0 / np.maximum(dists, 1e-9) ** 2
        weights /= np.sum(weights, axis=1, keepdims=True)
        grid_vals = np.sum(weights * vals_valid[idxs], axis=1)

    return np.clip(grid_vals.reshape(TARGET_SHAPE), 0.0, None)


def fetch_snow_models_mm_we(fxx):
    """Restituisce i campi neve cumulati in mm w.e. per ciascun modello."""
    data = {}

    # 1. ECMWF IFS (snowfall 'sf')
    try:
        ds_ecm, used_run, back_h = fetch_herbie_with_fallback('ifs', 'oper', fxx, 'sf')
        sn_ecm = reduce_extra_dims(standardize_coords(get_snow_var(ds_ecm)))
        ecm_mm = to_mm_we_snow(sn_ecm, 'ECMWF')
        ecm_da = xr.DataArray(
            ecm_mm,
            coords={'latitude': sn_ecm.latitude, 'longitude': sn_ecm.longitude},
            dims=('latitude', 'longitude')
        )
        ecm_interp = ecm_da.interp(longitude=grid_lon, latitude=grid_lat, method='linear')
        data['ECMWF'] = np.clip(np.nan_to_num(ecm_interp.values, nan=0.0), 0, None)
        _log_stats(f"ECMWF +{fxx}h (cum)", mm_we_to_snow_cm(data['ECMWF']))
        if back_h > 0:
            print(f"  ℹ️ ECMWF neve (+{fxx}h) in fallback su run {used_run} UTC")
    except Exception as e:
        print(f"  ⚠️ Errore ECMWF neve (+{fxx}h): {e}")

    # 2. GFS (WEASD)
    try:
        ds_gfs, used_run, back_h = fetch_herbie_with_fallback(
            'gfs', 'pgrb2.0p25', fxx, 'WEASD', fallback_hours=(0, 6, 12)
        )
        sn_gfs = reduce_extra_dims(standardize_coords(get_snow_var(ds_gfs)))
        gfs_mm = to_mm_we_snow(sn_gfs, 'GFS')
        gfs_da = xr.DataArray(
            gfs_mm,
            coords={'latitude': sn_gfs.latitude, 'longitude': sn_gfs.longitude},
            dims=('latitude', 'longitude')
        )
        gfs_interp = gfs_da.interp(longitude=grid_lon, latitude=grid_lat, method='linear')
        data['GFS'] = np.clip(np.nan_to_num(gfs_interp.values, nan=0.0), 0, None)
        _log_stats(f"GFS +{fxx}h (cum)", mm_we_to_snow_cm(data['GFS']))
        if back_h > 0:
            print(f"  ℹ️ GFS neve (+{fxx}h) in fallback su run {used_run} UTC")
    except Exception as e:
        print(f"  ⚠️ Errore GFS neve (+{fxx}h): {e}")

    # 3. ICON-EU neve su DWD OpenData v1
    tmp_dl = os.path.join(tempfile.gettempdir(), f"icon_snow_{fxx}h.dl")
    tmp_grib = os.path.join(tempfile.gettempdir(), f"icon_snow_{fxx}h.grib2")
    icon_loaded = False
    last_icon_err = None

    for base_url in BASE_ICON_SNOW_V1_URLS:
        try:
            run_dir = resolve_icon_v1_run_dir(base_url, run_date_dt)
            icon_url = find_icon_v1_file_url(base_url, run_dir, fxx)
            _download_file_with_fallbacks(icon_url, tmp_dl, timeout=60)
            _decompress_if_needed(tmp_dl, tmp_grib)
            data['ICON'] = remap_icon_snow_grib_to_italy_mm_we(tmp_grib)
            icon_loaded = True
            print(f"  ✅ ICON neve (+{fxx}h) caricato via DWD v1 ({run_dir})")
            _log_stats(f"ICON +{fxx}h (cum)", mm_we_to_snow_cm(data['ICON']))
            break
        except Exception as e:
            last_icon_err = e
        finally:
            for p in (tmp_dl, tmp_grib):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass

    if not icon_loaded:
        print(f"  ⚠️ Errore ICON DWD neve (+{fxx}h): {last_icon_err}")

    return data


data_cache = {}


def get_cached_snow_mm_we(fxx):
    if fxx not in data_cache:
        data_cache[fxx] = fetch_snow_models_mm_we(fxx)
    return data_cache[fxx]


# =========================================================
# 2. CICLO SUI 3 INTERVALLI TEMPORALI
# =========================================================
print(f"=== INIZIO ELABORAZIONE NEVE DETERMINISTICO - RUN {run_date} UTC ===")

for step in intervalli:
    ore_target = step['target']
    ore_start = max(0, ore_target - finestra_ore)

    print(f"\n--- Elaborazione Neve Intervallo: +{ore_start+1}h -> +{ore_target}h ---")

    data_target = get_cached_snow_mm_we(ore_target)
    data_start = get_cached_snow_mm_we(ore_start) if ore_start > 0 else {m: np.zeros(TARGET_SHAPE) for m in data_target}

    models_interval_cm = {}
    weights_map = {'ECMWF': peso_ECMWF, 'GFS': peso_GFS, 'ICON': peso_ICON}
    active_weights = {}

    for m in data_target:
        if m in data_start:
            diff_mm = np.clip(data_target[m] - data_start[m], 0, None)
            diff_cm = mm_we_to_snow_cm(diff_mm)
            models_interval_cm[m] = diff_cm
            _log_stats(f"{m} +{ore_start+1}h->{ore_target}h", diff_cm)
            if m in weights_map:
                active_weights[m] = weights_map[m]

    if not models_interval_cm:
        print(f"⚠️ Impossibile calcolare la neve per +{ore_start+1}h->+{ore_target}h. Salto.")
        continue

    tot_w = sum(active_weights.values())
    snow_weighted = sum((active_weights[m] / tot_w) * models_interval_cm[m] for m in models_interval_cm)
    _log_stats(f"PESATO +{ore_start+1}h->{ore_target}h", snow_weighted)

    info_pesi = [f"{m} ({int((active_weights[m]/tot_w)*100)}%)" for m in models_interval_cm]
    title_pesi = " | ".join(info_pesi)

    # =========================================================
    # 3. ELABORAZIONE GRAFICA (CM DI NEVE)
    # =========================================================
    levels = [0, 0.5, 1, 3, 5, 10, 15, 25, 40, 60, 80, 120]
    colors = [
        '#ffffff', '#e3f2fd', '#bbdefb', '#64b5f6', '#1e88e5',
        '#1565c0', '#7e57c2', '#ab47bc', '#ec407a', '#d81b60', '#880e4f'
    ]
    cmap = mcolors.ListedColormap(colors)
    norm = mcolors.BoundaryNorm(levels, cmap.N)

    fig = plt.figure(figsize=(11, 11), dpi=120)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.COASTLINE.with_scale('10m'), linewidth=0.8)
    ax.add_feature(cfeature.BORDERS.with_scale('10m'), linewidth=0.8)
    ax.add_feature(cfeature.LAKES.with_scale('10m'), facecolor='none', edgecolor='black', linewidth=0.3)
    ax.add_feature(
        cfeature.NaturalEarthFeature('cultural', 'admin_1_states_provinces_lines', '10m', facecolor='none'),
        edgecolor='gray', linewidth=0.5, linestyle=':'
    )

    lon_grid, lat_grid = np.meshgrid(grid_lon, grid_lat)
    cf = ax.contourf(
        lon_grid, lat_grid, snow_weighted,
        levels=levels, cmap=cmap, norm=norm, extend='max',
        transform=ccrs.PlateCarree()
    )

    cbar = plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.05, shrink=0.85, ticks=levels, aspect=30)
    cbar.set_label(f'Neve Cumulata 24h (+{ore_start+1}h ➔ +{ore_target}h) [cm, stima 10:1]', fontsize=10, fontweight='bold')
    cbar.ax.tick_params(labelsize=8)

    plt.title(
        f'MULTI-MODEL DETERMINISTICO NEVE - ITALIA\nRun: {run_date} UTC | Pesi: {title_pesi}',
        fontsize=10, fontweight='bold', pad=12
    )
    ax.text(
        0.99, 0.01, 'Elab. & grafica Delfry', transform=ax.transAxes,
        fontsize=8, fontweight='bold', color='black', ha='right', va='bottom',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none')
    )

    output_path = step['filename']
    plt.savefig(output_path, bbox_inches='tight', dpi=150)
    plt.close()

    print(f"❄️ Mappa neve salvata con successo: {output_path}")

print("\n🎉 Elaborazione neve completata!")
