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
# 1. CONFIGURAZIONE PARAMETRI E PESI
# =========================================================
peso_ECMWF = 0.50
peso_GFS = 0.25
peso_ICON = 0.25

intervalli = [
    {'target': 24, 'filename': 'mappa_deterministico_24h.png', 'label': '01 - 24 ore'},
    {'target': 48, 'filename': 'mappa_deterministico_48h.png', 'label': '25 - 48 ore'},
    {'target': 72, 'filename': 'mappa_deterministico_72h.png', 'label': '49 - 72 ore'}
]

finestra_ore = 24

run_date_dt = pd.Timestamp.now(tz='UTC').floor('D')
run_date = run_date_dt.strftime('%Y-%m-%d 00:00')

lon_min, lon_max = 6.0, 19.0
lat_min, lat_max = 35.5, 47.5

grid_lon = np.linspace(lon_min, lon_max, 350)
grid_lat = np.linspace(lat_min, lat_max, 350)
TARGET_SHAPE = (len(grid_lat), len(grid_lon))

BASE_ICON_V1_URL = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/TOT_PREC/r"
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
def get_precip_var(ds):
    if isinstance(ds, list):
        for sub in ds:
            for var in ['tp', 'apcp', 'precip', 'APCP', 'tot_prec', 'TOT_PREC', 'unknown', 'tp_acc']:
                if var in sub.data_vars:
                    return sub[var]
        ds = ds[0]
    for var in ['tp', 'apcp', 'precip', 'APCP', 'tot_prec', 'TOT_PREC', 'unknown', 'tp_acc']:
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
    headers = {"User-Agent": "Mozilla/5.0 (GitHubActions; ICON-EU-Grid-Fetcher)"}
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
    headers = {"User-Agent": "Mozilla/5.0 (GitHubActions; ICON-EU-Grid-Fetcher)"}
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
    raise RuntimeError(f"Download griglia fallito ({last_err})")


def resolve_icon_v1_run_dir(dt_utc):
    candidates = [
        dt_utc.strftime('%Y-%m-%dT%H%%3A00'),
        dt_utc.strftime('%Y-%m-%dT%H:00'),
    ]
    for cand in candidates:
        try:
            req = urllib.request.Request(f"{BASE_ICON_V1_URL}/{cand}/s/", method='HEAD')
            with urllib.request.urlopen(req, timeout=15):
                return cand
        except Exception:
            continue

    html = _download_bytes_with_fallbacks([f"{BASE_ICON_V1_URL}/"], timeout=20).decode('utf-8', errors='ignore')
    dirs = sorted(set(re.findall(r'href="([^"/]+/)"', html)))
    dirs = [d.rstrip('/') for d in dirs if d.startswith('20')]
    if not dirs:
        raise RuntimeError("Nessuna cartella run trovata su DWD v1 ICON-EU.")
    return dirs[-1]


def find_icon_v1_file_url(run_dir, fxx):
    step_token = f"PT{fxx:03d}H"
    s_url = f"{BASE_ICON_V1_URL}/{run_dir}/s/"
    html = _download_bytes_with_fallbacks([s_url], timeout=20).decode('utf-8', errors='ignore')
    files = sorted(set(re.findall(r'href="([^"]+\.grib2(?:\.bz2)?)"', html)))
    matches = [f for f in files if step_token in f]
    if not matches:
        raise FileNotFoundError(f"Nessun file GRIB2 per {step_token} in {s_url}")
    return s_url + matches[0]


def inspect_icon_grib_meta_and_values(grib_path):
    """Estrae UUID, numberOfGridUsed e valori dal GRIB2 senza chiedere latitudes/longitudes."""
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


def _decompress_if_needed(src_path, dst_nc_path):
    with open(src_path, "rb") as f:
        magic = f.read(4)
    if magic.startswith(b"BZh"):
        import bz2
        with bz2.open(src_path, "rb") as f_in, open(dst_nc_path, "wb") as f_out:
            f_out.write(f_in.read())
    elif magic.startswith(b"\x1f\x8b"):
        with gzip.open(src_path, "rb") as f_in, open(dst_nc_path, "wb") as f_out:
            f_out.write(f_in.read())
    else:
        os.replace(src_path, dst_nc_path)


def discover_icon_grid_url_from_xml(uuid_val="", grid_used=None):
    """Cerca l'URL del file NetCDF di griglia ICON-EU in dwd_grids.xml."""
    try:
        xml_bytes = _download_bytes_with_fallbacks(DWD_GRIDS_XML_URLS, timeout=20)
    except Exception as e:
        raise RuntimeError(
            f"Impossibile raggiungere dwd_grids.xml ({e}). "
            "Imposta ICON_EU_GRID_PATH o ICON_EU_GRID_URL (o ripristina .cache via actions/cache)."
        )

    root = ET.fromstring(xml_bytes)

    candidates = []
    for elem in root.iter():
        blob = " ".join(
            [elem.text or ""] + [f"{k}={v}" for k, v in elem.attrib.items()]
        )
        urls = re.findall(r'https?://\S+\.nc(?:\.(?:bz2|gz))?', blob)
        if not urls and elem.text:
            m = re.search(r'(\S+\.nc(?:\.(?:bz2|gz))?)', elem.text.strip())
            if m:
                raw = m.group(1)
                urls = [raw if raw.startswith("http") else f"https://icon-downloads.mpimet.mpg.de/{raw.lstrip('/')}"]

        for child in elem:
            tag = child.tag.split("}")[-1].lower()
            if tag in ("file", "url", "uri", "grid_file", "filename") and child.text:
                raw = child.text.strip()
                if ".nc" in raw:
                    urls.append(raw if raw.startswith("http") else f"https://icon-downloads.mpimet.mpg.de/{raw.lstrip('/')}")

        if not urls:
            continue

        score = 0
        blob_low = blob.lower()
        if uuid_val and uuid_val in blob_low:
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
    best_score, best_url = candidates[0]
    if best_score < 20:
        print(f"  ⚠️ Match incerto in dwd_grids.xml (score={best_score}): {best_url}")
    return best_url


def ensure_icon_grid_nc(uuid_val="", grid_used=None):
    os.makedirs(ICON_GRID_DIR, exist_ok=True)
    suffix = uuid_val[:12] if uuid_val else (str(grid_used) if grid_used is not None else "default")
    target_nc = ICON_GRID_PATH_OVERRIDE or os.path.join(ICON_GRID_DIR, f"icon_eu_grid_{suffix}.nc")

    if os.path.exists(target_nc):
        return target_nc

    grid_url = ICON_GRID_URL_OVERRIDE or discover_icon_grid_url_from_xml(uuid_val=uuid_val, grid_used=grid_used)
    print(f"  ⬇️ Download griglia ICON-EU da: {grid_url}")

    tmp_dl = os.path.join(tempfile.gettempdir(), f"icon_grid_dl_{suffix}")
    tmp_nc = target_nc + ".tmp"
    try:
        _download_file_with_fallbacks(grid_url, tmp_dl, timeout=90)
        _decompress_if_needed(tmp_dl, tmp_nc)
        os.makedirs(os.path.dirname(target_nc) or ".", exist_ok=True)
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
    cache_key = uuid_val or str(grid_used) or "default"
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
        nc_uuid = str(ds_grid.attrs.get("uuidOfHGrid", "")).strip().lower()
        if uuid_val and nc_uuid and nc_uuid != uuid_val:
            print(f"  ⚠️ UUID griglia ICON diverso (GRIB={uuid_val} vs NC={nc_uuid})")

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


def remap_icon_grib_to_italy(grib_path):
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


def fetch_models(fxx):
    data = {}

    # 1. ECMWF IFS
    try:
        ds_ecm, used_run, back_h = fetch_herbie_with_fallback('ifs', 'oper', fxx, 'tp')
        tp_ecm = reduce_extra_dims(standardize_coords(get_precip_var(ds_ecm)))
        if float(np.nanmax(tp_ecm.values)) < 2.0:
            tp_ecm = tp_ecm * 1000.0
        ecm_interp = tp_ecm.interp(longitude=grid_lon, latitude=grid_lat, method='linear')
        data['ECMWF'] = np.clip(np.nan_to_num(ecm_interp.values, nan=0.0), 0, None)
        if back_h > 0:
            print(f"  ℹ️ ECMWF (+{fxx}h) in fallback su run {used_run} UTC")
    except Exception as e:
        print(f"  ⚠️ Errore ECMWF (+{fxx}h): {e}")

    # 2. GFS
    try:
        ds_gfs, used_run, back_h = fetch_herbie_with_fallback('gfs', 'pgrb2.0p25', fxx, 'APCP', fallback_hours=(0, 6, 12))
        tp_gfs = reduce_extra_dims(standardize_coords(get_precip_var(ds_gfs)))
        gfs_interp = tp_gfs.interp(longitude=grid_lon, latitude=grid_lat, method='linear')
        data['GFS'] = np.clip(np.nan_to_num(gfs_interp.values, nan=0.0), 0, None)
        if back_h > 0:
            print(f"  ℹ️ GFS (+{fxx}h) in fallback su run {used_run} UTC")
    except Exception as e:
        print(f"  ⚠️ Errore GFS (+{fxx}h): {e}")

    # 3. ICON-EU su DWD OpenData v1
    tmp_grib = os.path.join(tempfile.gettempdir(), f"icon_v1_{fxx}h.grib2")
    try:
        run_dir = resolve_icon_v1_run_dir(run_date_dt)
        icon_url = find_icon_v1_file_url(run_dir, fxx)
        _download_file_with_fallbacks(icon_url, tmp_grib, timeout=60)
        data['ICON'] = remap_icon_grib_to_italy(tmp_grib)
        print(f"  ✅ ICON-EU v1 (+{fxx}h) caricato da {run_dir}")
    except Exception as e:
        print(f"  ⚠️ Errore ICON DWD v1 (+{fxx}h): {e}")
    finally:
        if os.path.exists(tmp_grib):
            try:
                os.remove(tmp_grib)
            except OSError:
                pass

    return data


data_cache = {}


def get_cached_models(fxx):
    if fxx not in data_cache:
        data_cache[fxx] = fetch_models(fxx)
    return data_cache[fxx]


# =========================================================
# 2. CICLO SUI 3 INTERVALLI TEMPORALI
# =========================================================
print(f"=== INIZIO ELABORAZIONE DETERMINISTICO - RUN {run_date} UTC ===")

for step in intervalli:
    ore_target = step['target']
    ore_start = max(0, ore_target - finestra_ore)

    print(f"\n--- Elaborazione Intervallo: +{ore_start+1}h -> +{ore_target}h ---")

    data_target = get_cached_models(ore_target)
    data_start = get_cached_models(ore_start) if ore_start > 0 else {m: np.zeros(TARGET_SHAPE) for m in data_target}

    models_interval_data = {}
    weights_map = {'ECMWF': peso_ECMWF, 'GFS': peso_GFS, 'ICON': peso_ICON}
    active_weights = {}

    for m in data_target:
        if m in data_start:
            models_interval_data[m] = np.clip(data_target[m] - data_start[m], 0, None)
            if m in weights_map:
                active_weights[m] = weights_map[m]

    if not models_interval_data:
        print(f"⚠️ Impossibile calcolare l'intervallo +{ore_start+1}h->+{ore_target}h. Salto.")
        continue

    # =========================================================
    # 3. PONDERAZIONE MULTI-MODEL
    # =========================================================
    tot_w = sum(active_weights.values())
    precip_weighted = sum((active_weights[m] / tot_w) * models_interval_data[m] for m in models_interval_data)

    info_pesi = [f"{m} ({int((active_weights[m]/tot_w)*100)}%)" for m in models_interval_data]
    title_pesi = " | ".join(info_pesi)

    # =========================================================
    # 4. ELABORAZIONE GRAFICA
    # =========================================================
    levels = [0, 0.2, 1, 3, 5, 8, 10, 15, 25, 40, 60, 100, 150]
    colors = ['#ffffff', '#e0f7fa', '#80deea', '#29b6f6', '#0288d1', '#1565c0', '#00c832', '#ffff00', '#ff9600', '#ff0000', '#c80032', '#a00064']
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
    cf = ax.contourf(lon_grid, lat_grid, precip_weighted, levels=levels, cmap=cmap, norm=norm, extend='max', transform=ccrs.PlateCarree())

    cbar = plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.05, shrink=0.85, ticks=levels, aspect=30)
    cbar.set_label(f'Precipitazione Cumulata 24h (+{ore_start+1}h ➔ +{ore_target}h) [mm]', fontsize=10, fontweight='bold')
    cbar.ax.tick_params(labelsize=8)

    plt.title(f'MULTI-MODEL DETERMINISTICO - ITALIA\nRun: {run_date} UTC | Pesi: {title_pesi}', fontsize=10, fontweight='bold', pad=12)
    ax.text(0.99, 0.01, 'Elab. & grafica Delfry', transform=ax.transAxes, fontsize=8, fontweight='bold', color='black', ha='right', va='bottom', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))

    output_path = step['filename']
    plt.savefig(output_path, bbox_inches='tight', dpi=150)
    plt.close()

    print(f"🖼️ Mappa salvata con successo: {output_path}")

print("\n🎉 Elaborazione completata per tutti gli intervalli!")
