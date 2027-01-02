from datetime import datetime
import os
import re
import tempfile
import urllib.request
import warnings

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

# Definiamo i 3 intervalli target a 24h, 48h e 72h
intervalli = [
    {'target': 24, 'filename': 'mappa_deterministico_24h.png', 'label': '01 - 24 ore'},
    {'target': 48, 'filename': 'mappa_deterministico_48h.png', 'label': '25 - 48 ore'},
    {'target': 72, 'filename': 'mappa_deterministico_72h.png', 'label': '49 - 72 ore'}
]

finestra_ore = 24  # Ampiezza intervallo in ore

# Run automatico 00:00 UTC di oggi
run_date_dt = pd.Timestamp.now(tz='UTC').floor('D')
run_date = run_date_dt.strftime('%Y-%m-%d 00:00')

# Dominio Italia
lon_min, lon_max = 6.0, 19.0
lat_min, lat_max = 35.5, 47.5

grid_lon = np.linspace(lon_min, lon_max, 350)
grid_lat = np.linspace(lat_min, lat_max, 350)
TARGET_SHAPE = (len(grid_lat), len(grid_lon))

BASE_ICON_V1_URL = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/TOT_PREC/r"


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
    """Prova il run corrente e, se assente/senza indice, ripiega sui run precedenti."""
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

    with urllib.request.urlopen(f"{BASE_ICON_V1_URL}/", timeout=20) as resp:
        html = resp.read().decode('utf-8', errors='ignore')
    dirs = sorted(set(re.findall(r'href="([^"/]+/)"', html)))
    dirs = [d.rstrip('/') for d in dirs if d.startswith('20')]
    if not dirs:
        raise RuntimeError("Nessuna cartella run trovata su DWD v1 ICON-EU.")
    return dirs[-1]


def find_icon_v1_file_url(run_dir, fxx):
    step_token = f"PT{fxx:03d}H"
    s_url = f"{BASE_ICON_V1_URL}/{run_dir}/s/"
    with urllib.request.urlopen(s_url, timeout=20) as resp:
        html = resp.read().decode('utf-8', errors='ignore')
    files = sorted(set(re.findall(r'href="([^"]+\.grib2(?:\.bz2)?)"', html)))
    matches = [f for f in files if step_token in f]
    if not matches:
        raise FileNotFoundError(f"Nessun file GRIB2 per {step_token} in {s_url}")
    return s_url + matches[0]


def remap_icon_grib_to_italy(grib_path):
    """Apre il GRIB2 ICON con cfgrib (prioritario) e fallback eccodes, poi rimappa su Italia."""
    values = lats = lons = None

    try:
        ds = xr.open_dataset(grib_path, engine='cfgrib', backend_kwargs={'indexpath': ''})
        da = reduce_extra_dims(standardize_coords(get_precip_var(ds)))

        if (
            'latitude' in da.coords and 'longitude' in da.coords
            and da['latitude'].ndim == 1 and da['longitude'].ndim == 1
        ):
            da_interp = da.interp(longitude=grid_lon, latitude=grid_lat, method='linear')
            if da_interp.dims != ('latitude', 'longitude'):
                da_interp = da_interp.transpose('latitude', 'longitude')
            return np.clip(np.nan_to_num(da_interp.values, nan=0.0), 0.0, None)

        if 'latitude' in da.coords and 'longitude' in da.coords:
            lats = np.asarray(da['latitude'].values, dtype=float).ravel()
            lons = np.asarray(da['longitude'].values, dtype=float).ravel()
            values = np.asarray(da.values, dtype=float).ravel()
    except Exception:
        values = lats = lons = None

    if values is None or lats is None or lons is None:
        with open(grib_path, 'rb') as f:
            msgid = eccodes.codes_grib_new_from_file(f)
            if msgid is None:
                raise ValueError("Messaggio GRIB2 ICON vuoto.")
            try:
                values = np.asarray(eccodes.codes_get_values(msgid), dtype=float)
                grid_type = eccodes.codes_get(msgid, 'gridType')
                if grid_type in ('regular_ll', 'rotated_ll'):
                    ni = int(eccodes.codes_get(msgid, 'Ni'))
                    nj = int(eccodes.codes_get(msgid, 'Nj'))
                    lat_first = float(eccodes.codes_get(msgid, 'latitudeOfFirstGridPointInDegrees'))
                    lat_last = float(eccodes.codes_get(msgid, 'latitudeOfLastGridPointInDegrees'))
                    lon_first = float(eccodes.codes_get(msgid, 'longitudeOfFirstGridPointInDegrees'))
                    lon_last = float(eccodes.codes_get(msgid, 'longitudeOfLastGridPointInDegrees'))
                    lats_1d = np.linspace(lat_first, lat_last, nj)
                    lons_1d = np.linspace(lon_first, lon_last, ni)
                    lons_2d, lats_2d = np.meshgrid(lons_1d, lats_1d)
                    lats = lats_2d.ravel()
                    lons = lons_2d.ravel()
                else:
                    lats = np.asarray(eccodes.codes_get_array(msgid, 'latitudes'), dtype=float)
                    lons = np.asarray(eccodes.codes_get_array(msgid, 'longitudes'), dtype=float)
            finally:
                eccodes.codes_release(msgid)

    lons = ((lons + 180.0) % 360.0) - 180.0
    pad = 0.6
    mask = (
        (lons >= lon_min - pad) & (lons <= lon_max + pad) &
        (lats >= lat_min - pad) & (lats <= lat_max + pad) &
        np.isfinite(values)
    )
    if not np.any(mask):
        raise ValueError("Nessun punto ICON ricade sul dominio Italia.")

    sub_lons = lons[mask]
    sub_lats = lats[mask]
    sub_vals = np.clip(values[mask], 0.0, None)

    lon_2d, lat_2d = np.meshgrid(grid_lon, grid_lat)
    target_pts = np.column_stack([lon_2d.ravel(), lat_2d.ravel()])
    src_pts = np.column_stack([sub_lons, sub_lats])

    tree = cKDTree(src_pts)
    dists, idxs = tree.query(target_pts, k=min(4, len(src_pts)))

    if dists.ndim == 1:
        grid_vals = sub_vals[idxs]
    else:
        weights = 1.0 / np.maximum(dists, 1e-9) ** 2
        weights /= np.sum(weights, axis=1, keepdims=True)
        grid_vals = np.sum(weights * sub_vals[idxs], axis=1)

    return np.clip(grid_vals.reshape(TARGET_SHAPE), 0.0, None)


def fetch_models(fxx):
    data = {}

    # 1. ECMWF IFS (con fallback su run precedenti se 00z non è ancora pronto)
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

    # 2. GFS (con fallback leggero per coerenza se serve)
    try:
        ds_gfs, used_run, back_h = fetch_herbie_with_fallback('gfs', 'pgrb2.0p25', fxx, 'APCP', fallback_hours=(0, 6, 12))
        tp_gfs = reduce_extra_dims(standardize_coords(get_precip_var(ds_gfs)))
        gfs_interp = tp_gfs.interp(longitude=grid_lon, latitude=grid_lat, method='linear')
        data['GFS'] = np.clip(np.nan_to_num(gfs_interp.values, nan=0.0), 0, None)
        if back_h > 0:
            print(f"  ℹ️ GFS (+{fxx}h) in fallback su run {used_run} UTC")
    except Exception as e:
        print(f"  ⚠️ Errore GFS (+{fxx}h): {e}")

    # 3. ICON-EU su DWD OpenData v1 (con risoluzione dinamica del nome file e IDW su griglia)
    tmp_grib = os.path.join(tempfile.gettempdir(), f"icon_v1_{fxx}h.grib2")
    try:
        run_dir = resolve_icon_v1_run_dir(run_date_dt)
        icon_url = find_icon_v1_file_url(run_dir, fxx)
        urllib.request.urlretrieve(icon_url, tmp_grib)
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


# Cache per evitare di riscaricare le stesse scadenze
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
