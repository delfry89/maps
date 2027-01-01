import bz2
import os
import tempfile
import urllib.request
import warnings

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from herbie import Herbie
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

# Rapporto semplificato mm acqua equivalente -> cm neve fresca (10:1 classico)
SWE_TO_CM = 1.0  # 1 kg/m2 = 1 mm w.e. -> con 10:1 sono 0.1 cm/mm, quindi * 0.1 se in mm; vedi nota sotto

intervalli = [
    {'target': 24, 'filename': 'mappa_neve_deterministico_24h.png', 'label': '01 - 24 ore'},
    {'target': 48, 'filename': 'mappa_neve_deterministico_48h.png', 'label': '25 - 48 ore'},
    {'target': 72, 'filename': 'mappa_neve_deterministico_72h.png', 'label': '49 - 72 ore'},
]

finestra_ore = 24

run_date_dt = pd.Timestamp.now(tz='UTC').floor('D')
run_date = run_date_dt.strftime('%Y-%m-%d 00:00')
date_str_dwd = run_date_dt.strftime('%Y%m%d00')

lon_min, lon_max = 6.0, 19.0
lat_min, lat_max = 35.5, 47.5

grid_lon = np.linspace(lon_min, lon_max, 350)
grid_lat = np.linspace(lat_min, lat_max, 350)


# =========================================================
# FUNZIONI UTILI
# =========================================================
def get_snow_var(ds):
    candidates = [
        'sf', 'asnow', 'WEASD', 'weasd', 'SNOW', 'snow',
        'sd', 'sde', 'TOT_SNOW', 'snow_depth', 'unknown', 'tp_snow'
    ]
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

    if 'longitude' in da.coords and (da.longitude.values > 180).any():
        da = da.assign_coords(longitude=(((da.longitude + 180) % 360) - 180)).sortby('longitude')

    return da


def to_cm_snow(da, model_name):
    """Converte l'accumulo in cm di neve (approssimazione operativa 10:1 su mm w.e.)."""
    arr = da.values
    units = str(da.attrs.get('units', '')).lower()

    # Se è già in metri di spessore (es. ECMWF snowfall 'sf' spesso in m w.e.)
    if model_name == 'ECMWF' or 'm' == units:
        # 1 m w.e. = 1000 mm w.e. -> con rapporto 10:1 = 100 cm
        if np.nanmax(arr) < 2.0:
            arr = arr * 1000.0 * 0.1
        else:
            arr = arr * 0.1
    else:
        # GFS WEASD / ICON TOT_SNOW sono tipicamente kg/m2 (mm w.e.)
        arr = arr * 0.1
    return arr


def fetch_snow_models(fxx):
    data = {}

    # 1. ECMWF IFS (snowfall 'sf' se disponibile nel prodotto)
    try:
        H_ecm = Herbie(date=run_date, fxx=fxx, model='ifs', product='oper')
        ds_ecm = H_ecm.xarray('sf')
        sn_ecm = standardize_coords(get_snow_var(ds_ecm))
        ecm_cm = to_cm_snow(sn_ecm, 'ECMWF')
        ecm_da = xr.DataArray(
            ecm_cm,
            coords={'latitude': sn_ecm.latitude, 'longitude': sn_ecm.longitude},
            dims=('latitude', 'longitude')
        )
        ecm_interp = ecm_da.interp(longitude=grid_lon, latitude=grid_lat, method='linear')
        data['ECMWF'] = np.clip(np.nan_to_num(ecm_interp.values, nan=0.0), 0, None)
    except Exception as e:
        print(f"  ⚠️ Errore ECMWF neve (+{fxx}h): {e}")

    # 2. GFS (WEASD: Water equivalent of accumulated snow depth)
    try:
        H_gfs = Herbie(date=run_date, fxx=fxx, model='gfs', product='pgrb2.0p25')
        ds_gfs = H_gfs.xarray('WEASD')
        sn_gfs = standardize_coords(get_snow_var(ds_gfs))
        gfs_cm = to_cm_snow(sn_gfs, 'GFS')
        gfs_da = xr.DataArray(
            gfs_cm,
            coords={'latitude': sn_gfs.latitude, 'longitude': sn_gfs.longitude},
            dims=('latitude', 'longitude')
        )
        gfs_interp = gfs_da.interp(longitude=grid_lon, latitude=grid_lat, method='linear')
        data['GFS'] = np.clip(np.nan_to_num(gfs_interp.values, nan=0.0), 0, None)
    except Exception as e:
        print(f"  ⚠️ Errore GFS neve (+{fxx}h): {e}")

    # 3. ICON (Herbie con fallback su OpenData DWD)
    icon_loaded = False
    try:
        H_icon = Herbie(date=run_date, fxx=fxx, model='icon', product='global')
        ds_icon = H_icon.xarray('TOT_SNOW')
        sn_icon = standardize_coords(get_snow_var(ds_icon))
        icon_cm = to_cm_snow(sn_icon, 'ICON')
        icon_da = xr.DataArray(
            icon_cm,
            coords={'latitude': sn_icon.latitude, 'longitude': sn_icon.longitude},
            dims=('latitude', 'longitude')
        )
        icon_interp = icon_da.interp(longitude=grid_lon, latitude=grid_lat, method='linear')
        data['ICON'] = np.clip(np.nan_to_num(icon_interp.values, nan=0.0), 0, None)
        icon_loaded = True
    except Exception:
        pass

    if not icon_loaded:
        fxx_str = f"{fxx:03d}"
        filename_bz2 = f"icon-eu_europe_regular-lat-lon_single-level_{date_str_dwd}_{fxx_str}_TOT_SNOW.grib2.bz2"
        icon_url = f"https://opendata.dwd.de/weather/nwp/icon-eu/grib/00/tot_snow/{filename_bz2}"

        tmp_bz2 = os.path.join(tempfile.gettempdir(), f"icon_snow_{fxx}h.grib2.bz2")
        tmp_grib = os.path.join(tempfile.gettempdir(), f"icon_snow_{fxx}h.grib2")

        try:
            urllib.request.urlretrieve(icon_url, tmp_bz2)
            with bz2.open(tmp_bz2, 'rb') as f_in:
                with open(tmp_grib, 'wb') as f_out:
                    f_out.write(f_in.read())

            ds_icon = xr.open_dataset(tmp_grib, engine='cfgrib', backend_kwargs={'filter_by_keys': {}})
            sn_icon = standardize_coords(get_snow_var(ds_icon))
            icon_cm = to_cm_snow(sn_icon, 'ICON')
            icon_da = xr.DataArray(
                icon_cm,
                coords={'latitude': sn_icon.latitude, 'longitude': sn_icon.longitude},
                dims=('latitude', 'longitude')
            )
            icon_interp = icon_da.interp(longitude=grid_lon, latitude=grid_lat, method='linear')
            data['ICON'] = np.clip(np.nan_to_num(icon_interp.values, nan=0.0), 0, None)
        except Exception as e:
            print(f"  ⚠️ Errore ICON DWD neve (+{fxx}h): {e}")
        finally:
            for f in [tmp_bz2, tmp_grib]:
                if os.path.exists(f):
                    try:
                        os.remove(f)
                    except OSError:
                        pass

    return data


data_cache = {}


def get_cached_snow(fxx):
    if fxx not in data_cache:
        data_cache[fxx] = fetch_snow_models(fxx)
    return data_cache[fxx]


# =========================================================
# 2. CICLO SUI 3 INTERVALLI TEMPORALI
# =========================================================
print(f"=== INIZIO ELABORAZIONE NEVE DETERMINISTICO - RUN {run_date} UTC ===")

for step in intervalli:
    ore_target = step['target']
    ore_start = max(0, ore_target - finestra_ore)

    print(f"\n--- Elaborazione Neve Intervallo: +{ore_start+1}h -> +{ore_target}h ---")

    data_target = get_cached_snow(ore_target)
    data_start = get_cached_snow(ore_start) if ore_start > 0 else {m: np.zeros((350, 350)) for m in data_target}

    models_interval_data = {}
    weights_map = {'ECMWF': peso_ECMWF, 'GFS': peso_GFS, 'ICON': peso_ICON}
    active_weights = {}

    for m in data_target:
        if m in data_start:
            models_interval_data[m] = np.clip(data_target[m] - data_start[m], 0, None)
            if m in weights_map:
                active_weights[m] = weights_map[m]

    if not models_interval_data:
        print(f"⚠️ Impossibile calcolare la neve per +{ore_start+1}h->+{ore_target}h. Salto.")
        continue

    tot_w = sum(active_weights.values())
    snow_weighted = sum((active_weights[m] / tot_w) * models_interval_data[m] for m in models_interval_data)

    info_pesi = [f"{m} ({int((active_weights[m]/tot_w)*100)}%)" for m in models_interval_data]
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
