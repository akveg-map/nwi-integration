# ---------------------------------------------------------------------------
# Extract covariate values
# Author: Timm Nawrocki, Alaska Center for Conservation Science
# Last Updated: 2026-12-20
# Usage: Must be executed in a Python 3.12+ installation.
# Description: 'Extract covariate values' extracts covariate values to the sample points for a set of multi-seasonal Sentinel-1 and -2 covariates and additional single band hydrographic, topographic, and climate covariates.
# ---------------------------------------------------------------------------

# Set environment for fast GCS binary reads
import os
os.environ['GDAL_GCS_BINARY_READ'] = 'YES'
os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'
os.environ['CPL_VSIL_CURL_CACHE_SIZE'] = '268435456'  # 256 MB remote HTTP range cache

# Import packages
import time
import numpy as np
import pandas as pd
import geopandas as gpd
from osgeo import gdal
import rasterio
from rasterio.windows import Window
from google.cloud import storage
from akutils import *

# Configure GDAL
gdal.UseExceptions()
gdal.SetCacheMax(536870912)  # 512 MB raster cache

# Define execution parameters
nodata_value = -32768
tile_size_m = 10000
buffer_radius_m = 20.0
output_dtype = np.int16

#### SET UP DIRECTORIES, FILES, AND FIELDS
####____________________________________________________

# Initialize GCS client
storage_client = storage.Client()

# Define GCS base name
gcs_base = 'gs://akveg-data'

# Define final GCS path for the output
output_name = 'water_regime_covariates_3338.parquet'
final_gcs_output = f'{gcs_base}/wetlands_v2p1/sample_data/{output_name}'

# Set root directory
drive = '/home'
root_folder = 'twnawrocki'

# Define folder structure
region_geopackage = os.path.join(drive, root_folder, 'data_input/region_data/region_data_3338.gpkg')
sample_folder = os.path.join(drive, root_folder, 'data_input/sample_data')
sample_geopackage = os.path.join(sample_folder, 'water_regime_training_3338.gpkg')
vrt_folder = os.path.join(drive, root_folder, 'data_input/vrt_data')

# Define input files
validation_layer = 'tiles_100_v2p1_3338'
sample_layer = 'water_regime_training_3338'

# Define intermediate VRT files
s1_seasonal_vrt = os.path.join(vrt_folder, 's1_seasonal.vrt')
s2_seasonal_vrt = os.path.join(vrt_folder, 's2_seasonal.vrt')
s2_median_vrt = os.path.join(vrt_folder, 's2_median.vrt')

# Define output file
sample_output = os.path.join(sample_folder, output_name)

# Define covariate sets
predictor_env = ['coast', 'stream', 'river', 'wetness',
                 'elevation', 'exposure', 'heatload', 'position',
                 'aspect', 'relief', 'roughness', 'slope',
                 'summer', 'january', 'precip']
predictor_s1 = ['s1_1_vha', 's1_1_vhd', 's1_1_vva', 's1_1_vvd',
                's1_2_vha', 's1_2_vhd', 's1_2_vva', 's1_2_vvd',
                's1_3_vha', 's1_3_vhd', 's1_3_vva', 's1_3_vvd']
predictor_s2 = [f's2_{i}_{band}' for i in range(1, 6) for band in
                ['blue', 'green', 'red', 'redge1', 'redge2', 'redge3', 'nir',
                 'redge4', 'swir1', 'swir2', 'nbr', 'ngrdi', 'ndmi', 'ndsi',
                 'ndvi', 'ndwi']]
predictor_all = predictor_env + predictor_s1 + predictor_s2

#### DEFINE FUNCTIONS
####____________________________________________________

def circle_grid_weights(dx, dy, radius_m, px_w, px_h):
    """
    Compute exact intersection areas (in map units^2) between circles of radius
    `radius_m` and their surrounding (2*pad_r + 1) x (2*pad_c + 1) raster pixels.

    Parameters
    ----------
    dx : np.ndarray, shape (N,)
        Point x-offset from the containing pixel's left edge, in [0, px_w).
    dy : np.ndarray, shape (N,)
        Point y-offset from the containing pixel's row-origin edge, in [0, px_h).
    radius_m : float
        Circle radius in CRS linear units (meters for EPSG:3338).
    px_w, px_h : float
        Absolute pixel width and height in CRS linear units.

    Returns
    -------
    weights : np.ndarray, shape (N, 2*pad_r + 1, 2*pad_c + 1)
        Exact overlap area for each pixel in the neighborhood.
    """
    pad_c = int(np.ceil(radius_m / px_w))
    pad_r = int(np.ceil(radius_m / px_h))

    # Grid-line coordinates relative to each point center (0, 0)
    col_edges = np.arange(-pad_c, pad_c + 2, dtype=np.float64) * px_w
    row_edges = np.arange(-pad_r, pad_r + 2, dtype=np.float64) * px_h

    xe = col_edges[None, None, :] - dx[:, None, None]  # (N, 1, nc + 1)
    ye = row_edges[None, :, None] - dy[:, None, None]  # (N, nr + 1, 1)

    R = float(radius_m)
    R2 = R * R

    # First-quadrant integral Q(|x|, |y|) = Area([0, |x|] x [0, |y|] intersect disk(R))
    u = np.minimum(np.abs(xe), R)
    b = np.minimum(np.abs(ye), R)

    x_crit = np.sqrt(np.maximum(0.0, (R - b) * (R + b)))
    y_u = np.sqrt(np.maximum(0.0, (R - u) * (R + u)))

    dtheta = np.arctan2(b, x_crit) - np.arctan2(y_u, u)
    Q_part = 0.5 * (u * y_u + x_crit * b + R2 * dtheta)
    Q = np.where(u <= x_crit, u * b, Q_part)

    # Signed cumulative area from (0, 0) to (xe, ye), then 2D finite difference per pixel
    S = np.sign(xe) * np.sign(ye) * Q
    weights = S[:, 1:, 1:] - S[:, :-1, 1:] - S[:, 1:, :-1] + S[:, :-1, :-1]
    return np.maximum(0.0, weights)


def extract_weighted_means(src, band_indices, band_names, xs, ys, tile_slices,
                           radius_m, nodata_value, out_dtype=np.float32):
    """
    Extract exact area-weighted circular means for one or more raster bands
    using padded 10 km tile windowed reads.
    """
    transform = src.transform
    if transform.b != 0.0 or transform.d != 0.0:
        raise ValueError('Rotated/sheared rasters are not supported by axis-aligned extraction.')

    px_w = abs(transform.a)
    px_h = abs(transform.e)
    pad_c = int(np.ceil(radius_m / px_w))
    pad_r = int(np.ceil(radius_m / px_h))

    # Pre-compute flattened neighborhood row/col offsets matching circle_grid_weights
    r_offsets = np.arange(-pad_r, pad_r + 1, dtype=np.int64)
    c_offsets = np.arange(-pad_c, pad_c + 1, dtype=np.int64)
    off_r, off_c = np.meshgrid(r_offsets, c_offsets, indexing='ij')
    off_r = off_r.ravel()
    off_c = off_c.ravel()

    # Check if source declares an additional nodata sentinel
    src_nodata = src.nodata
    has_extra_nodata = (
        src_nodata is not None
        and not np.isnan(src_nodata)
        and src_nodata != nodata_value
    )
    round_output = np.issubdtype(out_dtype, np.integer)

    n_points = len(xs)
    results = {name: np.full(n_points, nodata_value, dtype=out_dtype) for name in band_names}

    for start, end in tile_slices:
        tx = xs[start:end]
        ty = ys[start:end]
        m = end - start

        # Exact floating-point pixel coordinates and sub-pixel offsets
        col_f = (tx - transform.c) / transform.a
        row_f = (ty - transform.f) / transform.e
        cols = np.floor(col_f).astype(np.int64)
        rows = np.floor(row_f).astype(np.int64)
        dx = (col_f - cols) * px_w
        dy = (row_f - rows) * px_h

        # Compute exact pixel overlap areas once per tile and reuse across all bands
        weights = circle_grid_weights(dx, dy, radius_m, px_w, px_h).reshape(m, -1)

        # Pad the tile bounding window so every point's circular neighborhood fits inside
        r_min = int(rows.min()) - pad_r
        r_max = int(rows.max()) + pad_r
        c_min = int(cols.min()) - pad_c
        c_max = int(cols.max()) + pad_c

        win = Window(c_min, r_min, c_max - c_min + 1, r_max - r_min + 1)
        block = src.read(band_indices, window=win, boundless=True, fill_value=nodata_value)

        local_r = (rows - r_min)[:, None] + off_r[None, :]
        local_c = (cols - c_min)[:, None] + off_c[None, :]

        # Compute area-weighted mean per band, excluding nodata pixels
        for b_idx, name in enumerate(band_names):
            patch = block[b_idx, local_r, local_c].astype(np.float64)
            valid = (patch != nodata_value) & np.isfinite(patch)
            if has_extra_nodata:
                valid &= (patch != src_nodata)

            w_valid = np.where(valid, weights, 0.0)
            w_sum = w_valid.sum(axis=1)
            val_sum = (np.where(valid, patch, 0.0) * w_valid).sum(axis=1)

            means = np.full(m, nodata_value, dtype=np.float64)
            has_data = w_sum > 0.0
            if round_output:
                means[has_data] = np.rint(val_sum[has_data] / w_sum[has_data])
            else:
                means[has_data] = val_sum[has_data] / w_sum[has_data]

            results[name][start:end] = means.astype(out_dtype)

    return results

#### PREPARE RASTER COVARIATES
####____________________________________________________

# Set VRT configuration
vrt_options = gdal.BuildVRTOptions(resampleAlg='bilinear', resolution='highest')

# Define raster paths for environmental covariates
env_sources = {
    'coast': '/vsigs/akveg-data/covariates_v20240711/CoastDist_10m_3338.tif',
    'stream': '/vsigs/akveg-data/covariates_v20240711/StreamDist_10m_3338.tif',
    'river': '/vsigs/akveg-data/covariates_v20240711/RiverDist_10m_3338.tif',
    'wetness': '/vsigs/akveg-data/covariates_v20240711/Wetness_10m_3338.tif',
    'elevation': '/vsigs/akveg-data/covariates_v20240711/Elevation_10m_3338.tif',
    'exposure': '/vsigs/akveg-data/covariates_v20240711/Exposure_10m_3338.tif',
    'heatload': '/vsigs/akveg-data/covariates_v20240711/HeatLoad_10m_3338.tif',
    'position': '/vsigs/akveg-data/covariates_v20240711/Position_10m_3338.tif',
    'aspect': '/vsigs/akveg-data/covariates_v20240711/RadiationAspect_10m_3338.tif',
    'relief': '/vsigs/akveg-data/covariates_v20240711/Relief_10m_3338.tif',
    'roughness': '/vsigs/akveg-data/covariates_v20240711/Roughness_10m_3338.tif',
    'slope': '/vsigs/akveg-data/covariates_v20240711/Slope_10m_3338.tif',
    'summer': '/vsigs/akveg-data/covariates_v20260118/SummerWarmth_2006_2015_10m_3338.tif',
    'january': '/vsigs/akveg-data/covariates_v20260118/JanuaryMinimum_2006_2015_10m_3338.tif',
    'precip': '/vsigs/akveg-data/covariates_v20260118/Precipitation_2006_2015_10m_3338.tif'
}

# Define raster paths for S1 and S2 tiles
print('Compiling GCS network paths...')
s1_paths = get_vsi_paths('akveg-data', 's1_2022_v20230326/', storage_client)
s2_seasonal_paths = get_vsi_paths('akveg-data', 's2_sr_2019_2023_gMedian_v20240713d/', storage_client)
s2_median_paths = get_vsi_paths('akveg-data', 's2_sr_2019_2023_median_v20240724/', storage_client)

# Build virtual raster for S1 seasonal covariates if not already present
if not os.path.exists(s1_seasonal_vrt):
    print('Building virtual raster for S1 covariates...')
    start_time = time.time()
    vrt_ds = gdal.BuildVRT(s1_seasonal_vrt, s1_paths, options=vrt_options)
    vrt_ds = None
    end_timing(start_time)

# Build virtual raster for S2 seasonal covariates if not already present
if not os.path.exists(s2_seasonal_vrt):
    print('Building virtual raster for S2 seasonal covariates...')
    start_time = time.time()
    vrt_ds = gdal.BuildVRT(s2_seasonal_vrt, s2_seasonal_paths, options=vrt_options)
    vrt_ds = None
    end_timing(start_time)

# Build virtual raster for S2 median covariates if not already present
if not os.path.exists(s2_median_vrt):
    print('Building virtual raster for S2 median covariates...')
    start_time = time.time()
    vrt_ds = gdal.BuildVRT(s2_median_vrt, s2_median_paths, options=vrt_options)
    vrt_ds = None
    end_timing(start_time)

#### LOAD, SPATIALLY JOIN VALIDATION GRID, AND SORT SAMPLE POINTS
####____________________________________________________

# Start timing for point loading, validation join, and spatial tiling
print(f'Loading sample points from {sample_geopackage}...')
start_time = time.time()

# Read sample point data and 100 km validation grid layer
sample_data = gpd.read_file(sample_geopackage, layer=sample_layer, engine='pyogrio', use_arrow=True)
validation_grid = gpd.read_file(
    region_geopackage,
    layer=validation_layer,
    columns=['grid_code'],
    engine='pyogrio',
    use_arrow=True
).rename(columns={'grid_code': 'valid_code'})

# Spatially join sample points to 100 km validation grid and drop any boundary duplicates
print('Joining sample points to 100 km validation grid...')
sample_data = gpd.sjoin(sample_data, validation_grid, how='inner', predicate='intersects')
sample_data = sample_data[~sample_data.index.duplicated(keep='first')].reset_index(drop=True)
del validation_grid

# Assign a unique 1-based integer ID per valid_code for StratifiedGroupKFold
valid_ids, _ = pd.factorize(sample_data['valid_code'], sort=True)

# Drop geometry field and cast coordinate, target, and validation columns
sample_data = pd.DataFrame({
    'water_regime': sample_data['water_regime'].astype(np.int16),
    'valid_code': sample_data['valid_code'].astype(str),
    'valid': (valid_ids + 1).astype(np.int16),
    'cent_x': sample_data['cent_x'].astype(np.float64),
    'cent_y': sample_data['cent_y'].astype(np.float64)
})
del valid_ids

# Assign 10 km spatial tile IDs and sort points so each tile is contiguous
print('Spatially sorting sample points into 10 km tiles...')
sample_data['_tile_x'] = (sample_data['cent_x'] // tile_size_m).astype(np.int32)
sample_data['_tile_y'] = (sample_data['cent_y'] // tile_size_m).astype(np.int32)
sample_data = sample_data.sort_values(['_tile_y', '_tile_x']).reset_index(drop=True)

# Pre-compute contiguous (start, end) index slices for each 10 km tile
tile_groups = sample_data.groupby(['_tile_y', '_tile_x'], sort=False).indices
tile_slices = [(int(idx_arr[0]), int(idx_arr[-1]) + 1) for idx_arr in tile_groups.values()]
sample_data = sample_data.drop(columns=['_tile_x', '_tile_y'])

# Extract 1D coordinate arrays for fast vectorized extraction
xs = sample_data['cent_x'].to_numpy()
ys = sample_data['cent_y'].to_numpy()
n_points = len(xs)
print(f'Loaded {n_points:,} points across {len(tile_slices):,} 10 km tiles and {sample_data["valid"].nunique():,} validation blocks.')
end_timing(start_time)

#### EXTRACT SINGLE-BAND ENVIRONMENTAL COVARIATES
####____________________________________________________

# Start timing for environmental covariate extraction
print(f'Extracting environmental covariates ({buffer_radius_m:g} m area-weighted mean)...')
start_time = time.time()

# Initialize dictionary to hold extracted 1D numpy arrays
extracted = {}

# Extract each environmental covariate raster using padded 10 km windowed reads
for name in predictor_env:
    with rasterio.open(env_sources[name]) as src:
        extracted[name] = extract_weighted_means(
            src, [1], [name], xs, ys, tile_slices,
            buffer_radius_m, nodata_value, output_dtype
        )[name]
end_timing(start_time)

#### EXTRACT SENTINEL-1 COVARIATES
####____________________________________________________

# Start timing for Sentinel-1 covariate extraction
print(f'Extracting Sentinel-1 seasonal covariates ({buffer_radius_m:g} m area-weighted mean)...')
start_time = time.time()

# Define band names for S1 data
s1_translation = {
    'VH_p50_grow_asc': 's1_1_vha',
    'VH_p50_fall_asc': 's1_2_vha',
    'VH_p50_froz_asc': 's1_3_vha',
    'VV_p50_grow_asc': 's1_1_vva',
    'VV_p50_fall_asc': 's1_2_vva',
    'VV_p50_froz_asc': 's1_3_vva',
    'VH_p50_grow_desc': 's1_1_vhd',
    'VH_p50_fall_desc': 's1_2_vhd',
    'VH_p50_froz_desc': 's1_3_vhd',
    'VV_p50_grow_desc': 's1_1_vvd',
    'VV_p50_fall_desc': 's1_2_vvd',
    'VV_p50_froz_desc': 's1_3_vvd'
}

# Read Sentinel-1 band descriptions from the first tile
with rasterio.open(s1_paths[0]) as s1_meta:
    s1_descriptions = s1_meta.descriptions

# Map valid Sentinel-1 band indices to standardized covariate names
s1_band_indices = [i for i, b in enumerate(s1_descriptions, start=1) if b]
s1_band_names = [s1_translation.get(b, b) for b in s1_descriptions if b]

# Extract all Sentinel-1 bands per padded 10 km tile window
with rasterio.open(s1_seasonal_vrt) as s1_src:
    s1_stack = extract_weighted_means(
        s1_src, s1_band_indices, s1_band_names, xs, ys, tile_slices,
        buffer_radius_m, nodata_value, output_dtype
    )

# Cross-fill ascending and descending nodata values
for season in ['1', '2', '3']:
    for pol in ['vh', 'vv']:
        asc_name, desc_name = f's1_{season}_{pol}a', f's1_{season}_{pol}d'
        if asc_name in s1_stack and desc_name in s1_stack:
            extracted[asc_name] = np.where(s1_stack[asc_name] == nodata_value, s1_stack[desc_name], s1_stack[asc_name])
            extracted[desc_name] = np.where(s1_stack[desc_name] == nodata_value, s1_stack[asc_name], s1_stack[desc_name])
        else:
            if asc_name in s1_stack:
                extracted[asc_name] = s1_stack[asc_name]
            if desc_name in s1_stack:
                extracted[desc_name] = s1_stack[desc_name]
del s1_stack
end_timing(start_time)

#### EXTRACT SENTINEL-2 COVARIATES AND INDICES
####____________________________________________________

# Start timing for Sentinel-2 median backup extraction
print(f'Extracting Sentinel-2 median backup covariates ({buffer_radius_m:g} m area-weighted mean)...')
start_time = time.time()

# Define base names for S2 data
base_s2_bands = ['blue', 'green', 'red', 'redge1', 'redge2',
                 'redge3', 'nir', 'redge4', 'swir1', 'swir2']

# Define band names for S2 backup
s2_median_translation = {
    'B2': 's2_blue',
    'B3': 's2_green',
    'B4': 's2_red',
    'B5': 's2_redge1',
    'B6': 's2_redge2',
    'B7': 's2_redge3',
    'B8': 's2_nir',
    'B8A': 's2_redge4',
    'B11': 's2_swir1',
    'B12': 's2_swir2'
}

# Read Sentinel-2 median band descriptions from the first tile
with rasterio.open(s2_median_paths[0]) as s2_med_meta:
    s2_backup_descriptions = s2_med_meta.descriptions

# Map valid Sentinel-2 median band indices to standardized names
s2_med_indices = [i for i, b in enumerate(s2_backup_descriptions, start=1) if b]
s2_med_names = [s2_median_translation.get(b, b) for b in s2_backup_descriptions if b]

# Extract all Sentinel-2 median backup bands per padded 10 km tile window
with rasterio.open(s2_median_vrt) as s2_med_src:
    s2_backup_stack = extract_weighted_means(
        s2_med_src, s2_med_indices, s2_med_names, xs, ys, tile_slices,
        buffer_radius_m, nodata_value, output_dtype
    )
end_timing(start_time)

# Start timing for Sentinel-2 seasonal extraction
print(f'Extracting Sentinel-2 seasonal covariates ({buffer_radius_m:g} m area-weighted mean)...')
start_time = time.time()

# Read Sentinel-2 seasonal band descriptions from the first tile
with rasterio.open(s2_seasonal_paths[0]) as s2_seas_meta:
    s2_seasonal_descriptions = s2_seas_meta.descriptions

# Standardize Sentinel-2 seasonal band names and map to band indices
s2_map = {}
for i, band in enumerate(s2_seasonal_descriptions, start=1):
    if band:
        std_band = (
            band.replace('rededge', 'redge')
                .replace('s2_seas1spring_', 's2_1_')
                .replace('s2_seas2earlySummer_', 's2_2_')
                .replace('s2_seas3midSummer_', 's2_3_')
                .replace('s2_seas4lateSummer_', 's2_4_')
                .replace('s2_seas5fall_', 's2_5_')
        )
        s2_map[std_band] = i

# Extract ordered lists of Sentinel-2 seasonal band names and indices
s2_seas_names = list(s2_map.keys())
s2_seas_indices = [s2_map[name] for name in s2_seas_names]

# Extract all Sentinel-2 seasonal bands per padded 10 km tile window
with rasterio.open(s2_seasonal_vrt) as s2_seas_src:
    s2_seas_raw = extract_weighted_means(
        s2_seas_src, s2_seas_indices, s2_seas_names, xs, ys, tile_slices,
        buffer_radius_m, nodata_value, output_dtype
    )

# Fill seasonal nodata with growing-season median and compute spectral indices
print('Filling S2 gaps and computing spectral indices...')
for season in range(1, 6):
    # Initialize dictionary for current season's gap-filled bands
    s2_stack = {}
    for band in base_s2_bands:
        # Build seasonal and backup band names
        name_seasonal = f's2_{season}_{band}'
        name_backup = f's2_{band}'

        # Retrieve seasonal and backup arrays and fill nodata gaps
        s2_data = s2_seas_raw.get(name_seasonal, np.full(n_points, nodata_value, dtype=output_dtype))
        s2_backup_data = s2_backup_stack.get(name_backup, np.full(n_points, nodata_value, dtype=output_dtype))
        s2_filled = np.where(s2_data == nodata_value, s2_backup_data, s2_data)

        # Store gap-filled band for index calculation and final output
        s2_stack[band] = s2_filled
        extracted[name_seasonal] = s2_filled

    # Compute normalized difference indices
    extracted[f's2_{season}_nbr'] = calc_normalized_index(s2_stack['nir'], s2_stack['swir2'])
    extracted[f's2_{season}_ngrdi'] = calc_normalized_index(s2_stack['green'], s2_stack['red'])
    extracted[f's2_{season}_ndmi'] = calc_normalized_index(s2_stack['nir'], s2_stack['swir1'])
    extracted[f's2_{season}_ndsi'] = calc_normalized_index(s2_stack['green'], s2_stack['swir1'])
    extracted[f's2_{season}_ndvi'] = calc_normalized_index(s2_stack['nir'], s2_stack['red'])
    extracted[f's2_{season}_ndwi'] = calc_normalized_index(s2_stack['green'], s2_stack['nir'])

# Clear raw Sentinel-2 dictionaries from memory and stop timing
del s2_seas_raw, s2_backup_stack
end_timing(start_time)

#### COMBINE, FILTER, AND EXPORT TO PARQUET
####____________________________________________________

# Start timing for final assembly and export
print('Combining covariates and exporting to Parquet...')
start_time = time.time()

# Assemble covariate DataFrame in canonical predictor_all order
covariate_data = pd.DataFrame({col: extracted[col] for col in predictor_all})
del extracted

# Concatenate with point attributes
export_data = pd.concat([sample_data, covariate_data], axis=1)
del sample_data, covariate_data

# Drop rows with any nodata (-32768) or NaN values across covariates
valid_mask = ~(export_data[predictor_all] == nodata_value).any(axis=1) & ~export_data[predictor_all].isna().any(axis=1)
dropped = int((~valid_mask).sum())
export_data = export_data.loc[valid_mask].reset_index(drop=True)
print(f'Retained {len(export_data):,} / {n_points:,} points ({dropped:,} dropped due to nodata).')

# Export to Parquet using pyarrow
export_data.to_parquet(sample_output, engine='pyarrow', compression='snappy', index=False)
end_timing(start_time)
print(f'Completed: {sample_output}')

# Upload Parquet file to Google Cloud Storage
print('Uploading covariate parquet to Google Cloud...')
start_time = time.time()
upload_to_gcs(sample_output, final_gcs_output, storage_client)
end_timing(start_time)
