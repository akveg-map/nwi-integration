# ---------------------------------------------------------------------------
# Sample water regime points
# Author: Timm Nawrocki, Alaska Center for Conservation Science
# Last Updated: 2026-12-20
# Usage: Must be executed in a Python 3.12+ installation.
# Description: 'Sample water regime points' selects random training points from the corrected NWI water regime raster.
# ---------------------------------------------------------------------------

# Set execution parameters
nodata_value = -128
target_count = 100000
min_dist_m = 20
oversample_factor = 2
seed = 42

# Import libraries
import os
import time
import collections
import dbf
import fiona
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from google.cloud import storage
from akutils import *

# Initialize GCS client
storage_client = storage.Client()

#### SET UP DIRECTORIES, FILES, AND FIELDS
####____________________________________________________

# Define GCS base name
gcs_base = 'gs://akveg-data/wetlands_v2p1'

# Define final GCS path for the output
final_gcs_output = f'{gcs_base}/sample_data/water_regime_training_3338.gpkg'

# Set root directory
drive = '/home'
root_folder = 'twnawrocki'

# Define folder structure
source_folder = os.path.join(drive, root_folder, 'data_input/source_data')
sample_folder = os.path.join(drive, root_folder, 'data_input/sample_data')
sample_geopackage = os.path.join(sample_folder, 'water_regime_training_3338.gpkg')

# Define input files
regime_input = os.path.join(source_folder, 'water_regime_10m_3338.tif')
attribute_input = regime_input + '.vat.dbf'
if not os.path.exists(attribute_input):
    raise FileNotFoundError(f'Raster attribute table not found: {attribute_input}')

# Define output layer
output_layer = 'water_regime_training_3338'

# Delete output layer if it already exists
if os.path.exists(sample_geopackage):
    try:
        if output_layer in fiona.listlayers(sample_geopackage):
            fiona.remove(sample_geopackage, layer=output_layer)
    except Exception:
        pass

# Initialize random number generator
rng = np.random.default_rng(seed)

#### READ PIXEL COUNTS FROM RASTER ATTRIBUTE TABLE
####____________________________________________________

print('Reading pixel counts from raster attribute table...')
start_time = time.time()
class_counts = {}

attribute_table = dbf.Table(attribute_input)
attribute_table.open(mode=dbf.READ_ONLY)
try:
    for record in attribute_table:
        val = int(record['VALUE'])
        cnt = int(record['COUNT'])
        if val != nodata_value and cnt > 0:
            class_counts[val] = cnt
finally:
    attribute_table.close()

if not class_counts:
    raise RuntimeError('No valid pixel counts found in raster attribute table.')

# Compute per-class sampling probability with oversampling buffer
sample_probs = {}
for val, total_px in sorted(class_counts.items()):
    desired = target_count * oversample_factor
    # Add 5% buffer to account for binomial variance across blocks
    sample_probs[val] = min(1.0, (desired * 1.05) / total_px)
end_timing(start_time)

#### DRAW CANDIDATE SAMPLE COORDINATES
####____________________________________________________
print('Drawing candidate sample coordinates...')
start_time = time.time()

# Initialize empty collections for rows and columns
candidate_rows = collections.defaultdict(list)
candidate_cols = collections.defaultdict(list)

# Sample random points from the raster
with rasterio.open(regime_input) as src:
    # Find number of raster blocks
    window_list = [window for _, window in src.block_windows(1)]
    total_windows = len(window_list)
    count, progress = 1, 0

    # Define the transform
    transform = src.transform

    # Iterate processing through raster blocks
    for window in window_list:
        # Read block data
        regime_block = src.read(1, window=window)
        if np.all(regime_block == nodata_value):
            count, progress = raster_block_progress(100, total_windows, count, progress)
            continue

        # Define row and column offsets
        row_off = window.row_off
        col_off = window.col_off

        # Sample raster value
        for val in np.unique(regime_block):
            val = int(val)
            if val == nodata_value or val not in sample_probs:
                continue

            r_idx, c_idx = np.where(regime_block == val)
            n_px = len(r_idx)
            prob = sample_probs[val]

            if prob >= 1.0:
                candidate_rows[val].append(r_idx + row_off)
                candidate_cols[val].append(c_idx + col_off)
            else:
                n_draw = rng.binomial(n_px, prob)
                if n_draw > 0:
                    chosen = rng.choice(n_px, size=n_draw, replace=False)
                    candidate_rows[val].append(r_idx[chosen] + row_off)
                    candidate_cols[val].append(c_idx[chosen] + col_off)

        count, progress = raster_block_progress(100, total_windows, count, progress)
end_timing(start_time)

#### APPLY SPATIAL THINNING AND EXPORT
####____________________________________________________
print('Applying minimum distance thinning per water regime...')
start_time = time.time()

# Create minimum distance attribute
min_dist_sq = min_dist_m ** 2

# Create empty list to store results
all_dfs = []

# Process candidate points
for val in sorted(candidate_rows.keys()):
    rows = np.concatenate(candidate_rows[val])
    cols = np.concatenate(candidate_cols[val])

    # Shuffle candidates so spatial thinning is unbiased across the state
    perm = rng.permutation(len(rows))
    rows = rows[perm]
    cols = cols[perm]

    # Convert pixel indices to center coordinates
    xs, ys = rasterio.transform.xy(transform, rows, cols, offset='center')
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)

    # Enforce minimum distance separation using a 2D spatial hash grid
    grid = {}
    kept_idx = []
    for idx, (x, y) in enumerate(zip(xs, ys)):
        gx = int(x // min_dist_m)
        gy = int(y // min_dist_m)

        too_close = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cell_pts = grid.get((gx + dx, gy + dy))
                if cell_pts:
                    for px, py in cell_pts:
                        if (x - px) ** 2 + (y - py) ** 2 < min_dist_sq:
                            too_close = True
                            break
                if too_close:
                    break
            if too_close:
                break

        if not too_close:
            kept_idx.append(idx)
            grid.setdefault((gx, gy), []).append((x, y))
            if len(kept_idx) == target_count:
                break

    kept_xs = xs[kept_idx]
    kept_ys = ys[kept_idx]

    print(f'  Value {val:>2}: retained {len(kept_idx):,} / {target_count:,} points (from {class_counts[val]:,} pixels)')

    stratum_df = pd.DataFrame({
        'water_regime': np.full(len(kept_idx), val, dtype=np.int16),
        'cent_x': kept_xs,
        'cent_y': kept_ys
    })
    all_dfs.append(stratum_df)
end_timing(start_time)

# Combine all strata and construct GeoDataFrame
combined_df = pd.concat(all_dfs, ignore_index=True)
sample_data = gpd.GeoDataFrame(
    combined_df,
    geometry=gpd.points_from_xy(combined_df['cent_x'], combined_df['cent_y']),
    crs='EPSG:3338'
)

# Export final GeoPackage using pyogrio + pyarrow
print(f'Exporting {len(sample_data):,} points to layer {output_layer}...')
start_time = time.time()
sample_data.to_file(
    sample_geopackage,
    layer=output_layer,
    driver='GPKG',
    engine='pyogrio',
    use_arrow=True
)
end_timing(start_time)

# Upload sample data to GCS
print('Uploading sample data to Google Cloud...')
start_time = time.time()
upload_to_gcs(sample_geopackage, final_gcs_output, storage_client)
end_timing(start_time)
