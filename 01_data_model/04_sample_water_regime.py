# ---------------------------------------------------------------------------
# Sample water regime points
# Author: Timm Nawrocki, Alaska Center for Conservation Science
# Last Updated: 2026-12-28
# Usage: Must be executed in a Python 3.12+ installation.
# Description: 'Sample water regime points' selects random training points from the corrected NWI water regime raster.
# ---------------------------------------------------------------------------

# Set execution parameters
nodata_value = -128
target_nonwet = 300000
target_wet = 100000
target_min = 50000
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

# Initialize Google Cloud Storage client
storage_client = storage.Client()

#### SET UP DIRECTORIES, FILES, AND FIELDS
####____________________________________________________

# Define Google Cloud Storage paths
gcs_base = 'gs://akveg-data/wetlands_v2p1'
final_gcs_output = f'{gcs_base}/sample_data/water_regime_training_3338.gpkg'
summary_gcs_output = f'{gcs_base}/sample_data/water_regime_training_3338_summary.txt'

# Set root directory
drive = '/home'
root_folder = 'twnawrocki'

# Define folder structure
source_folder = os.path.join(drive, root_folder, 'data_input/source_data')
sample_folder = os.path.join(drive, root_folder, 'data_input/sample_data')
sample_geopackage = os.path.join(sample_folder, 'water_regime_training_3338.gpkg')
summary_output = os.path.join(sample_folder, 'water_regime_training_3338_summary.txt')

# Define input files
regime_input = os.path.join(source_folder, 'water_regime_10m_3338.tif')
attribute_input = regime_input + '.vat.dbf'

# Define output files
output_layer = 'water_regime_training_3338'

# Remove output layer if it exists
if os.path.exists(sample_geopackage):
    try:
        if output_layer in fiona.listlayers(sample_geopackage):
            fiona.remove(sample_geopackage, layer=output_layer)
    except Exception:
        pass

# Initialize reproducible random number generator
rng = np.random.default_rng(seed)

#### READ PIXEL COUNTS FROM RASTER ATTRIBUTE TABLE
####____________________________________________________
print('Reading pixel counts from raster attribute table...')
start_time = time.time()

# Initialize dictionaries for class counts and attribute metadata
class_counts = {}
class_codes = {}
class_descriptions = {}

# Read attribute table
attribute_table = dbf.Table(attribute_input)
attribute_table.open(mode=dbf.READ_ONLY)
try:
    for record in attribute_table:
        value = int(record['VALUE'])
        count = int(record['COUNT'])
        if value != nodata_value and count > 0:
            class_counts[value] = count
            class_codes[value] = str(record['WTR_RGM']).strip()
            class_descriptions[value] = str(record['DESCRIPT']).strip()
finally:
    attribute_table.close()

# Ensure the attribute table contains at least one valid raster class
if not class_counts:
    raise RuntimeError('No valid pixel counts found in raster attribute table.')

# Assign class-specific targets, skip undersized classes, and compute oversampled pixel draw probabilities
target_counts = {}
sample_probs = {}
dropped_classes = {}
for value, total_pixels in sorted(class_counts.items()):
    # Skip classes whose total pixel count cannot exceed the minimum point threshold
    if total_pixels <= target_min:
        reason = f'only {total_pixels:,} pixels (<= {target_min:,} minimum)'
        dropped_classes[value] = reason
        print(f'\tDropping value {value:>2} ({class_codes.get(value, "")}): {reason}.')
        continue

    # Set target counts for non-wetland (0) and all wetland classes
    target_value = target_nonwet if value == 0 else target_wet
    target_counts[value] = target_value

    # Calculate per-pixel draw probability with 5% buffer for block-level binomial variance
    desired = target_value * oversample_factor
    sample_probs[value] = min(1.0, (desired * 1.05) / total_pixels)

# Stop execution if no raster classes meet the pre-sampling pixel threshold
if not sample_probs:
    raise RuntimeError(f'No raster values have more than {target_min} pixels.')
end_timing(start_time)

#### DRAW CANDIDATE SAMPLE COORDINATES
####____________________________________________________
print('Drawing candidate sample coordinates...')
start_time = time.time()

# Initialize dictionaries to accumulate candidate pixel row and column indices per class
candidate_rows = collections.defaultdict(list)
candidate_cols = collections.defaultdict(list)

# Stream raster blocks to draw spatially uniform candidate pixels for each qualifying class
with rasterio.open(regime_input) as src:
    # Verify int8 dtype so +128 offset maps all pixel values safely into [0, 255]
    if src.dtypes[0] != 'int8':
        raise ValueError(f'Expected int8 raster for bincount sampling, got {src.dtypes[0]}.')

    # Build list of native raster block windows
    window_list = [window for _, window in src.block_windows(1)]
    total_windows = len(window_list)
    count, progress = 1, 0

    # Define transform
    transform = src.transform

    # Iterate through each raster block and randomly sample pixels per class
    for window in window_list:
        # Read block pixel values and fast-skip blocks consisting entirely of nodata
        regime_block = src.read(1, window=window)
        if np.all(regime_block == nodata_value):
            count, progress = raster_block_progress(100, total_windows, count, progress)
            continue

        # Record global row/column offsets and local block width for index conversion
        row_off = window.row_off
        col_off = window.col_off
        block_width = regime_block.shape[1]

        # Count occurrences of every int8 value in one pass (shifted by +128 so -128..127 maps to 0..255)
        counts = np.bincount(regime_block.ravel().astype(np.int16) + 128, minlength=256)

        # Draw candidate pixel coordinates for each qualifying water regime present in the block
        for shifted_val in np.nonzero(counts)[0]:
            value = int(shifted_val) - 128
            if value == nodata_value or value not in sample_probs:
                continue

            # Retrieve block pixel count and sampling probability for the current class
            n_px = int(counts[shifted_val])
            prob = sample_probs[value]

            # Retain all pixels when probability is 1.0; otherwise draw count first and locate pixels only if n_draw > 0
            if prob >= 1.0:
                flat_idx = np.flatnonzero(regime_block == value)
                r_idx, c_idx = np.divmod(flat_idx, block_width)
                candidate_rows[value].append(r_idx + row_off)
                candidate_cols[value].append(c_idx + col_off)
            else:
                n_draw = rng.binomial(n_px, prob)
                if n_draw > 0:
                    flat_idx = np.flatnonzero(regime_block == value)
                    chosen = flat_idx[rng.choice(n_px, size=n_draw, replace=False)]
                    r_idx, c_idx = np.divmod(chosen, block_width)
                    candidate_rows[value].append(r_idx + row_off)
                    candidate_cols[value].append(c_idx + col_off)

        # Report block processing progress
        count, progress = raster_block_progress(100, total_windows, count, progress)
end_timing(start_time)

#### APPLY SPATIAL THINNING AND EXPORT
####____________________________________________________
print('Applying minimum distance thinning per water regime...')
start_time = time.time()

# Prepare squared minimum distance threshold and containers for thinned per-class tables and counts
min_dist_sq = min_dist_m ** 2
all_dfs = []
selected_counts = {}

# Thin candidates per water regime class to enforce minimum spatial separation and retention floor
for value in sorted(target_counts.keys()):
    if value not in candidate_rows:
        reason = f'0 candidate points drawn (<= {target_min:,} minimum)'
        dropped_classes[value] = reason
        print(f'\tDropping value {value:>2} ({class_codes.get(value, "")}): {reason}.')
        continue

    target_value = target_counts[value]

    # Combine block-level candidate indices and randomly shuffle to avoid geographic ordering bias
    rows = np.concatenate(candidate_rows[value])
    cols = np.concatenate(candidate_cols[value])
    perm = rng.permutation(len(rows))
    rows = rows[perm]
    cols = cols[perm]

    # Convert shuffled pixel row/column indices to EPSG:3338 pixel center coordinates
    xs, ys = rasterio.transform.xy(transform, rows, cols, offset='center')
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)

    # Accept points separated by at least min_dist_m using a 2D spatial hash grid
    grid = {}
    kept_idx = []
    for idx, (x, y) in enumerate(zip(xs, ys)):
        gx = int(x // min_dist_m)
        gy = int(y // min_dist_m)

        # Check the 8 surrounding cells for any previously accepted neighbor within min_dist_m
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

        # Keep point if clear of neighbors and stop once the class target count is reached
        if not too_close:
            kept_idx.append(idx)
            grid.setdefault((gx, gy), []).append((x, y))
            if len(kept_idx) == target_value:
                break

    # Drop any class that fails to exceed the minimum point count after spatial thinning
    if len(kept_idx) <= target_min:
        reason = f'{len(kept_idx):,} points after thinning (<= {target_min:,} minimum)'
        dropped_classes[value] = reason
        print(f'\tDropping value {value:>2} ({class_codes.get(value, "")}): {reason}.')
        continue

    # Record retained count and assemble point coordinates and class labels into a stratum DataFrame
    selected_counts[value] = len(kept_idx)
    kept_xs = xs[kept_idx]
    kept_ys = ys[kept_idx]
    stratum_data = pd.DataFrame({
        'water_regime': np.full(len(kept_idx), value, dtype=np.int16),
        'cent_x': kept_xs,
        'cent_y': kept_ys
    })
    all_dfs.append(stratum_data)
end_timing(start_time)

# Ensure at least one class passed the post-thinning minimum count threshold
if not all_dfs:
    raise RuntimeError(f'No raster values yielded more than {target_min} points after spatial thinning.')

# Merge all retained strata into a single EPSG:3338 point GeoDataFrame
combined_data = pd.concat(all_dfs, ignore_index=True)
sample_data = gpd.GeoDataFrame(
    combined_data,
    geometry=gpd.points_from_xy(combined_data['cent_x'], combined_data['cent_y']),
    crs='EPSG:3338'
)

# Write the final training points to a local geopackage using pyogrio with Arrow acceleration
print(f'Exporting {len(sample_data):,} points...')
start_time = time.time()
sample_data.to_file(
    sample_geopackage,
    layer=output_layer,
    driver='GPKG',
    engine='pyogrio',
    use_arrow=True
)
end_timing(start_time)

# Upload the completed geopackage to Google Cloud Storage
print('Uploading sample data to Google Cloud...')
start_time = time.time()
upload_to_gcs(sample_geopackage, final_gcs_output, storage_client)
end_timing(start_time)

#### WRITE AND UPLOAD SAMPLE SUMMARY REPORT
####____________________________________________________
print('Writing sample summary text file...')
start_time = time.time()

# Format aligned per-class summary table by raster value and alphabetical code
total_selected = sum(selected_counts.values())
desc_width = max(len('Description'), max((len(class_descriptions.get(v, '')) for v in selected_counts), default=11))

summary_lines = [
    'Water Regime Training Sample Summary',
    '====================================',
    f'Output GeoPackage: {os.path.basename(sample_geopackage)}',
    f'Parameters: target_nonwet={target_nonwet:,}, target_wet={target_wet:,}, '
    f'target_min={target_min:,}, min_dist_m={min_dist_m}, seed={seed}',
    '',
    f'{"Value":>5}  {"Code":<4}  {"Description":<{desc_width}}  {"Points_Selected":>15}  {"Pct_of_Total":>12}',
    f'{"-" * 5}  {"-" * 4}  {"-" * desc_width}  {"-" * 15}  {"-" * 12}',
]

for value in sorted(selected_counts.keys()):
    pts = selected_counts[value]
    pct = (pts / total_selected) * 100
    code = class_codes.get(value, '')
    desc = class_descriptions.get(value, '')
    summary_lines.append(
        f'{value:>5}  {code:<4}  {desc:<{desc_width}}  {pts:>15,}  {pct:>11.2f}%'
    )

summary_lines.extend([
    f'{"-" * 5}  {"-" * 4}  {"-" * desc_width}  {"-" * 15}  {"-" * 12}',
    f'{"Total":<{5 + 2 + 4 + 2 + desc_width}}  {total_selected:>15,}  {100.0:>11.2f}%',
])

if dropped_classes:
    summary_lines.extend(['', 'Dropped Classes (0 points selected):'])
    for value in sorted(dropped_classes.keys()):
        code = class_codes.get(value, '')
        desc = class_descriptions.get(value, '')
        summary_lines.append(
            f'  Value {value:>2} ({code} - {desc}): {dropped_classes[value]}'
        )

# Write summary text file locally
with open(summary_output, 'w', encoding='utf-8') as summary_file:
    summary_file.write('\n'.join(summary_lines) + '\n')
end_timing(start_time)

# Upload summary text file to Google Cloud Storage
print('Uploading sample summary to Google Cloud...')
start_time = time.time()
upload_to_gcs(summary_output, summary_gcs_output, storage_client)
end_timing(start_time)
