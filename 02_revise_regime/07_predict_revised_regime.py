# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Predict revised water regime
# Author: Timm Nawrocki
# Last Updated: 2026-12-30
# Usage: Must be executed in a Python 3.12+ installation.
# Description: 'Predict revised water regime' predicts a trained random forest model of water regimes based on revised training data.
# ---------------------------------------------------------------------------

# Define execution parameters
processors = 24
processor = 1
nodata_dst = -128
nodata_src = -32768

# Import packages
import os
import time
from contextlib import ExitStack
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import joblib
from google.cloud import storage
from akutils import *

#### SET UP DIRECTORIES, FILES, AND FIELDS
####____________________________________________________

# Initialize GCS client
storage_client = storage.Client()

# Define GCS paths
gcs_base = 'gs://akveg-data'
gcs_covariate_base = f'{gcs_base}/foliar_cover_v2p1/rasters_covariates'
gcs_output_base = f'{gcs_base}/wetlands_v2p1/regime_gridded'

# Set root directory
drive = '/home'
root_folder = 'twnawrocki'

# Define folder structure
region_folder = os.path.join(drive, root_folder, 'data_input/region_data')
region_geopackage = os.path.join(region_folder, 'region_data_3338.gpkg')
model_folder = os.path.join(drive, root_folder, 'data_output/model_regime_value')
covariate_folder = os.path.join(drive, root_folder, 'data_input/covariate_data')
cover_folder = os.path.join(drive, root_folder, 'data_input/foliar_data')
ancillary_folder = os.path.join(drive, root_folder, 'data_input/ancillary_data')
output_folder = os.path.join(drive, root_folder, 'data_output/regime_gridded')

# Define input files
area_input = os.path.join(region_folder, 'alaska_domain_v2p1_10m_3338.tif')
grid_layer = 'tiles_010_v2p1_3338'
domain_layer = 'alaska_domain_v2p1_3338'
classifier_input = os.path.join(model_folder, 'revised_regime_classifier.joblib')

# Define covariate sets (default predictor_anc matches 01b_validate_revised_regime.py)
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
predictor_cvr = ['alnus', 'bderishr', 'beach', 'betshr', 'bettre', 'brotre',
                 'dryas', 'dsalix', 'empnig', 'erivag', 'feather', 'forb', 'gramin',
                 'halgra', 'lichen', 'mwcalama', 'ndsalix', 'neetre', 'nerishr',
                 'picgla', 'picmar', 'picsit', 'poptre', 'populbt', 'rhoshr',
                 'rubspe', 'sphagn', 'tsuhet', 'tsumer', 'vaculi', 'vacvit',
                 'water', 'wetforb', 'wetsed']
predictor_anc = ['relelev_32_10k']
predictor_soil = ['peat_20cm', 'peat_40cm', 'permafrost_200cm']

# Separate tile-staged bands from full-domain VM rasters
predictor_tile = predictor_env + predictor_s1 + predictor_s2
predictor_all = predictor_tile + predictor_cvr + predictor_anc + predictor_soil

# Map all known full-domain cover, ancillary, and soil predictor names to local raster paths
external_raster_paths = {}
for band in predictor_cvr:
    external_raster_paths[band] = os.path.join(cover_folder, f'{band}_cvr_10m_3338.tif')
for band in predictor_anc:
    external_raster_paths[band] = os.path.join(ancillary_folder, f'{band}_10m_3338.tif')
for band in predictor_soil:
    external_raster_paths[band] = os.path.join(ancillary_folder, f'{band}_v1p7_10m_3338.tif')

#### LOAD MODEL AND RESOLVE REQUIRED FEATURES
####____________________________________________________
print('Loading model and resolving required features...')
start_time = time.time()

# Load the previously trained classifier
if not os.path.exists(classifier_input):
    raise FileNotFoundError(f'Missing trained classifier: {classifier_input}')
classifier = joblib.load(classifier_input)
classifier.set_params(n_jobs=2)

# Retrieve feature names if fitted on a dataframe; otherwise fall back to predictor_all
has_feature_names = hasattr(classifier, 'feature_names_in_')
if has_feature_names:
    model_features = list(classifier.feature_names_in_)
else:
    model_features = list(predictor_all)
    if hasattr(classifier, 'n_features_in_') and len(model_features) != classifier.n_features_in_:
        raise ValueError(
            f'Classifier expects {classifier.n_features_in_} features, but predictor_all defines {len(model_features)}. Verify predictor_anc (e.g., whether dw_water/dw_flooded/dw_barren were included).'
        )

# Partition required model features into tile-staged bands vs. local full-domain rasters
tile_feature_set = set(predictor_tile)
unknown_features = [
    f for f in model_features
    if f not in tile_feature_set and f not in external_raster_paths
]
if unknown_features:
    raise ValueError(f'Model requires unrecognized feature(s): {unknown_features}')
required_tile_bands = [f for f in model_features if f in tile_feature_set]
required_external_bands = [f for f in model_features if f in external_raster_paths]

# Pre-compute column positions in the model feature matrix for tile and external bands
feature_index_map = {name: idx for idx, name in enumerate(model_features)}
tile_col_indices = [feature_index_map[b] for b in required_tile_bands]
ext_band_cols = [(b, feature_index_map[b]) for b in required_external_bands]

# Verify study area raster and all required full-domain rasters exist on VM before starting
required_rasters = [area_input] + [external_raster_paths[b] for b in required_external_bands]
missing_rasters = [path for path in required_rasters if not os.path.exists(path)]
if missing_rasters:
    raise FileNotFoundError(
        f'Missing {len(missing_rasters)} required full-domain raster(s):\n'
        + '\n'.join(f'\t{p}' for p in missing_rasters)
    )
print(f'Resolved {len(model_features)} model features ({len(required_tile_bands)} tile bands, {len(required_external_bands)} full-domain rasters).')
end_timing(start_time)

#### IDENTIFY PREDICTION GRIDS
####____________________________________________________
print('Identifying prediction grids...')
start_time = time.time()

# Read 10 km processing grid and sort for deterministic partitioning across processors
domain_data = gpd.read_file(region_geopackage, layer=domain_layer)
grid_data = gpd.read_file(
    region_geopackage,
    layer=grid_layer,
    columns=['grid_code'],
    engine='pyogrio',
    use_arrow=True
)

# Clip grid data to domain
grid_data = gpd.clip(grid_data, domain_data)
grid_list = sorted(grid_data['grid_code'].astype(str).unique().tolist())

# Override grid list for test purposes (uncomment lines below)
# target_grids = ['AK010H193V063', 'AK010H187V052', 'AK010H253V049', 'AK010H266V061', 'AK010H181V118', 'AK010H211V004', 'AK010H208V015', 'AK010H258V101']
# grid_list = [code for code in grid_list if code in target_grids]

# Partition 10 km blocks across processors
grid_chunks = np.array_split(grid_list, processors)
grid_list = grid_chunks[processor - 1].tolist()
print(f'Processor {processor} of {processors} assigned {len(grid_list):,} grid(s).')
end_timing(start_time)

#### RUN MODEL PREDICTION BY GRID
####____________________________________________________

# Keep study area and required full-domain rasters open once across all 10 km blocks
with ExitStack() as stack:
    area_raster = stack.enter_context(rasterio.open(area_input))
    external_rasters = {
        band: stack.enter_context(rasterio.open(external_raster_paths[band]))
        for band in required_external_bands
    }
    external_nodata = {
        band: (src.nodatavals[0] if src.nodatavals else src.nodata)
        for band, src in external_rasters.items()
    }

    # Run model prediction per 10 km block
    for grid_count, grid in enumerate(grid_list, start=1):
        # Define input and output files
        covariate_input = os.path.join(covariate_folder, f'{grid}_10m_3338.tif')
        output_name = f'water_regime_{grid}_10m_3338.tif'
        regime_output = os.path.join(output_folder, output_name)

        # Define GCS paths for the covariate input and predicted raster output
        covariate_gcs_input = f'{gcs_covariate_base}/{grid}_10m_3338.tif'
        final_gcs_output = f'{gcs_output_base}/{output_name}'

        # Run prediction if output raster does not already exist in GCS
        if not gcs_blob_exists(final_gcs_output, storage_client):
            if not gcs_blob_exists(covariate_gcs_input, storage_client):
                print(f'Covariate raster for {grid} does not exist; skipping.')
                print('----------')
                continue
            print(f'Predicting {grid} ({grid_count} of {len(grid_list)})...')
            iteration_start = time.time()

            # Download tile raster, combine with full-domain bands per block, predict, and always clean up
            try:
                download_from_gcs(covariate_gcs_input, covariate_input, storage_client)
                with rasterio.open(covariate_input) as covariate_raster:
                    # Verify all required tile bands exist and resolve their 1-based band indices
                    band_names = covariate_raster.descriptions
                    missing_bands = [band for band in required_tile_bands if band not in band_names]
                    if missing_bands:
                        raise ValueError(f'\tError in {grid}: Raster missing required bands: {missing_bands}')
                    tile_band_indices = [band_names.index(band) + 1 for band in required_tile_bands]

                    # Prepare output profile aligned to the 10 km covariate tile
                    output_profile = covariate_raster.profile.copy()
                    output_profile.pop('interleave', None)
                    output_profile.pop('predictor', None)
                    output_profile.update({
                        'driver': 'GTiff',
                        'count': 1,
                        'nodata': nodata_dst,
                        'dtype': 'int8',
                        'compress': 'lzw',
                        'bigtiff': 'YES',
                        'tiled': True,
                        'blockxsize': 512,
                        'blockysize': 512
                    })

                    # Predict multiclass water regime block-by-block
                    with rasterio.open(regime_output, 'w', **output_profile) as dst:
                        window_list = [window for _, window in dst.block_windows(1)]
                        for window in window_list:
                            rows, cols = window.height, window.width
                            window_bounds = rasterio.windows.bounds(window, covariate_raster.transform)

                            # Read study area mask aligned to the current tile block
                            area_block = read_raster_block(
                                area_raster, window_bounds, band_idx=1, fill_value=0
                            )
                            if area_block.shape != (rows, cols):
                                raise ValueError(
                                    f'Area block shape {area_block.shape} does not match '
                                    f'tile window shape {(rows, cols)} in {grid}.'
                                )

                            # Skip reading covariates and predicting if block is entirely outside study area
                            if not np.any(area_block == 1):
                                dst.write(np.full((rows, cols), nodata_dst, dtype=np.int8), 1, window=window)
                                continue

                            # Pre-allocate feature matrix (pixels x model_features) and track valid pixels
                            n_pixels = rows * cols
                            X_block = np.empty((n_pixels, len(model_features)), dtype=np.float32)
                            valid_mask = (area_block == 1).ravel()

                            # Read required tile-staged covariate bands
                            tile_ma = covariate_raster.read(
                                indexes=tile_band_indices,
                                window=window,
                                masked=True
                            )
                            tile_vals = np.asarray(tile_ma.data, dtype=np.float32)
                            tile_invalid = (
                                np.ma.getmaskarray(tile_ma)
                                | (tile_vals == nodata_src)
                                | ~np.isfinite(tile_vals)
                            )
                            for k, col_idx in enumerate(tile_col_indices):
                                X_block[:, col_idx] = tile_vals[k].ravel()
                            valid_mask &= ~np.any(tile_invalid, axis=0).ravel()
                            del tile_ma, tile_vals, tile_invalid

                            # Read locally stored full-domain cover, ancillary, and soil bands into X_block
                            for band, col_idx in ext_band_cols:
                                ext_raw = read_raster_block(
                                    external_rasters[band], window_bounds, band_idx=1
                                )
                                if ext_raw.shape != (rows, cols):
                                    raise ValueError(
                                        f'Band "{band}" block shape {ext_raw.shape} does not match '
                                        f'tile window shape {(rows, cols)} in {grid}.'
                                    )
                                ext_vals = ext_raw.astype(np.float32, copy=False)
                                ext_invalid = (ext_vals == nodata_src) | ~np.isfinite(ext_vals)
                                ext_nd = external_nodata[band]
                                if ext_nd is not None and np.isfinite(ext_nd):
                                    ext_invalid |= (ext_raw == ext_nd)
                                X_block[:, col_idx] = ext_vals.ravel()
                                valid_mask &= ~ext_invalid.ravel()

                            # Predict multiclass integer water regime only on valid in-domain pixels
                            response_flat = np.full(n_pixels, nodata_dst, dtype=np.int8)
                            if np.any(valid_mask):
                                X_valid = X_block[valid_mask]
                                del X_block
                                if has_feature_names:
                                    X_valid = pd.DataFrame(X_valid, columns=model_features)
                                response_flat[valid_mask] = classifier.predict(X_valid).astype(np.int8)
                            else:
                                del X_block

                            # Reshape and write predicted block
                            dst.write(response_flat.reshape(rows, cols), 1, window=window)

                # Upload predicted raster to GCS
                upload_to_gcs(regime_output, final_gcs_output, storage_client)
            finally:
                if os.path.exists(covariate_input):
                    os.remove(covariate_input)
                if os.path.exists(regime_output):
                    os.remove(regime_output)

            end_timing(iteration_start)
        else:
            print(f'Prediction raster for {grid} ({grid_count} of {len(grid_list)}) already exists.')
            print('----------')

# Create and upload finished marker file
print('Writing final output message...')
finished_output = os.path.join(output_folder, f'{processor:02d}_Finished.txt')
with open(finished_output, 'w') as file:
    file.write('finished')
final_gcs_output = f'{gcs_output_base}/{processor:02d}_Finished.txt'
upload_to_gcs(finished_output, final_gcs_output, storage_client)
os.remove(finished_output)
print('Processing finished.')
