# ---------------------------------------------------------------------------
# Extract covariate values to revised sample
# Author: Timm Nawrocki, Alaska Center for Conservation Science
# Last Updated: 2026-12-30
# Usage: Must be executed in a Python 3.12+ installation.
# Description: 'Extract covariate values to revised sample' extracts covariate values to the sample points generated from the revised water regime data for a set of multi-seasonal Sentinel-1 and -2 covariates and additional single band hydrographic, topographic, and climate covariates.
# ---------------------------------------------------------------------------

# Define execution parameters
processors = 12
processor = 1
nodata_value = -32768
buffer_radius_m = 10.0

# Import packages
import os
import time
from contextlib import ExitStack
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from google.cloud import storage
from akutils import *

# Set output data type
output_dtype = np.int16

#### SET UP DIRECTORIES, FILES, AND FIELDS
####____________________________________________________

# Initialize GCS client
storage_client = storage.Client()

# Define GCS base paths
gcs_base = 'gs://akveg-data'
gcs_covariate_base = f'{gcs_base}/foliar_cover_v2p1/rasters_covariates'
gcs_output_base = f'{gcs_base}/wetlands_v2p1/sample_data/covariate_tiles'

# Set root directory
drive = '/home'
root_folder = 'twnawrocki'

# Define folder structure
region_geopackage = os.path.join(drive, root_folder, 'data_input/region_data/region_data_3338.gpkg')
covariate_folder = os.path.join(drive, root_folder, 'data_input/covariate_data')
cover_folder = os.path.join(drive, root_folder, 'data_input/foliar_data')
ancillary_folder = os.path.join(drive, root_folder, 'data_input/ancillary_data')
source_folder = os.path.join(drive, root_folder, 'data_input/source_data')
sample_folder = os.path.join(drive, root_folder, 'data_input/sample_data')
sample_geopackage = os.path.join(sample_folder, 'water_regime_training_3338.gpkg')
tile_folder = os.path.join(sample_folder, 'covariate_tiles')

# Define input files
grid_layer = 'tiles_010_v2p1_3338'
validation_layer = 'tiles_100_v2p1_3338'
sample_layer = 'water_regime_training_3338'
original_input = os.path.join(source_folder, 'nwi_water_regime_original_10m_3338.tif')

# Define Cowardin water regime integer-to-letter lookup
regime_codes = {
    0:  'X',
    1:  'A',
    2:  'B',
    3:  'C',
    4:  'D',
    5:  'E',
    6:  'F',
    7:  'G',
    8:  'H',
    9:  'J',
    10: 'K',
    11: 'L',
    12: 'M',
    13: 'N',
    14: 'P',
    15: 'Q',
    16: 'R',
    17: 'S',
    18: 'T',
    19: 'V'
}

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
predictor_cvr = ['alnus', 'bderishr', 'beach', 'betshr', 'bettre', 'brotre',
                 'dryas', 'dsalix', 'empnig', 'erivag', 'feather', 'forb', 'gramin',
                 'halgra', 'lichen', 'mwcalama', 'ndsalix', 'neetre', 'nerishr',
                 'picgla', 'picmar', 'picsit', 'poptre', 'populbt', 'rhoshr',
                 'rubspe', 'sphagn', 'tsuhet', 'tsumer', 'vaculi', 'vacvit',
                 'water', 'wetforb', 'wetsed']
predictor_anc = ['dw_water', 'dw_flooded', 'dw_barren', 'relelev_32_10k']
predictor_soil = ['peat_20cm', 'peat_40cm', 'permafrost_200cm']

# Separate tile-staged bands from full-domain VM rasters
predictor_tile = predictor_env + predictor_s1 + predictor_s2
predictor_all = predictor_tile + predictor_cvr + predictor_anc + predictor_soil

# Map full-domain cover and ancillary predictor names to local raster paths
external_raster_paths = {}
for band in predictor_cvr:
    external_raster_paths[band] = os.path.join(cover_folder, f'{band}_cvr_10m_3338.tif')
for band in predictor_anc:
    external_raster_paths[band] = os.path.join(ancillary_folder, f'{band}_10m_3338.tif')
for band in predictor_soil:
    external_raster_paths[band] = os.path.join(ancillary_folder, f'{band}_v1p7_10m_3338.tif')

# Verify all full-domain rasters exist on VM before starting extraction
required_rasters = list(external_raster_paths.values()) + [original_input]
missing_rasters = [path for path in required_rasters if not os.path.exists(path)]
if missing_rasters:
    raise FileNotFoundError(
        f'Missing {len(missing_rasters)} required full-domain raster(s):\n'
        + '\n'.join(f'\t{p}' for p in missing_rasters)
    )

#### SPATIALLY JOIN GRIDS AND PARTITION SAMPLE POINTS
####____________________________________________________
print('Loading sample points...')
start_time = time.time()

# Read sample point data, 100 km validation grid, and 10 km processing grid
sample_data = gpd.read_file(sample_geopackage, layer=sample_layer, engine='pyogrio', use_arrow=True)
validation_grid = gpd.read_file(
    region_geopackage,
    layer=validation_layer,
    columns=['grid_code'],
    engine='pyogrio',
    use_arrow=True
).rename(columns={'grid_code': 'valid_code'})
grid_data = gpd.read_file(
    region_geopackage,
    layer=grid_layer,
    columns=['grid_code'],
    engine='pyogrio',
    use_arrow=True
)

# Spatially join sample points to 100 km validation grid and drop boundary duplicates
print('Joining sample points to 100 km validation grid...')
sample_data = gpd.sjoin(sample_data, validation_grid, how='inner', predicate='intersects')
sample_data = (sample_data[~sample_data.index.duplicated(keep='first')]
               .drop(columns=['index_right']).reset_index(drop=True))

# Assign global 1-based integer ID per valid_code
valid_ids, _ = pd.factorize(sample_data['valid_code'], sort=True)
sample_data['valid'] = (valid_ids + 1).astype(np.int16)

# Spatially join sample points to 10 km processing grid and drop boundary duplicates
print('Joining sample points to 10 km processing grid...')
sample_data = gpd.sjoin(sample_data, grid_data, how='inner', predicate='intersects')
sample_data = (sample_data[~sample_data.index.duplicated(keep='first')]
               .drop(columns=['index_right']).reset_index(drop=True))

# Drop geometry field and cast coordinate, target, and grid columns
regime_values = sample_data['water_regime'].astype(np.int16)
sample_data = pd.DataFrame({
    'grid_code': sample_data['grid_code'].astype(str),
    'regime_value': regime_values,
    'regime_code': regime_values.map(regime_codes).astype('string'),
    'valid_code': sample_data['valid_code'].astype(str),
    'valid': sample_data['valid'].astype(np.int16),
    'cent_x': sample_data['cent_x'].astype(np.float64),
    'cent_y': sample_data['cent_y'].astype(np.float64)
})

# Partition populated 10 km blocks across processors
all_grids = sorted(sample_data['grid_code'].unique().tolist())
grid_chunks = np.array_split(all_grids, processors)
grid_list = grid_chunks[processor - 1].tolist()
end_timing(start_time)

#### EXTRACT COVARIATES PER 10 KM BLOCK AND EXPORT TO PARQUET
####____________________________________________________

meta_cols = ['grid_code', 'regime_value', 'regime_code',
             'original_value', 'original_code',
             'valid_code', 'valid', 'cent_x', 'cent_y']

# Keep full-domain cover, ancillary, and original NWI rasters open once across all 10 km blocks
with ExitStack() as stack:
    external_rasters = {
        band: stack.enter_context(rasterio.open(path))
        for band, path in external_raster_paths.items()
    }
    original_raster = stack.enter_context(rasterio.open(original_input))

    # Extract covariates and export one parquet file per 10 km block
    for grid_count, grid in enumerate(grid_list, start=1):
        # Define local file paths
        covariate_input = os.path.join(covariate_folder, f'{grid}_10m_3338.tif')
        output_name = f'water_regime_covariates_{grid}_3338.parquet'
        sample_output = os.path.join(tile_folder, output_name)

        # Define GCS paths for the covariate input and parquet output
        covariate_gcs_input = f'{gcs_covariate_base}/{grid}_10m_3338.tif'
        final_gcs_output = f'{gcs_output_base}/{output_name}'

        # Run extraction if output parquet does not already exist in GCS
        if not gcs_blob_exists(final_gcs_output, storage_client):
            if not gcs_blob_exists(covariate_gcs_input, storage_client):
                print(f'Covariate raster for {grid} does not exist; skipping.')
                print('----------')
                continue
            print(f'Extracting covariates for {grid} ({grid_count} of {len(grid_list)})...')
            iteration_start = time.time()

            # Subset the sample data to the processing block and reset index for pd.concat alignment
            block_data = sample_data.loc[sample_data['grid_code'] == grid].reset_index(drop=True)
            tx = block_data['cent_x'].to_numpy()
            ty = block_data['cent_y'].to_numpy()

            # Extract single-pixel original (unrevised) NWI water regime value and letter code
            original_values = extract_point_values(
                original_raster, tx, ty, nodata_value, output_dtype
            )
            original_data = pd.DataFrame({
                'original_value': original_values,
                'original_code': pd.Series(original_values).map(regime_codes).astype('string')
            })

            # Cache circular weights and read windows per unique raster transform within this tile
            geom_cache = {}
            extracted = {}

            # Download tile raster, verify tile bands, extract means, and always remove local copy
            try:
                download_from_gcs(covariate_gcs_input, covariate_input, storage_client)
                with rasterio.open(covariate_input) as covariate_raster:
                    band_names = covariate_raster.descriptions
                    missing_bands = [band for band in predictor_tile if band not in band_names]
                    if missing_bands:
                        raise ValueError(f'\tError in {grid}: Raster missing required bands: {missing_bands}')

                    band_indices = [band_names.index(band) + 1 for band in predictor_tile]
                    extracted.update(extract_weighted_means(
                        covariate_raster, band_indices, predictor_tile, tx, ty,
                        buffer_radius_m, nodata_value, output_dtype, geom_cache=geom_cache
                    ))
            finally:
                if os.path.exists(covariate_input):
                    os.remove(covariate_input)

            # Extract area-weighted means from full-domain foliar cover and ancillary rasters
            for band, ext_raster in external_rasters.items():
                extracted.update(extract_weighted_means(
                    ext_raster, [1], [band], tx, ty,
                    buffer_radius_m, nodata_value, output_dtype, geom_cache=geom_cache
                ))

            # Assemble output dataframe with metadata/regime columns first, then predictor_all
            covariate_data = pd.DataFrame({col: extracted[col] for col in predictor_all})
            export_data = pd.concat([block_data, original_data, covariate_data], axis=1)
            export_data = export_data[meta_cols + predictor_all]

            # Drop rows with any nodata (-32768) or NaN values across covariates
            valid_mask = (~(export_data[predictor_all] == nodata_value).any(axis=1)
                          & ~export_data[predictor_all].isna().any(axis=1))
            export_data = export_data.loc[valid_mask].reset_index(drop=True)

            # Export to parquet file
            export_data.to_parquet(sample_output, engine='pyarrow', compression='snappy', index=False)

            # Upload to Google Cloud Storage
            upload_to_gcs(sample_output, final_gcs_output, storage_client)

            # Remove block file
            if os.path.exists(sample_output):
                os.remove(sample_output)
            end_timing(iteration_start)
        else:
            print(f'Parquet for {grid} ({grid_count} of {len(grid_list)}) already exists.')
            print('----------')

# Create finished file
print('Writing final output message...')
finished_output = os.path.join(tile_folder, f'{processor:02d}_Finished.txt')
with open(finished_output, 'w') as file:
    file.write('finished')
final_gcs_output = f'{gcs_output_base}/{processor:02d}_Finished.txt'
upload_to_gcs(finished_output, final_gcs_output, storage_client)
os.remove(finished_output)
print('Processing finished.')
