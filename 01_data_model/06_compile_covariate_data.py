# ---------------------------------------------------------------------------
# Compile covariate data
# Author: Timm Nawrocki, Alaska Center for Conservation Science
# Last Updated: 2026-12-23
# Usage: Must be executed in a Python 3.12+ installation.
# Description: 'Compile covariate data' compiles covariate values from all extracted 10 km blocks into a single model-ready parquet file.
# ---------------------------------------------------------------------------

# Import packages
import os
import time
import pyarrow as pa
import pyarrow.parquet as pq
from google.cloud import storage
from akutils import *

#### SET UP DIRECTORIES, FILES, AND FIELDS
####____________________________________________________

# Initialize GCS client
storage_client = storage.Client()

# Define GCS paths
gcs_bucket = 'akveg-data'
gcs_base = f'gs://{gcs_bucket}'
gcs_tile_prefix = 'wetlands_v2p1/sample_data/covariate_tiles/'
output_name = 'water_regime_covariates_3338.parquet'
final_gcs_output = f'{gcs_base}/wetlands_v2p1/sample_data/{output_name}'

# Set root directory
drive = '/home'
root_folder = 'twnawrocki'

# Define folder structure
sample_folder = os.path.join(drive, root_folder, 'data_input/sample_data')
tile_folder = os.path.join(sample_folder, 'covariate_tiles')

# Define output file
sample_output = os.path.join(sample_folder, output_name)

#### DOWNLOAD PARQUET TILES FROM GOOGLE CLOUD STORAGE
####____________________________________________________

# Identify all parquet files in target folder on Google Cloud Storage
print('Listing covariate tile parquet files in Google Cloud Storage...')
start_time = time.time()
parquet_tiles = gcs_list_files(f'{gcs_base}/{gcs_tile_prefix}', storage_client, extension='.parquet')
print(f'Found {len(parquet_tiles)} parquet files.')
end_timing(start_time)

# Download tile parquet files locally
print('Downloading parquet files from Google Cloud Storage...')
start_time = time.time()
tile_paths = []
tile_count = 1
for tile_gcs_input in parquet_tiles:
    if tile_count % 1000 == 0 or tile_count == len(parquet_tiles):
        print(f'\tDownloading tile {tile_count} of {len(parquet_tiles)}...')
    tile_path = os.path.join(tile_folder, os.path.basename(tile_gcs_input))
    if not os.path.exists(tile_path):
        download_from_gcs(tile_gcs_input, tile_path, storage_client)
    tile_paths.append(tile_path)
    tile_count += 1
end_timing(start_time)

#### COMPILE PARQUET TILES AND EXPORT TO SINGLE PARQUET
####____________________________________________________

# Read non-empty tile tables and concatenate into a single Arrow table
print('Compiling parquet files...')
start_time = time.time()
tables = []
empty_count = 0
for tile_path in tile_paths:
    table = pq.read_table(tile_path)
    if table.num_rows > 0:
        tables.append(table)
    else:
        empty_count += 1

# Concatenate tables
compiled_data = pa.concat_tables(tables)

# Write unified parquet file with snappy compression and clean row groups
pq.write_table(compiled_data, sample_output, compression='snappy', row_group_size=100000)
print(f'Compiled {compiled_data.num_rows} points from {len(tile_paths) - empty_count} non-empty tiles.')
end_timing(start_time)

# Remove local tile parquet files to conserve VM disk space
print('Removing local tile parquet files...')
for tile_path in tile_paths:
    if os.path.exists(tile_path):
        os.remove(tile_path)

# Upload unified parquet file to Google Cloud Storage
print('Uploading compiled covariate parquet to Google Cloud Storage...')
start_time = time.time()
upload_to_gcs(sample_output, final_gcs_output, storage_client)
end_timing(start_time)
