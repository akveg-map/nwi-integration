# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Prepare regime vrt
# Author: Timm Nawrocki
# Last Updated: 2026-12-30
# Usage: Must be executed in a Python 3.12+ installation.
# Description: "Prepare regime vrt" prepares a vrt to assemble the predicted raster tiles into a single virtual raster for post-processing.
# ---------------------------------------------------------------------------

# Define execution parameters
nodata_value = -128

# Initialize environment
import os
os.environ['GDAL_CACHEMAX'] = '1024'
os.environ['GDAL_MAX_DATASET_POOL_SIZE'] = '450'

# Import packages
import glob
import time
import numpy as np
import rasterio
from osgeo import gdal
from google.cloud import storage
from akutils import *

# Initialize GCS client
storage_client = storage.Client()

# Configure GDAL
gdal.UseExceptions()

#### SET UP DIRECTORIES, FILES, AND FIELDS
####____________________________________________________

# Define GCS base name
gcs_base = 'gs://akveg-data/wetlands_v2p1'

# Set root directory
drive = '/home'
root_folder = 'twnawrocki'

# Define folder structure
region_folder = os.path.join(drive, root_folder, 'data_input/region_data')
tile_folder = os.path.join(drive, root_folder, 'data_output/regime_gridded')
output_folder = os.path.join(drive, root_folder, 'data_output/rasters_final')

# Define input files and fields
area_input = os.path.join(region_folder, 'alaska_domain_v2p1_10m_3338.tif')

# Define output files
vrt_output = os.path.join(output_folder, 'water_regime_pre_10m_3338.vrt')

#### DOWNLOAD RASTER TILES AND PREPARE VRT
####____________________________________________________

# Create VRT if it does not already exist
if not os.path.exists(vrt_output):
    # Identify all raster tiles in target folder on Google Cloud Storage
    raster_tiles = gcs_list_files(f'{gcs_base}/regime_gridded', storage_client, extension='.tif')
    if not raster_tiles:
        raise RuntimeError(f'No raster tiles found in {gcs_base}/regime_gridded.')

    # Download each raster tile to local folder
    tile_count = 1
    print('Downloading raster tiles...')
    start_time = time.time()
    for raster_uri in raster_tiles:
        if tile_count % 1000 == 0 or tile_count == len(raster_tiles):
            print(f'\tDownloading tile {tile_count} of {len(raster_tiles)}...')
        # Extract filename from URI and define local download path
        file_name = os.path.split(raster_uri)[1]
        raster_file = os.path.join(tile_folder, file_name)
        # Download raster tile
        download_from_gcs(raster_uri, raster_file, storage_client)
        # Check and update nodata value if it does not match the specified nodata value
        with rasterio.open(raster_file, 'r+') as src:
            current_nodata = src.nodata
            if current_nodata != nodata_value:
                if current_nodata is not None:
                    data = src.read(1)
                    data = np.where(data == current_nodata, nodata_value, data)
                    src.write(data, 1)
                src.nodata = nodata_value
        tile_count += 1
    end_timing(start_time)

    # Define input files for VRT merge
    input_files = sorted(glob.glob(f'{tile_folder}/*.tif'))
    if not input_files:
        raise RuntimeError(f'No local GeoTIFF tiles found in {tile_folder}.')
    print(f'Merging {len(input_files)} tiles...')
    start_time = time.time()

    # Read area bounds and build VRT
    area_bounds = raster_bounds(area_input)
    vrt_ds = gdal.BuildVRT(
        vrt_output,
        input_files,
        outputSRS='EPSG:3338',
        xRes=10,
        yRes=10,
        srcNodata=nodata_value,
        VRTNodata=nodata_value,
        outputBounds=area_bounds
    )
    vrt_ds = None
    end_timing(start_time)
else:
    print(f'VRT already exists: {vrt_output}')
