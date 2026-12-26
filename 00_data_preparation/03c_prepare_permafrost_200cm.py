# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Prepare permafrost 200 cm raster
# Author: Timm Nawrocki
# Last Updated: 2026-12-24
# Usage: Must be executed in a Python 3.12+ installation.
# Description: "Prepare permafrost 200 cm raster" prepares the near-surface permafrost raster dataset from Alaska Soils Data Bank (v1.7) for NWI mapping.
# ---------------------------------------------------------------------------

# Set execution parameters
nodata_src = 255
nodata_dst = -32768

# Import packages
import os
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
gdal.SetConfigOption('GDAL_CACHEMAX', '2048')
gdal.SetConfigOption('GDAL_MAX_DATASET_POOL_SIZE', '450')

#### SET UP DIRECTORIES, FILES, AND FIELDS
####____________________________________________________

# Define GCS base name
gcs_base = 'gs://akveg-data/wetlands_v2p1'

# Define final GCS path for the output
output_name = 'permafrost_200cm_v1p7_10m_3338.tif'
final_gcs_output = f'{gcs_base}/ancillary_data/{output_name}'

# Set root directory
drive = '/home'
root_folder = 'twnawrocki'

# Define folder structure
region_folder = os.path.join(drive, root_folder, 'data_input/region_data')
soil_folder = os.path.join(drive, root_folder, 'data_input/aksdb_v1p7_raw')
ancillary_folder = os.path.join(drive, root_folder, 'data_input/ancillary_data')

# Define input files and fields
area_input = os.path.join(region_folder, 'alaska_domain_v2p1_10m_3338.tif')
soil_input = os.path.join(soil_folder,
                          'aksdb_near_surface_permafrost_2m_exp086_catboost_v1-719OCT2026.tif')

# Define intermediate files
soil_corrected = os.path.join(ancillary_folder, 'permafrost_200cm_corrected.tif')

# Define output files
soil_output = os.path.join(ancillary_folder, output_name)

#### CORRECT AKSDB RASTER
####____________________________________________________
if not os.path.exists(soil_corrected):
    print('Correcting soil raster...')
    start_time = time.time()

    # Prepare output data profile
    area_raster = rasterio.open(area_input)
    output_profile = area_raster.profile.copy()
    output_profile.update({
        'count': 1,
        'nodata': nodata_dst,
        'dtype': 'int16',
        'compress': 'lzw',
        'bigtiff': 'YES',
        'tiled': True,
        'blockxsize': 512,
        'blockysize': 512
    })

    # Prepare raster data
    soil_raster = rasterio.open(soil_input)

    # Correct soil raster
    with rasterio.open(soil_corrected, 'w', **output_profile) as dst:
        # Find number of raster blocks
        window_list = [window for _, window in dst.block_windows(1)]
        total_windows = len(window_list)
        count, progress = 1, 0

        # Iterate processing through raster blocks
        for window in window_list:

            # Load area block
            area_block = area_raster.read(1, window=window, masked=False)

            # Skip reading other rasters if block is entirely outside study area
            if not np.any(area_block == 1):
                dst.write(np.full(area_block.shape, nodata_dst, dtype='int16'), 1, window=window)
                count, progress = raster_block_progress(100, total_windows, count, progress)
                continue

            # Compute bounds of the current output window
            window_bounds = rasterio.windows.bounds(window, area_raster.transform)

            # Load raster blocks
            soil_block = read_raster_block(soil_raster, window_bounds)

            # Set source nodata value to 0
            raster_block = np.where(soil_block == nodata_src, 0, soil_block).astype(np.int16)

            # Enforce study area boundary
            raster_block = np.where(area_block == 1, raster_block, nodata_dst)

            # Write results
            dst.write(raster_block.astype('int16'), 1, window=window)

            # Report progress
            count, progress = raster_block_progress(100, total_windows, count, progress)
    end_timing(start_time)

    # Close rasters
    for raster in [area_raster, soil_raster]:
        raster.close()

#### CONVERT SOIL RASTER TO COG
####____________________________________________________
if not os.path.exists(soil_output):
    print('Converting raster to cloud-optimized geotiff...')
    start_time = time.time()

    # Set translation options for GDAL COG driver
    cog_options = gdal.TranslateOptions(
        format='COG',
        outputType=gdal.GDT_Int16,
        creationOptions=[
            'COMPRESS=DEFLATE',
            'PREDICTOR=YES',
            'BLOCKSIZE=512',
            'NUM_THREADS=ALL_CPUS',
            'BIGTIFF=YES',
            'RESAMPLING=AVERAGE',
            'OVERVIEW_RESAMPLING=AVERAGE'
        ]
    )

    # Translate raster to cloud-optimized geotiff
    cog_ds = gdal.Translate(soil_output, soil_corrected, options=cog_options)
    cog_ds = None
    end_timing(start_time)

    # Upload post-processed raster to GCS
    print('Uploading cloud-optimized geotiff to Google Cloud...')
    start_time = time.time()
    upload_to_gcs(soil_output, final_gcs_output, storage_client)
    end_timing(start_time)