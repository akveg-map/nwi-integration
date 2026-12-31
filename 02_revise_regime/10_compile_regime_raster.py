# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Compile predicted water regime
# Author: Timm Nawrocki
# Last Updated: 2026-12-30
# Usage: Must be executed in a Python 3.12+ installation.
# Description: "Compile predicted water regime" merges all of the predicted and post-processed water regime tiles into a full water regime raster the AKVEG Alaska domain.
# ---------------------------------------------------------------------------

# Set execution parameters
nodata_value = -128

# Initialize environment
import os
os.environ['GDAL_CACHEMAX'] = '1024'
os.environ['GDAL_MAX_DATASET_POOL_SIZE'] = '450'

# Import packages
import glob
import time
import collections
import dbf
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
post_folder = os.path.join(drive, root_folder, 'data_output/regime_post')
output_folder = os.path.join(drive, root_folder, 'data_output/rasters_final')

# Define input files and fields
area_input = os.path.join(region_folder, 'alaska_domain_v2p1_10m_3338.tif')

# Define intermediate files
vrt_intermediate = os.path.join(output_folder, 'water_regime_post_10m_3338.vrt')

# Define output files
regime_output = os.path.join(output_folder, 'water_regime_10m_3338.tif')

# Define Cowardin water regime metadata -- value: (letter_code, is_tidal, description)
regime_metadata = {
    0:  ('X', False, 'Non-wetland'),
    1:  ('A', False, 'Temporarily Flooded'),
    2:  ('B', False, 'Seasonally Saturated'),
    3:  ('C', False, 'Seasonally Flooded'),
    4:  ('D', False, 'Continuously Saturated'),
    5:  ('E', False, 'Seasonally Flooded/Saturated'),
    6:  ('F', False, 'Semipermanently Flooded'),
    7:  ('G', False, 'Intermittently Exposed'),
    8:  ('H', False, 'Permanently Flooded'),
    9:  ('J', False, 'Intermittently Flooded'),
    10: ('K', False, 'Artificially Flooded'),
    11: ('L', True,  'Subtidal'),
    12: ('M', True,  'Irregularly Exposed'),
    13: ('N', True,  'Regularly Flooded'),
    14: ('P', True,  'Irregularly Flooded'),
    15: ('Q', True,  'Regularly Flooded-Fresh Tidal'),
    16: ('R', True,  'Seasonally Flooded-Tidal'),
    17: ('S', True,  'Temporarily Flooded-Tidal'),
    18: ('T', True,  'Semipermanently Flooded-Tidal'),
    19: ('V', True,  'Permanently Flooded-Tidal')
}

# Define water regime color dictionary
color_dictionary = {
    0: 'BDBEBE',
    1: 'FFFFBE',
    2: 'B4D79E',
    3: 'E69800',
    4: '448970',
    5: '66CDAB',
    6: '0084A8',
    7: 'D7C29E',
    8: 'BEE8FF',
    9: 'D7C29E',
    10: 'D7C29E',
    11: '0070FF',
    12: '6677CD',
    13: '9EAAD7',
    14: 'C29ED7',
    15: 'C29ED7',
    16: 'A80000',
    17: 'FFBEBE',
    18: 'A80084',
    19: '4C0073'
}

#### DOWNLOAD RASTER TILES AND PREPARE VRT
####____________________________________________________

# Create vrt if it does not already exist
if not os.path.exists(vrt_intermediate):
    # Identify all raster tiles in target folder on Google Cloud Storage
    raster_tiles = gcs_list_files(f'{gcs_base}/regime_post', storage_client, extension='.tif')

    # Download each raster tile to local folder
    tile_count = 1
    print('Downloading raster tiles...')
    start_time = time.time()
    for raster_uri in raster_tiles:
        if tile_count % 1000 == 0 or tile_count == len(raster_tiles):
            print(f'\tDownloading tile {tile_count} of {len(raster_tiles)}...')
        # Extract filename from uri
        file_name = os.path.split(raster_uri)[1]
        # Define the local download path
        raster_file = os.path.join(post_folder, file_name)
        # Download raster tile
        download_from_gcs(raster_uri, raster_file, storage_client)
        # Check and update nodata value if it does not match the specified nodata value
        with rasterio.open(raster_file, 'r+') as src:
            current_nodata = src.nodata
            if current_nodata != nodata_value:
                if current_nodata is not None:
                    # Read the pixel array and replace erroneous nodata values
                    data = src.read(1)
                    data = np.where(data == current_nodata, nodata_value, data)
                    src.write(data, 1)
                # Update the file's internal metadata
                src.nodata = nodata_value
        # Increase count
        tile_count += 1
    end_timing(start_time)

    # Define input files for vrt merge
    input_files = sorted(glob.glob(f'{post_folder}/*.tif'))
    print(f'Merging {len(input_files)} tiles...')
    start_time = time.time()

    # Read area bounds
    area_bounds = raster_bounds(area_input)

    # Merge raster tiles
    vrt_ds = gdal.BuildVRT(vrt_intermediate,
                           input_files,
                           outputSRS='EPSG:3338',
                           xRes=10,
                           yRes=10,
                           srcNodata=nodata_value,
                           VRTNodata=nodata_value,
                           outputBounds=area_bounds)
    vrt_ds = None
    end_timing(start_time)

#### CONVERT WATER REGIME TO COG
####____________________________________________________
if not os.path.exists(regime_output):
    print('Converting water regime to cloud-optimized geotiff...')
    start_time = time.time()

    # Set translation options for GDAL COG driver
    cog_options = gdal.TranslateOptions(
        format='COG',
        outputType=gdal.GDT_Int8,
        creationOptions=[
            'COMPRESS=DEFLATE',
            'PREDICTOR=NO',
            'BLOCKSIZE=512',
            'NUM_THREADS=ALL_CPUS',
            'BIGTIFF=YES',
            'RESAMPLING=NEAREST',
            'OVERVIEW_RESAMPLING=MODE'
        ]
    )

    # Translate raster to cloud-optimized geotiff
    cog_ds = gdal.Translate(regime_output, vrt_intermediate, options=cog_options)
    cog_ds = None
    end_timing(start_time)

    # Upload post-processed raster to GCS
    print('Uploading cloud-optimized geotiff to Google Cloud...')
    start_time = time.time()
    regime_gcs_output = f'{gcs_base}/rasters_final/{os.path.basename(regime_output)}'
    upload_to_gcs(regime_output, regime_gcs_output, storage_client)
    end_timing(start_time)

#### BUILD RASTER ATTRIBUTE TABLE
####____________________________________________________

# Specify attribute table file path
regime_attribute = regime_output + '.vat.dbf'

# Create attribute table if it does not already exist
if not os.path.exists(regime_attribute):
    # Define new collection counter
    value_counts = collections.Counter()

    # Read raster blocks to build attribute values and counts
    print('Building value histogram...')
    start_time = time.time()
    with rasterio.open(regime_output) as regime_raster:
        window_list = [window for _, window in regime_raster.block_windows(1)]
        total_windows = len(window_list)
        count = 1
        progress = 0

        for window in window_list:
            input_block = regime_raster.read(1, window=window, masked=True)
            input_data = input_block.compressed()
            if input_data.size > 0:
                vals, cnts = np.unique(input_data, return_counts=True)
                for v, c in zip(vals, cnts):
                    value_counts[int(v)] += int(c)
            count, progress = raster_block_progress(100, total_windows, count, progress)

    # Raise error for empty output
    if not value_counts:
        raise RuntimeError('Raster contains no valid data.')

    # Convert counter to sorted list
    print('Building raster attribute table...')
    unique_values = sorted(value_counts.keys())

    # Define DBF table fields ('L' = Boolean/Logical)
    attribute_table = dbf.Table(
        regime_attribute,
        'VALUE N(10,0); COUNT N(15,0); WTR_RGM C(10); TIDAL L; DESCRIPT C(254)',
        codepage='utf8'
    )

    # Write attribute table
    attribute_table.open(mode=dbf.READ_WRITE)
    for value in unique_values:
        pixel_count = value_counts[value]

        # Retrieve the attributes for the current value
        if int(value) in regime_metadata:
            regime, tidal, description = regime_metadata[int(value)]
        else:
            regime, tidal, description = '', False, ''

        # Append the row matching the DBF field definition sequence
        attribute_table.append((
            int(value),
            int(pixel_count),
            regime,
            tidal,
            description
        ))
    attribute_table.close()
    end_timing(start_time)

    # Create a .cpg file to guarantee ArcGIS Pro reads the encoding correctly
    cpg_output = regime_output + '.vat.cpg'
    with open(cpg_output, 'w') as cpg_file:
        cpg_file.write('UTF-8')

    # Upload post-processed attribute table and cpg to GCS
    print('Uploading attribute table and cpg to Google Cloud...')
    start_time = time.time()
    attribute_gcs_output = f'{gcs_base}/rasters_final/{os.path.basename(regime_attribute)}'
    upload_to_gcs(regime_attribute, attribute_gcs_output, storage_client)
    cpg_gcs_output = f'{gcs_base}/rasters_final/{os.path.basename(cpg_output)}'
    upload_to_gcs(cpg_output, cpg_gcs_output, storage_client)
    end_timing(start_time)

#### CREATE COLOR MAPS
####____________________________________________________
print('Writing colormap...')
start_time = time.time()

# Define output file
colormap_name = os.path.splitext(os.path.basename(regime_output))[0] + '.clr'
colormap_output = os.path.join(output_folder, colormap_name)
colormap_gcs_output = f'{gcs_base}/rasters_final/{colormap_name}'

# Remove colormap if it exists
if os.path.exists(colormap_output):
    os.remove(colormap_output)

# Read valid raster values from the attribute table
valid_values = set()
attribute_read = dbf.Table(regime_attribute)
attribute_read.open(mode=dbf.READ_ONLY)
for record in attribute_read:
    valid_values.add(int(record.VALUE))
attribute_read.close()

# Write colormap from color_dictionary for values present in the raster
with open(colormap_output, 'w') as f:
    for value in sorted(color_dictionary.keys()):
        if value in valid_values:
            hex_str = str(color_dictionary[value]).strip().lstrip('#')
            r, g, b = tuple(int(hex_str[i:i + 2], 16) for i in (0, 2, 4))
            f.write(f'{int(value)} {r} {g} {b}\n')
end_timing(start_time)

# Upload colormap to GCS
print('Uploading colormap to Google Cloud...')
start_time = time.time()
upload_to_gcs(colormap_output, colormap_gcs_output, storage_client)
end_timing(start_time)
