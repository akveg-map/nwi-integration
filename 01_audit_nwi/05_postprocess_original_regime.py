# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Postprocess NWI water regime
# Author: Timm Nawrocki
# Last Updated: 2026-12-30
# Usage: Must be executed in a Python 3.12+ installation.
# Description: "Postprocess NWI water regime" merges all of the rasterized water regime tiles into an full water regime raster covering all NWI data and a post-2013 water covering just the modern NWI data.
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
source_folder = os.path.join(drive, root_folder, 'data_input/source_data')
tile_folder = os.path.join(drive, root_folder, 'data_input/source_tiles')

# Define input files and fields
area_input = os.path.join(region_folder, 'alaska_domain_v2p1_10m_3338.tif')
year_input = os.path.join(source_folder, 'nwi_year_10m_3338.tif')

# Define intermediate files
vrt_intermediate = os.path.join(source_folder, 'water_regime_int_10m_3338.vrt')
original_corrected = os.path.join(source_folder, 'nwi_water_regime_corr_10m_3338.tif')
post2013_corrected = os.path.join(source_folder, 'nwi_water_regime_post2013_corr_10m_3338.tif')

# Define output files
original_output = os.path.join(source_folder, 'nwi_water_regime_original_10m_3338.tif')
post2013_output = os.path.join(source_folder, 'nwi_water_regime_post2013_10m_3338.tif')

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
    # Ensure tile download folder exists
    os.makedirs(tile_folder, exist_ok=True)

    # Identify all raster tiles in target folder on Google Cloud Storage
    raster_tiles = gcs_list_files(f'{gcs_base}/source_tiles', storage_client, extension='.tif')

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
        raster_file = os.path.join(tile_folder, file_name)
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
    input_files = glob.glob(f'{tile_folder}/*.tif')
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

#### CORRECT ORIGINAL NWI WATER REGIME
####____________________________________________________
if not os.path.exists(original_corrected):
    print('Correcting original NWI water regime...')
    start_time = time.time()

    # Prepare output data profile
    area_raster = rasterio.open(area_input)
    output_profile = area_raster.profile.copy()
    output_profile.update({
        'count': 1,
        'nodata': nodata_value,
        'dtype': 'int8',
        'compress': 'lzw',
        'bigtiff': 'YES',
        'tiled': True,
        'blockxsize': 512,
        'blockysize': 512
    })

    # Prepare raster data
    regime_raster = rasterio.open(vrt_intermediate)
    year_raster = rasterio.open(year_input)

    # Correct original NWI water regime
    with rasterio.open(original_corrected, 'w', **output_profile) as dst:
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
                dst.write(np.full(area_block.shape, nodata_value, dtype='int8'), 1, window=window)
                count, progress = raster_block_progress(100, total_windows, count, progress)
                continue

            # Compute bounds of the current output window
            window_bounds = rasterio.windows.bounds(window, area_raster.transform)

            # Load raster blocks
            regime_block = read_raster_block(regime_raster, window_bounds)
            year_block = read_raster_block(year_raster, window_bounds)

            # Set image year of 0 or nodata to nodata
            raster_block = np.where(
                (year_block == 0) | (year_block == -32768),
                nodata_value, regime_block)

            # Enforce study area boundary
            raster_block = np.where(area_block == 1, raster_block, nodata_value)

            # Write results
            dst.write(raster_block.astype('int8'), 1, window=window)

            # Report progress
            count, progress = raster_block_progress(100, total_windows, count, progress)
    end_timing(start_time)

    # Close rasters
    for raster in [area_raster, regime_raster, year_raster]:
        raster.close()

#### CONVERT ORIGINAL NWI WATER REGIME TO COG
####____________________________________________________
if not os.path.exists(original_output):
    print('Converting original raster to cloud-optimized geotiff...')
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
    cog_ds = gdal.Translate(original_output, original_corrected, options=cog_options)
    cog_ds = None
    end_timing(start_time)

    # Upload post-processed raster to GCS
    print('Uploading original cloud-optimized geotiff to Google Cloud...')
    start_time = time.time()
    original_gcs_output = f'{gcs_base}/source_data/{os.path.basename(original_output)}'
    upload_to_gcs(original_output, original_gcs_output, storage_client)
    end_timing(start_time)

#### BUILD ORIGINAL RASTER ATTRIBUTE TABLE
####____________________________________________________

# Specify attribute table file path
original_attribute = original_output + '.vat.dbf'

# Create original attribute table if it does not already exist
if not os.path.exists(original_attribute):
    # Define new collection counter
    value_counts = collections.Counter()

    # Read raster blocks to build attribute values and counts
    print('Building original value histogram...')
    start_time = time.time()
    with rasterio.open(original_output) as regime_raster:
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
        raise RuntimeError('Original raster contains no valid data.')

    # Convert counter to sorted list
    print('Building original raster attribute table...')
    unique_values = sorted(value_counts.keys())

    # Define DBF table fields ('L' = Boolean/Logical)
    attribute_table = dbf.Table(
        original_attribute,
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
    cpg_output = original_output + '.vat.cpg'
    with open(cpg_output, 'w') as cpg_file:
        cpg_file.write('UTF-8')

    # Upload post-processed attribute table and cpg to GCS
    print('Uploading original attribute table and cpg to Google Cloud...')
    start_time = time.time()
    attribute_gcs_output = f'{gcs_base}/source_data/{os.path.basename(original_attribute)}'
    upload_to_gcs(original_attribute, attribute_gcs_output, storage_client)
    cpg_gcs_output = f'{gcs_base}/source_data/{os.path.basename(cpg_output)}'
    upload_to_gcs(cpg_output, cpg_gcs_output, storage_client)
    end_timing(start_time)

#### CORRECT POST-2013 NWI WATER REGIME
####____________________________________________________
if not os.path.exists(post2013_corrected):
    print('Correcting post-2013 NWI water regime...')
    start_time = time.time()

    # Prepare output data profile
    area_raster = rasterio.open(area_input)
    output_profile = area_raster.profile.copy()
    output_profile.update({
        'count': 1,
        'nodata': nodata_value,
        'dtype': 'int8',
        'compress': 'lzw',
        'bigtiff': 'YES',
        'tiled': True,
        'blockxsize': 512,
        'blockysize': 512
    })

    # Prepare raster data
    regime_raster = rasterio.open(vrt_intermediate)
    year_raster = rasterio.open(year_input)

    # Correct post-2013 NWI water regime
    with rasterio.open(post2013_corrected, 'w', **output_profile) as dst:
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
                dst.write(np.full(area_block.shape, nodata_value, dtype='int8'), 1, window=window)
                count, progress = raster_block_progress(100, total_windows, count, progress)
                continue

            # Compute bounds of the current output window
            window_bounds = rasterio.windows.bounds(window, area_raster.transform)

            # Load raster blocks
            regime_block = read_raster_block(regime_raster, window_bounds)
            year_block = read_raster_block(year_raster, window_bounds)

            # Set image year less than 2013 to nodata
            raster_block = np.where(
                year_block < 2013,
                nodata_value, regime_block)

            # Enforce study area boundary
            raster_block = np.where(area_block == 1, raster_block, nodata_value)

            # Write results
            dst.write(raster_block.astype('int8'), 1, window=window)

            # Report progress
            count, progress = raster_block_progress(100, total_windows, count, progress)
    end_timing(start_time)

    # Close rasters
    for raster in [area_raster, regime_raster, year_raster]:
        raster.close()

#### CONVERT POST-2013 NWI WATER REGIME TO COG
####____________________________________________________
if not os.path.exists(post2013_output):
    print('Converting post-2013 raster to cloud-optimized geotiff...')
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
    cog_ds = gdal.Translate(post2013_output, post2013_corrected, options=cog_options)
    cog_ds = None
    end_timing(start_time)

    # Upload post-processed raster to GCS
    print('Uploading post-2013 cloud-optimized geotiff to Google Cloud...')
    start_time = time.time()
    post2013_gcs_output = f'{gcs_base}/source_data/{os.path.basename(post2013_output)}'
    upload_to_gcs(post2013_output, post2013_gcs_output, storage_client)
    end_timing(start_time)

#### BUILD POST-2013 RASTER ATTRIBUTE TABLE
####____________________________________________________

# Specify attribute table file path
post2013_attribute = post2013_output + '.vat.dbf'

# Create post-2013 attribute table if it does not already exist
if not os.path.exists(post2013_attribute):
    # Define new collection counter
    value_counts = collections.Counter()

    # Read raster blocks to build attribute values and counts
    print('Building post-2013 value histogram...')
    start_time = time.time()
    with rasterio.open(post2013_output) as regime_raster:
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
        raise RuntimeError('Post-2013 raster contains no valid data.')

    # Convert counter to sorted list
    print('Building post-2013 raster attribute table...')
    unique_values = sorted(value_counts.keys())

    # Define DBF table fields ('L' = Boolean/Logical)
    attribute_table = dbf.Table(
        post2013_attribute,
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
    cpg_output = post2013_output + '.vat.cpg'
    with open(cpg_output, 'w') as cpg_file:
        cpg_file.write('UTF-8')

    # Upload post-processed attribute table and cpg to GCS
    print('Uploading post-2013 attribute table and cpg to Google Cloud...')
    start_time = time.time()
    attribute_gcs_output = f'{gcs_base}/source_data/{os.path.basename(post2013_attribute)}'
    upload_to_gcs(post2013_attribute, attribute_gcs_output, storage_client)
    cpg_gcs_output = f'{gcs_base}/source_data/{os.path.basename(cpg_output)}'
    upload_to_gcs(cpg_output, cpg_gcs_output, storage_client)
    end_timing(start_time)

#### CREATE COLOR MAPS
####____________________________________________________

# Define colormap targets paired with their raster attribute tables
colormap_targets = [
    ('original', original_attribute, os.path.splitext(original_output)[0] + '.clr'),
    ('post-2013', post2013_attribute, os.path.splitext(post2013_output)[0] + '.clr')
]

# Generate and upload a .clr colormap for each raster
for label, attribute_path, colormap_path in colormap_targets:
    print(f'Writing {label} colormap...')
    start_time = time.time()

    # Remove existing colormap if it exists
    if os.path.exists(colormap_path):
        os.remove(colormap_path)

    # Read valid raster values from the attribute table
    valid_values = set()
    attribute_read = dbf.Table(attribute_path)
    attribute_read.open(mode=dbf.READ_ONLY)
    for record in attribute_read:
        valid_values.add(int(record.VALUE))
    attribute_read.close()

    # Write Esri ASCII colormap from color_dictionary for values present in the raster
    with open(colormap_path, 'w') as f:
        for value in sorted(color_dictionary.keys()):
            if value in valid_values:
                hex_str = str(color_dictionary[value]).strip().lstrip('#')
                r, g, b = tuple(int(hex_str[i:i + 2], 16) for i in (0, 2, 4))
                f.write(f'{int(value)} {r} {g} {b}\n')
    end_timing(start_time)

    # Upload colormap to GCS
    print(f'Uploading {label} colormap to Google Cloud...')
    start_time = time.time()
    colormap_gcs = f'{gcs_base}/source_data/{os.path.basename(colormap_path)}'
    upload_to_gcs(colormap_path, colormap_gcs, storage_client)
    end_timing(start_time)
