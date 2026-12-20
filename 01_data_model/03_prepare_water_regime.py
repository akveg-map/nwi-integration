# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Prepare NWI water regime
# Author: Timm Nawrocki
# Last Updated: 2026-12-20
# Usage: Must be executed in a Python 3.12+ installation. The GDAL memory caches in this script assume a system with 128 gb of RAM.
# Description: "Prepare NWI water regime" extracts the water regime code as the last capitalized letter in the NWI 'ATTRIBUTE' field and converts the water regimes to a raster.
# ---------------------------------------------------------------------------

# Set execution parameters
nodata_value = -128

# Import packages
import os
import time
import collections
import dbf
import numpy as np
import rasterio
from osgeo import gdal
from akutils import *

# Configure GDAL
gdal.UseExceptions()
gdal.SetConfigOption('GDAL_CACHEMAX', '16384')    # 16 GB raster cache
gdal.SetConfigOption('OGR_SQLITE_CACHE', '2048')  # 2 GB SQLite read cache

#### SET UP DIRECTORIES, FILES, AND FIELDS
####____________________________________________________

# Set root directory
drive = 'C:/'
root_folder = 'ACCS_Work'

# Define folder structure
project_folder = os.path.join(drive, root_folder, 'Projects/VegetationEcology/AKVEG_Map/Data')
region_folder = os.path.join(project_folder, 'data_input/region_data')
type_folder = os.path.join(project_folder, 'data_output/veg_types/rasters_final')
ancillary_folder = os.path.join(project_folder, 'data_input/ancillary_data/processed')
wetlands_folder = os.path.join(project_folder, 'data_input/surficial_wetlands')
source_geopackage = os.path.join(wetlands_folder, 'source/AK_geopackage_wetlands.gpkg')

# Define input files and fields
area_input = os.path.join(region_folder, 'AlaskaYukon_CategoricalDomain_v2p1_10m_3338.tif')
type_input = os.path.join(type_folder, 'types_10m_3338.tif')
year_input = os.path.join(wetlands_folder, 'nwi_year_10m_3338.tif')
bioclim_input = os.path.join(ancillary_folder, 'AlaskaYukon_VegetationRegions_10m_3338.tif')
wetlands_input = 'AK_Wetlands'
regime_field = 'water_regime'

# Define intermediate files
regime_intermediate = os.path.join(wetlands_folder, 'water_regime_int_10m_3338.tif')
regime_corrected = os.path.join(wetlands_folder, 'water_regime_corr_10m_3338.tif')

# Define output files
regime_output = os.path.join(wetlands_folder, 'water_regime_10m_3338.tif')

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

# Define AKVEG types to exclude
exclusion_types = np.array(
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
     11, 12, 13, 14, 15, 16,
     53, 54, 55, 61, 62, 63, 64, 65, 66, 71, 72,
     101, 102, 103,
     111, 112, 113, 114, 115, 116, 117, 118, 119, 120,
     131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141,
     151, 152, 153, 154, 155, 161, 162, 163,
     171, 172, 173, 174, 175, 181, 182, 183, 184, 185, 186,
     194, 195,
     281, 282, 283, 284, 291, 292, 293, 294,
     994, 995, 996, 997, 999])

#### CONVERT NWI WATER REGIME TO RASTER
####____________________________________________________
if not os.path.exists(regime_intermediate):
    print(f'Converting NWI water regime to raster...')
    start_time = time.time()

    # Read area bounds
    area_bounds = raster_bounds(area_input)

    # Set output raster options
    rasterize_options = gdal.RasterizeOptions(
        format='GTiff',
        layers=[wetlands_input],
        outputType=gdal.GDT_Int8,
        creationOptions=[
            'COMPRESS=LZW',
            'TILED=YES',
            'BLOCKXSIZE=512',
            'BLOCKYSIZE=512',
            'NUM_THREADS=ALL_CPUS',
            'BIGTIFF=YES'
        ],
        outputBounds=area_bounds,
        outputSRS='EPSG:3338',
        xRes=10,
        yRes=10,
        attribute=regime_field,
        noData=nodata_value,
        initValues=[0],
        allTouched=False
    )

    # Convert NWI water regime to raster directly from the GDB
    raster_ds = gdal.Rasterize(regime_intermediate, source_geopackage, options=rasterize_options)
    raster_ds = None
    end_timing(start_time)

#### CORRECT NWI WATER REGIME USING AKVEG TYPES
####____________________________________________________
if not os.path.exists(regime_corrected):
    print(f'Correcting NWI water regime...')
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
    type_raster = rasterio.open(type_input)
    year_raster = rasterio.open(year_input)
    bioclim_raster = rasterio.open(bioclim_input)
    regime_raster = rasterio.open(regime_intermediate)

    # Correct NWI water regime
    with rasterio.open(regime_corrected, 'w', **output_profile) as dst:
        # Find number of raster blocks
        window_list = [window for _, window in dst.block_windows(1)]
        total_windows = len(window_list)
        count, progress = 1, 0

        # Iterate processing through raster blocks
        for window in window_list:

            # Load area block
            area_block = area_raster.read(1, window=window, masked=False)

            # Compute bounds of the current output window
            window_bounds = rasterio.windows.bounds(window, area_raster.transform)

            # Load raster blocks
            type_block = read_raster_block(type_raster, window_bounds)
            year_block = read_raster_block(year_raster, window_bounds)
            bioclim_block = read_raster_block(bioclim_raster, window_bounds)
            regime_block = read_raster_block(regime_raster, window_bounds)

            # Set no data to zero
            raster_block = np.where(regime_block == nodata_value, 0, regime_block)

            # Remove mesic types
            raster_block = np.where(
                (raster_block != 0) & (np.isin(type_block, exclusion_types)),
                nodata_value, raster_block)

            # Remove image years prior to 2000
            raster_block = np.where(
                (year_block < 2000) & (bioclim_block != 8),
                nodata_value, raster_block)

            # Omit rare water regimes
            raster_block = np.where(np.isin(raster_block, [7, 9, 10, 17]), nodata_value, raster_block)

            # Enforce study area boundary
            raster_block = np.where(area_block == 1, raster_block, nodata_value)

            # Write results
            dst.write(raster_block.astype('int8'), 1, window=window)

            # Report progress
            count, progress = raster_block_progress(100, len(window_list), count, progress)
    end_timing(start_time)

    # Close rasters
    for raster in [area_raster, type_raster, year_raster, bioclim_raster, regime_raster]:
        raster.close()

#### CONVERT NWI WATER REGIME TO COG
####____________________________________________________
if not os.path.exists(regime_output):
    print('Converting raster to cloud-optimized geotiff...')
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
    cog_ds = gdal.Translate(regime_output, regime_corrected, options=cog_options)
    cog_ds = None
    end_timing(start_time)

#### BUILD RASTER ATTRIBUTE TABLE
####____________________________________________________

# Specify attribute table file path
attribute_output = regime_output + '.vat.dbf'
if os.path.exists(attribute_output):
    os.remove(attribute_output)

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
    attribute_output,
    'VALUE N(10,0); COUNT N(20,0); WTR_RGM C(10); TIDAL L; DESCRIPTION C(254)',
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
