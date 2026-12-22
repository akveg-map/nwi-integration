# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Prepare NWI image year
# Author: Timm Nawrocki
# Last Updated: 2026-12-20
# Usage: Must be executed in a Python 3.12+ installation.
# Description: "Prepare NWI image year" converts the image year field from the NWI Alaska metadata layer to a raster.
# ---------------------------------------------------------------------------

# Set execution parameters
nodata_value = -32768

# Import packages
import os
import time
from osgeo import gdal
from google.cloud import storage
from akutils import *

# Initialize GCS client
storage_client = storage.Client()

# Configure GDAL
gdal.UseExceptions()
gdal.SetConfigOption('GDAL_CACHEMAX', '2048')    # 2 GB raster cache
gdal.SetConfigOption('OGR_SQLITE_CACHE', '512')  # 512 MB SQLite read cache

#### SET UP DIRECTORIES, FILES, AND FIELDS
####____________________________________________________

# Define GCS base name
gcs_base = 'gs://akveg-data/wetlands_v2p1'

# Define final GCS path for the output
output_name = 'nwi_year_10m_3338.tif'
final_gcs_output = f'{gcs_base}/source_data/{output_name}'

# Set root directory
drive = '/home'
root_folder = 'twnawrocki'

# Define folder structure
region_folder = os.path.join(drive, root_folder, 'data_input/region_data')
source_folder = os.path.join(drive, root_folder, 'data_input/source_data')
source_geopackage = os.path.join(source_folder, 'AK_geopackage_wetlands.gpkg')

# Define input files
area_input = os.path.join(region_folder, 'alaska_domain_v2p1_10m_3338.tif')
metadata_input = 'AK_Wetlands_Project_Metadata'
year_field = 'IMAGE_YR'

# Define intermediate files
year_intermediate = os.path.join(source_folder, 'nwi_year_int_10m_3338.tif')

# Define output files
year_output = os.path.join(source_folder, output_name)

#### CONVERT NWI YEAR TO RASTER
####____________________________________________________

# Read area bounds
area_bounds = raster_bounds(area_input)

# Set output raster options
rasterize_options = gdal.RasterizeOptions(
    format='GTiff',
    layers=[metadata_input],
    outputType=gdal.GDT_Int16,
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
    attribute=year_field,
    noData=nodata_value,
    initValues=[nodata_value],
    allTouched=False
)

# Convert nwi year to raster
if not os.path.exists(year_intermediate):
    print('Converting NWI year to raster...')
    start_time = time.time()
    raster_ds = gdal.Rasterize(year_intermediate, source_geopackage, options=rasterize_options)
    raster_ds = None
    end_timing(start_time)

#### CONVERT NWI YEAR TO COG
####____________________________________________________

# Set translation options for GDAL COG driver
cog_options = gdal.TranslateOptions(
    format='COG',
    creationOptions=[
        'COMPRESS=DEFLATE',
        'PREDICTOR=YES',
        'BLOCKSIZE=512',
        'NUM_THREADS=ALL_CPUS',
        'BIGTIFF=YES',
        'RESAMPLING=NEAREST',
        'OVERVIEW_RESAMPLING=MODE'
    ]
)

# Translate raster to cloud-optimized geotiff
print('Converting raster to cloud-optimized geotiff...')
start_time = time.time()
cog_ds = gdal.Translate(year_output, year_intermediate, options=cog_options)
cog_ds = None
end_timing(start_time)

# Remove intermediate datasets
if os.path.exists(year_intermediate):
    os.remove(year_intermediate)

# Upload post-processed raster to GCS
print('Uploading cloud-optimized geotiff to Google Cloud...')
start_time = time.time()
upload_to_gcs(year_output, final_gcs_output, storage_client)
end_timing(start_time)
