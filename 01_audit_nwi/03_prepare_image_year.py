# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Prepare NWI image year
# Author: Timm Nawrocki
# Last Updated: 2026-12-21
# Usage: Must be executed in a Python 3.12+ installation.
# Description: "Prepare NWI image year" converts the image year field from the NWI Alaska metadata layer to a raster.
# ---------------------------------------------------------------------------

# Set execution parameters
nodata_value = -32768

# Import packages
import os
import time
import dbf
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

#### BUILD RASTER ATTRIBUTE TABLE
####____________________________________________________

# Specify attribute table and codepage file paths
year_attribute = year_output + '.vat.dbf'
cpg_output = year_output + '.vat.cpg'

# Create attribute table if it does not already exist
if not os.path.exists(year_attribute):
    # Compute value histogram across the full Int16 range
    print('Building value histogram...')
    start_time = time.time()
    hist_ds = gdal.Open(year_output, gdal.GA_ReadOnly)
    year_band = hist_ds.GetRasterBand(1)
    hist = year_band.GetHistogram(
        min=-32768.5,
        max=32767.5,
        buckets=65536,
        include_out_of_range=False,
        approx_ok=False,
        callback=gdal.TermProgress_nocb
    )
    year_band = None
    hist_ds = None

    # Map Int16 histogram bins (-32768..32767) to counts, excluding nodata and zero-count values
    value_counts = {
        val: int(cnt)
        for val, cnt in zip(range(-32768, 32768), hist)
        if cnt > 0 and val != nodata_value
    }

    # Raise error for empty output
    if not value_counts:
        raise RuntimeError('Raster contains no valid data.')

    # Convert dictionary keys to sorted list
    print('Building raster attribute table...')
    unique_values = sorted(value_counts.keys())

    # Define DBF table fields
    attribute_table = dbf.Table(
        year_attribute,
        'VALUE N(10,0); COUNT N(15,0)',
        codepage='utf8'
    )

    # Write attribute table
    attribute_table.open(mode=dbf.READ_WRITE)
    for value in unique_values:
        pixel_count = value_counts[value]

        # Append the row matching the DBF field definition sequence
        attribute_table.append((
            int(value),
            int(pixel_count)
        ))
    attribute_table.close()
    end_timing(start_time)

    # Create a .cpg file to guarantee ArcGIS Pro reads the encoding correctly
    with open(cpg_output, 'w') as cpg_file:
        cpg_file.write('UTF-8')

    # Upload attribute table and cpg to GCS
    print('Uploading attribute table and cpg to Google Cloud...')
    start_time = time.time()
    attribute_gcs_output = f'{gcs_base}/source_data/{os.path.basename(year_attribute)}'
    upload_to_gcs(year_attribute, attribute_gcs_output, storage_client)
    cpg_gcs_output = f'{gcs_base}/source_data/{os.path.basename(cpg_output)}'
    upload_to_gcs(cpg_output, cpg_gcs_output, storage_client)
    end_timing(start_time)
