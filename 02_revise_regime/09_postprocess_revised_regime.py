# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Postprocess predicted regime
# Author: Timm Nawrocki
# Last Updated: 2026-12-30
# Usage: Must be executed in a Python 3.12+ installation.
# Description: "Postprocess predicted regime" conducts the post-processing smoothing and spatial filtering before merging all raster tiles into a single cloud-optimized geotiff.
# ---------------------------------------------------------------------------

# Define execution parameters
processors = 24
processor = 1
nodata_value = -128
mmu_pixels = 40

# Initialize environment
import os
os.environ['GDAL_CACHEMAX'] = '1024'
os.environ['GDAL_MAX_DATASET_POOL_SIZE'] = '450'

# Import packages
import math
import time
import numpy as np
import geopandas as gpd
import rasterio
from rasterio import features
from google.cloud import storage
from akutils import *

# Initialize GCS client
storage_client = storage.Client()

#### SET UP DIRECTORIES, FILES, AND FIELDS
####____________________________________________________

# Define GCS base paths
gcs_base = 'gs://akveg-data/wetlands_v2p1'
gcs_post_base = f'{gcs_base}/regime_post'

# Set root directory
drive = '/home'
root_folder = 'twnawrocki'

# Define folder structure
region_folder = os.path.join(drive, root_folder, 'data_input/region_data')
region_geopackage = os.path.join(region_folder, 'region_data_3338.gpkg')
ancillary_folder = os.path.join(drive, root_folder, 'data_input/ancillary_data')
foliar_folder = os.path.join(drive, root_folder, 'data_input/foliar_data')
tile_folder = os.path.join(drive, root_folder, 'data_output/regime_gridded')
post_folder = os.path.join(drive, root_folder, 'data_output/regime_post')
output_folder = os.path.join(drive, root_folder, 'data_output/rasters_final')

# Define input files and fields
area_input = os.path.join(region_folder, 'alaska_domain_v2p1_10m_3338.tif')
vrt_input = os.path.join(output_folder, 'water_regime_pre_10m_3338.vrt')
wetgram_input = os.path.join(foliar_folder, 'wetgram_dst_10m_3338.tif')
coast_input = os.path.join(ancillary_folder, 'range_coast_10m_3338.tif')
type_input = os.path.join(ancillary_folder, 'types_10m_3338.tif')
grid_layer = 'tiles_010_v2p1_3338'
domain_layer = 'alaska_domain_v2p1_3338'

#### IDENTIFY PREDICTION GRIDS
####____________________________________________________
print('Identifying prediction grids...')
start_time = time.time()

# Read domain and 10 km processing grid
domain_data = gpd.read_file(region_geopackage, layer=domain_layer, engine='pyogrio')
grid_data = gpd.read_file(
    region_geopackage,
    layer=grid_layer,
    columns=['grid_code'],
    engine='pyogrio',
    use_arrow=True
)
grid_data['grid_code'] = grid_data['grid_code'].astype(str)

# Restrict to full, intact 10 km grid tiles intersecting the map domain
grid_subset = gpd.sjoin(grid_data, domain_data, how='inner', predicate='intersects')
grid_list = sorted(grid_subset['grid_code'].unique().tolist())

# Override grid list for test purposes (uncomment lines below)
# target_grids = ['AK010H193V063', 'AK010H187V052', 'AK010H253V049', 'AK010H266V061', 'AK010H181V118', 'AK010H211V004', 'AK010H208V015', 'AK010H258V101']
# grid_list = [code for code in grid_list if code in target_grids]

# Partition 10 km blocks across processors
grid_chunks = np.array_split(grid_list, processors)
grid_list = grid_chunks[processor - 1].tolist()

# Filter grid geometries to the assigned processor chunk
grid_data = (
    grid_data[grid_data['grid_code'].isin(grid_list)]
    .drop_duplicates(subset=['grid_code'])
    .sort_values('grid_code')
    .reset_index(drop=True)
)
print(f'\tProcessor {processor} of {processors} assigned {len(grid_data):,} grid(s).')
end_timing(start_time)

#### POST-PROCESS PREDICTION GRIDS
####____________________________________________________

# Open input rasters
area_raster = rasterio.open(area_input)
regime_raster = rasterio.open(vrt_input)
wetgram_raster = rasterio.open(wetgram_input)
coast_raster = rasterio.open(coast_input)
type_raster = rasterio.open(type_input)

# Define grid alignment and pixel resolution from area_input
area_transform = area_raster.transform
align_x = area_transform[2]
align_y = area_transform[5]
res_x = area_transform[0]
res_y = abs(area_transform[4])
wetgram_nodata = wetgram_raster.nodata

# Post-process water regime for each assigned grid
for grid_count, (_, row) in enumerate(grid_data.iterrows(), start=1):
    # Define grid code and output paths
    grid = row['grid_code']
    output_name = f'water_regime_post_{grid}_10m_3338.tif'
    regime_output = os.path.join(post_folder, output_name)
    gcs_output = f'{gcs_post_base}/{output_name}'

    # Create output raster if it does not already exist in GCS
    if not gcs_blob_exists(gcs_output, storage_client):
        print(f'Post-processing {grid} ({grid_count} of {len(grid_data)})...')
        start_time = time.time()

        # Define snapped processing bounds (5 km buffer) aligned to area_input
        geometry_processing = row['geometry'].buffer(5000)
        left_processing, bottom_processing, right_processing, top_processing = geometry_processing.bounds
        left_processing = align_x + math.floor((left_processing - align_x) / res_x) * res_x
        bottom_processing = align_y + math.floor((bottom_processing - align_y) / res_y) * res_y
        right_processing = align_x + math.ceil((right_processing - align_x) / res_x) * res_x
        top_processing = align_y + math.ceil((top_processing - align_y) / res_y) * res_y
        window_processing = (left_processing, bottom_processing, right_processing, top_processing)

        # Define snapped export bounds (20 m overlap buffer) aligned to area_input
        geometry_export = row['geometry'].buffer(20)
        left_export, bottom_export, right_export, top_export = geometry_export.bounds
        left_export = align_x + math.floor((left_export - align_x) / res_x) * res_x
        bottom_export = align_y + math.floor((bottom_export - align_y) / res_y) * res_y
        right_export = align_x + math.ceil((right_export - align_x) / res_x) * res_x
        top_export = align_y + math.ceil((top_export - align_y) / res_y) * res_y

        # Define output transform, dimensions, and crop offsets from processing buffer
        dst_transform = rasterio.transform.from_origin(left_export, top_export, res_x, res_y)
        dst_width = int(round((right_export - left_export) / res_x))
        dst_height = int(round((top_export - bottom_export) / res_y))
        col_offset = int(round((left_export - left_processing) / res_x))
        row_offset = int(round((top_processing - top_export) / res_y))

        # Define output profile
        output_profile = {
            'driver': 'GTiff',
            'height': dst_height,
            'width': dst_width,
            'count': 1,
            'dtype': 'int8',
            'crs': 'EPSG:3338',
            'transform': dst_transform,
            'nodata': nodata_value,
            'compress': 'lzw',
            'tiled': True,
            'blockxsize': 512,
            'blockysize': 512
        }

        # Post-process water regime and write cropped export tile
        with rasterio.open(regime_output, 'w', **output_profile) as dst:
            # Load raster data
            area_data = read_raster_block(
                area_raster, window_processing, band_idx=1, fill_value=0)
            regime_data = read_raster_block(
                regime_raster, window_processing, band_idx=1, fill_value=nodata_value)
            wetgram_data = read_raster_block(wetgram_raster, window_processing, band_idx=1)
            coast_data = read_raster_block(coast_raster, window_processing, band_idx=1)
            type_data = read_raster_block(type_raster, window_processing, band_idx=1)

            # Correct infrastructure and agriculture to non-wetland
            regime_data = np.where(
                (np.isin(type_data, [994, 996, 997])),
                0, regime_data)

            # Correct water regime for flood-dependent graminoids
            regime_data = np.where(
                (np.isin(regime_data, [0, 1])) & (wetgram_data >= 50),
                3, regime_data)
            regime_data = np.where(
                (np.isin(regime_data, [2, 4])) & (wetgram_data >= 50),
                5, regime_data)

            # Split freshwater-tidal based on tidal zone
            regime_data = np.where(
                (regime_data == 3) & (coast_data == 1),
                16, regime_data)
            regime_data = np.where(
                (regime_data == 1) & (coast_data == 1),
                17, regime_data)
            regime_data = np.where(
                (regime_data == 6) & (coast_data == 1),
                18, regime_data)

            # Apply first minimum mapping unit sieve restricted to valid in-domain pixels
            print('\tApplying size threshold...')
            sieve_data = features.sieve(regime_data.astype(np.int16), size=mmu_pixels, connectivity=8)
            sieve_data = features.sieve(sieve_data, size=mmu_pixels, connectivity=4)
            sieve_data = features.sieve(sieve_data, size=mmu_pixels, connectivity=4)

            # Generalize the raster shapes with majority filter
            print('\tApplying majority filter...')
            filter_data = apply_smoothing_filter(sieve_data, window_size=9, iterations=1)
            filter_data = apply_smoothing_filter(filter_data, window_size=5, iterations=3)

            # Apply second minimum mapping unit sieve restricted to valid in-domain pixels
            print('\tApplying size threshold...')
            sieve_data = features.sieve(filter_data.astype(np.int16), size=mmu_pixels, connectivity=8)

            # Enforce study area boundary and crop to export extent
            export_data = np.where(area_data == 1, sieve_data, nodata_value)
            export_data = export_data[
                row_offset:row_offset + dst_height,
                col_offset:col_offset + dst_width
            ]

            # Write results
            dst.write(export_data.astype(np.int8), 1)

        # Upload post-processed tile to Google Cloud Storage
        print('\tUploading raster dataset to Google Cloud Storage...')
        upload_to_gcs(regime_output, gcs_output, storage_client)

        # Remove post-processed tile if it exists
        if os.path.exists(regime_output):
            os.remove(regime_output)
        end_timing(start_time)
    else:
        print(f'{grid} ({grid_count} of {len(grid_data)}) already exists.')

# Close rasters
for raster in [area_raster, regime_raster, wetgram_raster, coast_raster, type_raster]:
    raster.close()

# Create and upload finished marker file
print('Writing final output message...')
finished_output = os.path.join(post_folder, f'{processor:02d}_Finished.txt')
with open(finished_output, 'w') as file:
    file.write('finished')
final_gcs_output = f'{gcs_post_base}/{processor:02d}_Finished.txt'
upload_to_gcs(finished_output, final_gcs_output, storage_client)
os.remove(finished_output)
print('Processing finished.')
