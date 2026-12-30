# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Rasterize NWI water regime
# Author: Timm Nawrocki
# Last Updated: 2026-12-20
# Usage: Must be executed in a Python 3.12+ installation.
# Description: "Rasterize NWI water regime" extracts the water regime code as the last capitalized letter in the NWI 'ATTRIBUTE' field and converts the water regimes to a raster using 10 km tiles.
# ---------------------------------------------------------------------------

# Set execution parameters
processors = 20
processor = 1
nodata_value = -128

# Import packages
import os
import re
import time
import math
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from google.cloud import storage
from akutils import *

# Initialize GCS client
storage_client = storage.Client()

#### SET UP DIRECTORIES, FILES, AND FIELDS
####____________________________________________________

# Set root directory
drive = '/home'
root_folder = 'twnawrocki'

# Define folder structure
region_folder = os.path.join(drive, root_folder, 'data_input/region_data')
source_folder = os.path.join(drive, root_folder, 'data_input/source_data')
tile_folder = os.path.join(drive, root_folder, 'data_input/source_tiles')

# Define input geopackages
region_geopackage = os.path.join(region_folder, 'region_data_3338.gpkg')
source_geopackage = os.path.join(source_folder, 'AK_geopackage_wetlands.gpkg')

# Define input files and fields
area_input = os.path.join(region_folder, 'alaska_domain_v2p1_10m_3338.tif')
domain_input = 'alaska_domain_v2p1_3338'
grid_input = 'tiles_010_v2p1_3338'
wetlands_input = 'AK_Wetlands'
attribute_field = 'ATTRIBUTE'

# Define Cowardin water regime lookup (letter_code -> integer value)
regime_dict = {
    'A': 1,  'B': 2,  'C': 3,  'D': 4,  'E': 5,
    'F': 6,  'G': 7,  'H': 8,  'J': 9,  'K': 10,
    'L': 11, 'M': 12, 'N': 13, 'P': 14, 'Q': 15,
    'R': 16, 'S': 17, 'T': 18, 'V': 19
}

# Compile regex to extract the water regime code
regime_pattern = re.compile(
    r'^[MERLP][1-5]?[A-Z]{2}[1-7]?(?:/(?:[A-Z]{2}[1-7]?|[1-7]))?([A-HJ-NP-TV])[a-z0-9]*$'
)
attr_cache = {}

#### IDENTIFY PREDICTION GRIDS
####____________________________________________________

# Read region data
domain_data = gpd.read_file(region_geopackage, layer=domain_input, engine='pyogrio')
grid_data = gpd.read_file(region_geopackage, layer=grid_input, engine='pyogrio')

# Restrict the prediction grid to tiles intersecting the map domain
grid_subset = gpd.sjoin(grid_data, domain_data, how='inner', predicate='intersects')
grid_list = grid_subset['grid_code'].unique().tolist()

# Partition grid list for spatially parallel processing
grid_chunks = np.array_split(grid_list, processors)
grid_list = grid_chunks[processor - 1].tolist()

# Create final grid data
grid_data = grid_data[grid_data['grid_code'].isin(grid_list)]
print(f'Rasterizing {len(grid_data)} grids...')

#### CONVERT NWI WATER REGIME TO RASTER
####____________________________________________________

# Define grid alignment and pixel resolution from area_input
with rasterio.open(area_input) as area_raster:
    area_transform = area_raster.transform
align_x = area_transform[2]
align_y = area_transform[5]
res_x = area_transform[0]
res_y = abs(area_transform[4])

# Fetch existing tile names from GCS once before the loop
existing_blobs = {
    blob.name for blob in storage_client.list_blobs('akveg-data', prefix='wetlands_v2p1/source_tiles/')
}

# Export water regime raster for each grid in grid list
grid_count = 1
for index, row in grid_data.iterrows():
    # Define grid code
    grid = row['grid_code']

    # Define output paths
    regime_output = os.path.join(tile_folder, f'regime_{grid}_10m_3338.tif')
    blob_name = f'wetlands_v2p1/source_tiles/regime_{grid}_10m_3338.tif'
    gcs_output = f'gs://akveg-data/{blob_name}'

    # Create output raster if it does not already exist in GCS
    if blob_name not in existing_blobs:
        print(f'Compiling raster for {grid} ({grid_count} of {len(grid_list)})...')
        start_time = time.time()

        # Define snapped processing bounds aligned to area_input
        geometry_processing = row['geometry'].buffer(20)
        left_processing, bottom_processing, right_processing, top_processing = geometry_processing.bounds
        left_processing = align_x + math.floor((left_processing - align_x) / res_x) * res_x
        bottom_processing = align_y + math.floor((bottom_processing - align_y) / res_y) * res_y
        right_processing = align_x + math.ceil((right_processing - align_x) / res_x) * res_x
        top_processing = align_y + math.ceil((top_processing - align_y) / res_y) * res_y
        tile_bounds = (left_processing, bottom_processing, right_processing, top_processing)

        # Calculate raster dimensions and affine transform for current tile
        width = int(round((right_processing - left_processing) / res_x))
        height = int(round((top_processing - bottom_processing) / res_y))
        tile_transform = from_bounds(
            left_processing, bottom_processing, right_processing, top_processing, width, height
        )

        # Read only NWI polygons intersecting the tile bounding box via the spatial index
        wetlands_tile = gpd.read_file(
            source_geopackage,
            layer=wetlands_input,
            bbox=tile_bounds,
            columns=[attribute_field],
            engine='pyogrio'
        )

        # Filter out any null geometries
        wetlands_tile = wetlands_tile[wetlands_tile.geometry.notnull()]

        # Map ATTRIBUTE codes to integer water_regime values in memory and rasterize
        if len(wetlands_tile) > 0:
            for attr in wetlands_tile[attribute_field].dropna().unique():
                if attr not in attr_cache:
                    match = regime_pattern.search(str(attr))
                    attr_cache[attr] = regime_dict.get(match.group(1), nodata_value) if match else nodata_value
            regime_vals = (wetlands_tile[attribute_field]
                           .map(attr_cache)
                           .fillna(nodata_value)
                           .astype(np.int8))
            shapes = zip(wetlands_tile.geometry, regime_vals)
            regime_array = rasterize(
                shapes=shapes,
                out_shape=(height, width),
                transform=tile_transform,
                fill=0,
                all_touched=False,
                dtype=np.int8
            )
        else:
            regime_array = np.zeros((height, width), dtype=np.int8)

        # Write output GeoTIFF
        with rasterio.open(
            regime_output,
            'w',
            driver='GTiff',
            height=height,
            width=width,
            count=1,
            dtype='int8',
            crs='EPSG:3338',
            transform=tile_transform,
            nodata=nodata_value,
            compress='lzw',
            tiled=True,
            blockxsize=512,
            blockysize=512
        ) as dst:
            dst.write(regime_array, 1)

        # Upload to Google Cloud Storage and remove local copy to save VM disk space
        print('Uploading raster dataset to Google Cloud Storage...')
        upload_to_gcs(regime_output, gcs_output, storage_client)
        os.remove(regime_output)
        end_timing(start_time)
    else:
        print(f'{grid} already exists.')

    # Increase count
    grid_count += 1

# Create and upload finished marker file
print('Writing final output message...')
finished_output = os.path.join(tile_folder, f'Regime_Finished.txt')
with open(finished_output, 'w') as file:
    file.write('finished')
gcs_finished = f'gs://akveg-data/wetlands_v2p1/source_tiles/Regime_Finished.txt'
upload_to_gcs(finished_output, gcs_finished, storage_client)
print('Processing finished.')
