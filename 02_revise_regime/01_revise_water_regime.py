# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Prepare NWI water regime
# Author: Timm Nawrocki
# Last Updated: 2026-12-28
# Usage: Must be executed in a Python 3.12+ installation.
# Description: "Prepare NWI water regime" extracts the water regime code as the last capitalized letter in the NWI 'ATTRIBUTE' field and converts the water regimes to a raster.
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

# Define final GCS path for the output
output_name = 'water_regime_10m_3338.tif'
final_gcs_output = f'{gcs_base}/source_data/{output_name}'

# Set root directory
drive = '/home'
root_folder = 'twnawrocki'

# Define folder structure
region_folder = os.path.join(drive, root_folder, 'data_input/region_data')
ancillary_folder = os.path.join(drive, root_folder, 'data_input/ancillary_data')
cover_folder = os.path.join(drive, root_folder, 'data_input/foliar_data')
source_folder = os.path.join(drive, root_folder, 'data_input/source_data')
tile_folder = os.path.join(drive, root_folder, 'data_input/source_tiles')

# Define input files and fields
area_input = os.path.join(region_folder, 'alaska_domain_v2p1_10m_3338.tif')
type_input = os.path.join(ancillary_folder, 'types_10m_3338.tif')
year_input = os.path.join(source_folder, 'nwi_year_10m_3338.tif')
bioclim_input = os.path.join(ancillary_folder, 'AlaskaYukon_VegetationRegions_10m_3338.tif')
surwater_input = os.path.join(cover_folder, 'water_cvr_10m_3338.tif')
dwwater_input = os.path.join(ancillary_folder, 'dw_water_10m_3338.tif')
dwflooded_input = os.path.join(ancillary_folder, 'dw_flooded_10m_3338.tif')
tidal_input = os.path.join(ancillary_folder, 'range_coast_10m_3338.tif')
peat20_input = os.path.join(ancillary_folder, 'peat_20cm_v1p7_10m_3338.tif')
peat40_input = os.path.join(ancillary_folder, 'peat_40cm_v1p7_10m_3338.tif')
perm200_input = os.path.join(ancillary_folder, 'permafrost_200cm_v1p7_10m_3338.tif')
lichen_input = os.path.join(cover_folder, 'lichen_cvr_10m_3338.tif')
picmar_input = os.path.join(cover_folder, 'picmar_cvr_10m_3338.tif')
feather_input = os.path.join(cover_folder, 'feather_cvr_10m_3338.tif')
bettre_input = os.path.join(cover_folder, 'bettre_cvr_10m_3338.tif')
wetsed_input = os.path.join(cover_folder, 'wetsed_cvr_10m_3338.tif')
mwcalama_input = os.path.join(cover_folder, 'mwcalama_cvr_10m_3338.tif')
ndsalix_input = os.path.join(cover_folder, 'ndsalix_cvr_10m_3338.tif')

# Define intermediate files
vrt_intermediate = os.path.join(source_folder, 'water_regime_int_10m_3338.vrt')
regime_corrected = os.path.join(source_folder, 'water_regime_corr_10m_3338.tif')
original_corrected = os.path.join(source_folder, 'nwi_water_regime_corr_10m_3338.tif')

# Define output files
regime_output = os.path.join(source_folder, 'water_regime_10m_3338.tif')
original_output = os.path.join(source_folder, 'nwi_water_regime_original_10m_3338.tif')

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

# Define AKVEG non-wetland types
mesic_types = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 12, 13, 14, 15, 16,
    53, 54, 55, 61, 62, 63, 64, 65, 71, 72,
    101, 102, 103,
    111, 112, 113, 114, 115, 116, 117, 118, 119, 120,
    131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141,
    151, 152, 153, 154, 155, 161, 162, 163,
    171, 172, 173, 174, 175, 181, 182, 183, 184, 185, 186,
    194, 195,
    281, 282, 283, 284, 291, 292, 293, 294, 997
]

# Define AKVEG wetland types
wet_types = [
    31, 32, 33, 34, 43, 44,
    73, 74, 75, 76, 81, 82, 83,
    91, 92, 93, 94, 95,
    201, 202, 203, 204, 205, 206, 207,
    211, 215, 216, 217, 225, 226, 227, 228,
    241, 242, 243, 244, 252, 254, 261, 262, 263, 264,
    305, 306, 321, 322, 998
]

# Define AKVEG floodplain types
flood_wet_types = [
    23, 84, 85, 86, 87, 88,
    104, 105, 106,
    221, 222, 223, 224,
    311, 312, 313, 314, 315
]
flood_mesic_types = [21, 22, 24, 212, 213, 214]

# Define AKVEG omit types
omit_types = [994, 995, 996, 999]

#### DOWNLOAD RASTER TILES AND PREPARE VRT
####____________________________________________________

# Create vrt if it does not already exist
if not os.path.exists(vrt_intermediate):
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
                # Read the pixel array
                data = src.read(1)
                # Replace erroneous nodata values
                data = np.where(data == current_nodata, nodata_value, data)
                # Write the updated array back to disk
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

#### CORRECT NWI RASTER
####____________________________________________________
if not os.path.exists(regime_corrected):
    print('Revising NWI water regime...')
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
    type_raster = rasterio.open(type_input)
    year_raster = rasterio.open(year_input)
    bioclim_raster = rasterio.open(bioclim_input)
    surwater_raster = rasterio.open(surwater_input)
    dwwater_raster = rasterio.open(dwwater_input)
    dwflooded_raster = rasterio.open(dwflooded_input)
    tidal_raster = rasterio.open(tidal_input)
    peat20_raster = rasterio.open(peat20_input)
    peat40_raster = rasterio.open(peat40_input)
    perm200_raster = rasterio.open(perm200_input)
    lichen_raster = rasterio.open(lichen_input)
    picmar_raster = rasterio.open(picmar_input)
    feather_raster = rasterio.open(feather_input)
    bettre_raster = rasterio.open(bettre_input)
    wetsed_raster = rasterio.open(wetsed_input)
    mwcalama_raster = rasterio.open(mwcalama_input)
    ndsalix_raster = rasterio.open(ndsalix_input)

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

            # Skip reading other rasters if block is entirely outside study area
            if not np.any(area_block == 1):
                dst.write(np.full(area_block.shape, nodata_value, dtype='int8'), 1, window=window)
                count, progress = raster_block_progress(100, total_windows, count, progress)
                continue

            # Compute bounds of the current output window
            window_bounds = rasterio.windows.bounds(window, area_raster.transform)

            # Load raster blocks
            regime_block = read_raster_block(regime_raster, window_bounds)
            type_block = read_raster_block(type_raster, window_bounds)
            year_block = read_raster_block(year_raster, window_bounds)
            bioclim_block = read_raster_block(bioclim_raster, window_bounds)
            surwater_block = read_raster_block(surwater_raster, window_bounds)
            dwwater_block = read_raster_block(dwwater_raster, window_bounds)
            dwflooded_block = read_raster_block(dwflooded_raster, window_bounds)
            tidal_block = read_raster_block(tidal_raster, window_bounds)
            peat20_block = read_raster_block(peat20_raster, window_bounds)
            peat40_block = read_raster_block(peat40_raster, window_bounds)
            perm200_block = read_raster_block(perm200_raster, window_bounds)
            lichen_block = read_raster_block(lichen_raster, window_bounds)
            picmar_block = read_raster_block(picmar_raster, window_bounds)
            feather_block = read_raster_block(feather_raster, window_bounds)
            bettre_block = read_raster_block(bettre_raster, window_bounds)
            wetsed_block = read_raster_block(wetsed_raster, window_bounds)
            mwcalama_block = read_raster_block(mwcalama_raster, window_bounds)
            ndsalix_block = read_raster_block(ndsalix_raster, window_bounds)

            # Merge rare water regimes
            regime_block = np.where(regime_block == 12, 11, regime_block)
            regime_block = np.where(regime_block == 19, 11, regime_block)
            regime_block = np.where(regime_block == 15, 13, regime_block)

            # Remove mesic types (and mature forested floodplain terraces) from all water regimes
            regime_block = np.where(
                (regime_block != 0)
                & ((np.isin(type_block, mesic_types + omit_types))
                   | ((np.isin(type_block, flood_mesic_types)) & (ndsalix_block < 12))),
                nodata_value, regime_block)

            # Remove wet, floodplain wet, and tussock types from non-wetland
            nonwetland_types = wet_types + flood_wet_types + [272, 274] + omit_types
            regime_block = np.where(
                (regime_block == 0)
                & ((surwater_block > 0)
                   | (np.isin(type_block, nonwetland_types))
                   | ((np.isin(type_block, flood_mesic_types)) & (ndsalix_block >= 12))),
                nodata_value, regime_block)

            # Initialize output block as nodata
            raster_block = np.full(regime_block.shape, nodata_value, dtype='int8')

            # Constrain H permanently flooded
            raster_block = np.where(
                (raster_block == nodata_value) & (tidal_block != 1)
                & (surwater_block == 100)
                & (regime_block == 8),
                8, raster_block)

            # Constrain F semipermanently flooded
            raster_block = np.where(
                (raster_block == nodata_value) & (tidal_block != 1)
                # Dominant peak growing season surface water indicates semipermanent flooding
                & ((surwater_block >= 50)
                   # Flooded vegetation dominant through growing season
                   | (dwflooded_block >= 50))
                & (surwater_block < 100)
                & (regime_block == 6),
                6, raster_block)

            # Re-assign A freshwater temporarily flooded (riverine)
            raster_block = np.where(
                (raster_block == nodata_value) & (tidal_block != 1)
                & (dwwater_block < 5) & (surwater_block == 0)
                & (peat20_block < 70) & (peat40_block < 70)
                # Floodplain vegetation with willow abundance indicating young terrace
                & (((np.isin(type_block, flood_mesic_types)) & (ndsalix_block >= 12))
                   # Floodplain vegetation is riparian shrub, herbaceous, or barren
                   | (np.isin(type_block, flood_wet_types))),
                1, raster_block)

            # Constrain and re-assign C freshwater seasonally flooded (mineral/riverine)
            raster_block = np.where(
                (raster_block == nodata_value) & (tidal_block != 1)
                & (((dwwater_block >= 5) & (surwater_block < 5))
                   | ((surwater_block >= 5) & (surwater_block < 50)))
                & (peat20_block < 70) & (peat40_block < 70)
                # Previously identified C
                & ((regime_block == 3)
                   # Floodplain vegetation with willow abundance indicating young terrace
                   | ((np.isin(type_block, flood_mesic_types)) & (ndsalix_block >= 12))
                   # Floodplain vegetation is riparian shrub, herbaceous, or barren
                   | (np.isin(type_block, flood_wet_types)))
                # Not a permafrost driven tussock or polygonal tundra system
                & (~np.isin(type_block, [272, 274, 205, 252, 254])),
                3, raster_block)

            # Assign elevated peat indicators for B and D determinations
            elev_peat = (
                    (lichen_block >= 15)
                    | ((picmar_block >= 8) & (feather_block >= 15))
                    | (picmar_block >= 18)
                    | (bettre_block >= 8))

            # Constrain and re-assign B seasonally saturated
            raster_block = np.where(
                (raster_block == nodata_value) & (tidal_block != 1)
                & ((surwater_block == 0) & ((dwflooded_block < 20) | (regime_block != 5)))
                # Shallow peatlands (non-temperate)
                & (((peat20_block >= 70) & (peat40_block < 70) & (bioclim_block != 9))
                   # Elevated deep peatlands (non-temperate)
                   | ((peat40_block >= 70) & (perm200_block >= 100)
                      & (bioclim_block != 9) & elev_peat)
                   # Permafrost-influenced mineral soil
                   | ((regime_block == 2) & (peat20_block < 70) & (peat40_block < 70)
                      & (perm200_block >= 100))
                   # Permafrost-influenced tussock tundra on mineral soil
                   | ((np.isin(type_block, [272, 274])) & (peat20_block < 70) & (peat40_block < 70)
                      & (perm200_block >= 100))
                   # Mineral discharge slope
                   | ((regime_block == 2) & (peat20_block < 70) & (peat40_block < 70)
                      & (bioclim_block != 1)
                      & ((mwcalama_block >= 12) | (wetsed_block >= 12))))
                # Not a tussock bog or polygonal complex
                & (~np.isin(type_block, [205, 252, 254])),
                2, raster_block)

            # Re-assign D continuously saturated
            raster_block = np.where(
                (raster_block == nodata_value) & (tidal_block != 1)
                & ((surwater_block < 5) & ((dwflooded_block < 20) | (regime_block != 5)))
                # Shallow peatland in temperate zone
                & (((peat20_block >= 70) & (peat40_block < 70) & (bioclim_block == 9))
                   # Deep peat in temperate zone, non-permafrost, or non-elevated
                   | ((peat40_block >= 70)
                      & ((bioclim_block == 9) | (perm200_block < 100) | ~elev_peat))
                   # Tussock bog or polygonal complex
                   | (np.isin(type_block, [205, 252, 254]))),
                4, raster_block)

            # Constrain and re-assign E seasonally flooded/saturated
            raster_block = np.where(
                (raster_block == nodata_value) & (tidal_block != 1)
                & (((surwater_block >= 5) & (surwater_block < 50))
                   | ((dwflooded_block >= 20) & (regime_block == 5) & (surwater_block < 5)))
                # Peatland
                & ((peat20_block >= 70) | (peat40_block >= 70)
                   # Permafrost driven tussock or polygonal tundra system
                   | (np.isin(type_block, [272, 274, 205, 252, 254]))),
                5, raster_block)

            # Constrain L (and V) subtidal
            raster_block = np.where(
                (raster_block == nodata_value) & (tidal_block == 1)
                & (surwater_block == 100) & (dwwater_block == 100)
                & (regime_block == 11),
                11, raster_block)

            # Constrain T freshwater-tidal semipermanently flooded
            raster_block = np.where(
                (raster_block == nodata_value) & (tidal_block == 1)
                # Dominant peak growing season surface water indicates semipermanent flooding
                & ((surwater_block >= 50)
                   # Flooded vegetation dominant through growing season
                   | (dwflooded_block >= 50))
                & (surwater_block < 100)
                # Restrict to estuarine
                & (np.isin(regime_block, [16, 17, 18])),
                18, raster_block)

            # Constrain N (and Q) tidal regularly flooded
            raster_block = np.where(
                (raster_block == nodata_value) & (tidal_block == 1)
                & (((dwwater_block >= 5) & (dwwater_block < 100))
                   | ((surwater_block >= 70) & (surwater_block < 100)))
                & (regime_block == 13),
                13, raster_block)

            # Constrain P tidal irregularly flooded
            raster_block = np.where(
                (raster_block == nodata_value) & (tidal_block == 1)
                & (dwwater_block < 5)
                & (regime_block == 14),
                14, raster_block)

            # Constrain and re-assign S freshwater-tidal temporarily flooded
            raster_block = np.where(
                (raster_block == nodata_value) & (tidal_block == 1)
                & (dwwater_block < 5) & (surwater_block == 0)
                & (peat20_block < 70) & (peat40_block < 70)
                # Restrict to estuarine
                & ((np.isin(regime_block, [16, 17, 18]))
                   # Floodplain vegetation with willow abundance indicating young terrace
                   & (((np.isin(type_block, flood_mesic_types)) & (ndsalix_block >= 12))
                      # Floodplain vegetation is riparian shrub, herbaceous, or barren
                      | (np.isin(type_block, flood_wet_types)))),
                17, raster_block)

            # Constrain R freshwater-tidal seasonally flooded
            raster_block = np.where(
                (raster_block == nodata_value) & (tidal_block == 1)
                & (((dwwater_block >= 5) & (surwater_block < 5))
                   | ((surwater_block >= 5) & (surwater_block < 50)))
                & (peat20_block < 70) & (peat40_block < 70)
                # Restrict to estuarine
                & (((np.isin(regime_block, [16, 17, 18]))
                    # Floodplain vegetation with willow abundance indicating young terrace
                    & (((np.isin(type_block, flood_mesic_types)) & (ndsalix_block >= 12))
                       # Floodplain vegetation is riparian shrub, herbaceous, or barren
                       | (np.isin(type_block, flood_wet_types))))
                   # Retain original R
                   | (regime_block == 16))
                # Not a permafrost driven tussock or polygonal tundra system
                & (~np.isin(type_block, [272, 274, 205, 252, 254])),
                16, raster_block)

            # Assign X non-wetland
            raster_block = np.where(
                (raster_block == nodata_value)
                & ((regime_block == 0)
                   | ((np.isin(type_block, flood_mesic_types)) & (ndsalix_block < 12)))
                & (peat20_block < 70) & (peat40_block < 70)
                & (surwater_block == 0),
                0, raster_block)

            # Remove image years prior to 2013 (except 2002 data in the northern Arctic)
            raster_block = np.where(
                (year_block >= 2013) | ((year_block == 2002) & (bioclim_block == 1)),
                raster_block, nodata_value)

            # Remove omit types
            raster_block = np.where(np.isin(type_block, omit_types), nodata_value, raster_block)

            # Enforce study area boundary
            raster_block = np.where(area_block == 1, raster_block, nodata_value)

            # Write results
            dst.write(raster_block.astype('int8'), 1, window=window)

            # Report progress
            count, progress = raster_block_progress(100, total_windows, count, progress)
    end_timing(start_time)

    # Close rasters
    for raster in [area_raster, regime_raster, type_raster, year_raster, bioclim_raster,
                   surwater_raster, dwwater_raster, dwflooded_raster, tidal_raster,
                   peat20_raster, peat40_raster, perm200_raster, lichen_raster,
                   picmar_raster, feather_raster, bettre_raster, wetsed_raster,
                   mwcalama_raster, ndsalix_raster]:
        raster.close()

#### CONVERT REVISED NWI WATER REGIME TO COG
####____________________________________________________
if not os.path.exists(regime_output):
    print('Converting revised raster to cloud-optimized geotiff...')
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

    # Upload post-processed raster to GCS
    print('Uploading cloud-optimized geotiff to Google Cloud...')
    start_time = time.time()
    upload_to_gcs(regime_output, final_gcs_output, storage_client)
    end_timing(start_time)

#### BUILD REVISED RASTER ATTRIBUTE TABLE
####____________________________________________________

# Specify attribute table file path
attribute_output = regime_output + '.vat.dbf'
if os.path.exists(attribute_output):
    os.remove(attribute_output)

# Define new collection counter
value_counts = collections.Counter()

# Read raster blocks to build attribute values and counts
print('Building value histogram for revised raster...')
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
attribute_gcs_output = f'{gcs_base}/source_data/{os.path.basename(attribute_output)}'
upload_to_gcs(attribute_output, attribute_gcs_output, storage_client)
cpg_gcs_output = f'{gcs_base}/source_data/{os.path.basename(cpg_output)}'
upload_to_gcs(cpg_output, cpg_gcs_output, storage_client)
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

            # Set image year of 0 to nodata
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
    print('Uploading cloud-optimized geotiff to Google Cloud...')
    start_time = time.time()
    original_gcs_output = f'{gcs_base}/source_data/{os.path.basename(original_output)}'
    upload_to_gcs(original_output, original_gcs_output, storage_client)
    end_timing(start_time)

#### BUILD ORIGINAL RASTER ATTRIBUTE TABLE
####____________________________________________________

# Specify attribute table file path
attribute_output = original_output + '.vat.dbf'

# Create original attribute table if it does not already exist
if not os.path.exists(attribute_output):
    # Define new collection counter
    value_counts = collections.Counter()

    # Read raster blocks to build attribute values and counts
    print('Building value histogram...')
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
        raise RuntimeError('Raster contains no valid data.')

    # Convert counter to sorted list
    print('Building raster attribute table...')
    unique_values = sorted(value_counts.keys())

    # Define DBF table fields ('L' = Boolean/Logical)
    attribute_table = dbf.Table(
        attribute_output,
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
    print('Uploading attribute table and cpg to Google Cloud...')
    start_time = time.time()
    attribute_gcs_output = f'{gcs_base}/source_data/{os.path.basename(attribute_output)}'
    upload_to_gcs(attribute_output, attribute_gcs_output, storage_client)
    cpg_gcs_output = f'{gcs_base}/source_data/{os.path.basename(cpg_output)}'
    upload_to_gcs(cpg_output, cpg_gcs_output, storage_client)
    end_timing(start_time)
