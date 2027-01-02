# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Postprocess predicted regime
# Author: Timm Nawrocki
# Last Updated: 2027-01-01
# Usage: Must be executed in a Python 3.12+ installation.
# Description: "Postprocess predicted regime" conducts the post-processing smoothing and spatial filtering before merging all raster tiles into a single cloud-optimized geotiff.
# ---------------------------------------------------------------------------

# Define execution parameters
processors = 12
processor = 1
nodata_value = -128
mmu_pixels = 100
expand_min_pixels = 4
wetland_expand_pixels = 1
bridge_max_dist_m = 2000

# Initialize environment
import os
os.environ['GDAL_CACHEMAX'] = '1024'
os.environ['GDAL_MAX_DATASET_POOL_SIZE'] = '450'

# Import packages
import math
import time
import xml.etree.ElementTree as ET
import numpy as np
from scipy import ndimage
import geopandas as gpd
import rasterio
from osgeo import gdal
from google.cloud import storage
from akutils import *

# Configure GDAL
gdal.UseExceptions()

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
mtbs_folder = os.path.join(drive, root_folder, 'data_input/mtbs_data')
foliar_folder = os.path.join(drive, root_folder, 'data_input/foliar_data')
post_folder = os.path.join(drive, root_folder, 'data_output/regime_post')
output_folder = os.path.join(drive, root_folder, 'data_output/rasters_final')

# Ensure local output directory exists
os.makedirs(post_folder, exist_ok=True)

# Define input layers
grid_layer = 'tiles_010_v2p1_3338'
domain_layer = 'alaska_domain_v2p1_3338'

# Define core input files
area_input = os.path.join(region_folder, 'alaska_domain_v2p1_10m_3338.tif')
regime_input = os.path.join(output_folder, 'water_regime_pre_10m_3338.vrt')
bioclim_input = os.path.join(ancillary_folder, 'AlaskaYukon_VegetationRegions_10m_3338.tif')
type_input = os.path.join(ancillary_folder, 'types_10m_3338.tif')

# Define physiographic input files
alkaline_input = os.path.join(ancillary_folder, 'alkaline_10m_3338.tif')
coast_input = os.path.join(ancillary_folder, 'range_coast_10m_3338.tif')
fire_input = os.path.join(ancillary_folder, 'fire_year_10m_3338.tif')
fldpln_input = os.path.join(ancillary_folder, 'fldpln_dst_10m_3338.tif')
fldplnex_input = os.path.join(ancillary_folder, 'fldpln_exclusion_10m_3338.tif')
infra_input = os.path.join(ancillary_folder, 'infrastructure_10m_3338.tif')
imper_input = os.path.join(ancillary_folder, 'impervious_ccap_10m_3338.tif')
peat20_input = os.path.join(ancillary_folder, 'peat_20cm_v1p7_10m_3338.tif')
peat40_input = os.path.join(ancillary_folder, 'peat_40cm_v1p7_10m_3338.tif')
perm200_input = os.path.join(ancillary_folder, 'permafrost_200cm_v1p7_10m_3338.tif')

# Define topographic and hydrographic inputs
stream_input = os.path.join(ancillary_folder, 'streamdist_10m_3338.tif')
river_input = os.path.join(ancillary_folder, 'riverdist_10m_3338.tif')
slope_input = os.path.join(ancillary_folder, 'slope_10m_3338.tif')

# Define hydrographic inputs
water_input = os.path.join(foliar_folder, 'water_cvr_10m_3338.tif')
dwwater_input = os.path.join(ancillary_folder, 'dw_water_10m_3338.tif')
dwflooded_input = os.path.join(ancillary_folder, 'dw_flooded_10m_3338.tif')

# Define vegetation inputs
bettre_input = os.path.join(foliar_folder, 'bettre_cvr_10m_3338.tif')
bromos_input = os.path.join(foliar_folder, 'bromos_dst_10m_3338.tif')
feather_input = os.path.join(foliar_folder, 'feather_cvr_10m_3338.tif')
lichen_input = os.path.join(foliar_folder, 'lichen_cvr_10m_3338.tif')
neetre_input = os.path.join(foliar_folder, 'neetre_cvr_10m_3338.tif')
picmar_input = os.path.join(foliar_folder, 'picmar_cvr_10m_3338.tif')
poptre_input = os.path.join(foliar_folder, 'poptre_cvr_10m_3338.tif')
sphagn_input = os.path.join(foliar_folder, 'sphagn_cvr_10m_3338.tif')
wetforb_input = os.path.join(foliar_folder, 'wetforb_cvr_10m_3338.tif')
wetgram_input = os.path.join(foliar_folder, 'wetgram_dst_10m_3338.tif')
wetsed_input = os.path.join(foliar_folder, 'wetsed_cvr_10m_3338.tif')

# Define MTBS inputs
mtbs_years = list(range(2015, 2025))
mtbs_inputs = [os.path.join(mtbs_folder, f'mtbs_AK_{year}.tif') for year in mtbs_years]

# Define intermediate datasets
mtbs_vrt = os.path.join(mtbs_folder, 'mtbs_decade_2015_2024_10m_3338.vrt')

# Define AKVEG wet types
wet_types = [
    31, 32, 33, 34, 43, 44,
    73, 74, 75, 76, 81, 82, 83,
    91, 92, 93, 94, 95,
    201, 202, 203, 204, 205, 206, 207,
    211, 215, 216, 217, 225, 226, 227, 228,
    241, 242, 243, 244, 261, 262, 263, 264,
    305, 306, 321, 322, 998
]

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
#target_grids = ['AK010H203V089', 'AK010H236V124', 'AK010H236V122', 'AK010H240V123',
#                'AK010H241V123', 'AK010H186V097', 'AK010H193V087', 'AK010H256V054',
#                'AK010H257V054', 'AK010H256V053', 'AK010H219V015', 'AK010H206V011']
#grid_list = [code for code in grid_list if code in target_grids]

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
print(f'Processor {processor} of {processors} assigned {len(grid_data):,} grid(s).')
end_timing(start_time)

#### PREPARE VIRTUAL RASTERS FOR MTBS DATA
####____________________________________________________

# Read target grid alignment, bounds, and resolution from area_input
with rasterio.open(area_input) as area_src:
    area_transform = area_src.transform
    area_bounds = area_src.bounds
align_x = area_transform[2]
align_y = area_transform[5]
res_x = area_transform[0]
res_y = abs(area_transform[4])

# Build 10-year MTBS VRT using pixel-wise maximum of burn classes 3 and 4
if not os.path.exists(mtbs_vrt):
    print('Building 10-year MTBS virtual raster (pixel-wise max of classes 3 and 4)...')
    start_time = time.time()

    # Check MTBS raster files
    for mtbs_tif in mtbs_inputs:
        if not os.path.exists(mtbs_tif):
            raise FileNotFoundError(f'Missing MTBS raster: {mtbs_tif}')

    # Build a 10-m nearest-neighbor VRT aligned to area_input from all annual MTBS rasters
    mtbs_vrt_options = gdal.BuildVRTOptions(
        outputSRS='EPSG:3338',
        xRes=res_x,
        yRes=res_y,
        outputBounds=(area_bounds.left, area_bounds.bottom, area_bounds.right, area_bounds.top),
        resampleAlg='nearest',
        srcNodata=0,
        VRTNodata=0
    )
    mtbs_ds = gdal.BuildVRT(mtbs_vrt, mtbs_inputs, options=mtbs_vrt_options)
    mtbs_ds = None

    # Convert stacked band to a pixel-wise maximum, filtering each annual raster via a lookup table
    tree = ET.parse(mtbs_vrt)
    root = tree.getroot()
    for band_elem in root.findall('VRTRasterBand'):
        band_elem.set('subClass', 'VRTDerivedRasterBand')

        # Create maximum pixel evaluator
        px_fn = ET.Element('PixelFunctionType')
        px_fn.text = 'max'
        band_elem.insert(0, px_fn)

        # Create source transfer
        src_type = ET.Element('SourceTransferType')
        src_type.text = 'Byte'
        band_elem.insert(1, src_type)

        # Remap every annual raster so that only values 3 and 4 remain and assign maximum
        for src_elem in list(band_elem):
            if src_elem.tag in ('SimpleSource', 'ComplexSource'):
                src_elem.tag = 'ComplexSource'
                if src_elem.find('NODATA') is None:
                    nodata_elem = ET.SubElement(src_elem, 'NODATA')
                    nodata_elem.text = '0'
                lut_elem = src_elem.find('LUT')
                if lut_elem is None:
                    lut_elem = ET.SubElement(src_elem, 'LUT')
                lut_elem.text = '0:0,2:0,3:3,4:4,5:0,255:0'

    # Write data
    tree.write(mtbs_vrt, encoding='utf-8')
    end_timing(start_time)

#### POST-PROCESS PREDICTION GRIDS
####____________________________________________________

# Create a dictionary of input names and paths
raster_paths = {
    'area': area_input,
    'regime': regime_input,
    'bioclim': bioclim_input,
    'type': type_input,
    'alkaline': alkaline_input,
    'coast': coast_input,
    'fire': fire_input,
    'fldpln': fldpln_input,
    'fldplnex': fldplnex_input,
    'infra': infra_input,
    'imper': imper_input,
    'mtbs': mtbs_vrt,
    'peat20': peat20_input,
    'peat40': peat40_input,
    'perm200': perm200_input,
    'river': river_input,
    'stream': stream_input,
    'slope': slope_input,
    'water': water_input,
    'dwwater': dwwater_input,
    'dwflooded': dwflooded_input,
    'bettre': bettre_input,
    'bromos': bromos_input,
    'feather': feather_input,
    'lichen': lichen_input,
    'neetre': neetre_input,
    'picmar': picmar_input,
    'poptre': poptre_input,
    'sphagn': sphagn_input,
    'wetforb': wetforb_input,
    'wetgram': wetgram_input,
    'wetsed': wetsed_input
}

# Define boundless-read fill values where necessary
fill_values = {
    'area': 0,
    'regime': nodata_value,
    'mtbs': 0
}

# Iterate through input paths to open them into a dictionary
raster_sources = {name: rasterio.open(path) for name, path in raster_paths.items()}

# Precompute structuring elements for morphology algorithms
y_grid, x_grid = np.ogrid[-2:3, -2:3]
disk_r2 = (x_grid ** 2 + y_grid ** 2) <= 4
cross3 = np.array([
    [0, 1, 0],
    [1, 1, 1],
    [0, 1, 0]
], dtype=bool)
disk_d4 = np.array([
    [0, 1, 1, 0],
    [1, 1, 1, 1],
    [1, 1, 1, 1],
    [0, 1, 1, 0]
], dtype=bool)
struct8 = np.ones((3, 3), dtype=bool)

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
            data = {
                name: read_raster_block(
                    src, window_processing, band_idx=1, fill_value=fill_values.get(name)
                )
                for name, src in raster_sources.items()
            }

            # Initialize working copy of predicted water regime
            regime_data = data['regime'].copy()

            # Identify non-floodplain mask for post-burn rules
            floodplain = ((data['fldpln'] == 1) & (data['fldplnex'] != 1))
            non_floodplain = ~floodplain

            # Assign elevated peat indicators for B and D determinations
            elev_peat = (
                (data['lichen'] >= 15)
                | ((data['picmar'] >= 8) & (data['feather'] >= 15))
                | (data['picmar'] >= 18)
                | (data['bettre'] >= 8))

            # Calculate dynamic world flooded sum
            dwflooded_sum = data['dwwater'].astype(np.int16) + data['dwflooded'].astype(np.int16)

            # Calculate 1-pixel buffered infrastructure mask
            infra_mask = ndimage.binary_dilation(
                (data['infra'] == 1) | (data['infra'] == 2) | (data['imper'] == 1),
                structure=cross3,
                border_value=0)
            infra_data = infra_mask.astype(np.uint8)

            # Set F (6) semipermanently flooded criteria
            flooded_criteria = (
                (data['water'] >= 40)
                | ((data['water'] >= 30) & (data['bioclim'] == 1))
                | ((data['water'] >= 20) & (dwflooded_sum >= 25))
            )

            # Correct F (6) water regime to C (3) for non-peatlands
            regime_data = np.where(
                (regime_data == 6)
                & ((data['peat20'] < 70) & (data['peat40'] < 51))
                & ~flooded_criteria,
                3, regime_data)

            # Correct F (6) water regime to E (5) for peatlands
            regime_data = np.where(
                (regime_data == 6)
                & ((data['peat20'] >= 70) | (data['peat40'] >= 51))
                & ~flooded_criteria,
                5, regime_data)

            # Correct moderate and severe burns misclassified as C (3) on non-floodplains
            regime_data = np.where(
                (regime_data == 3) & non_floodplain & (data['alkaline'] != 1)
                & ((data['mtbs'] == 3) | (data['mtbs'] == 4))
                & (dwflooded_sum < 20),
                0, regime_data)

            # Correct C (3) to non-wetland where water evidence does not support C on non-floodplains
            regime_data = np.where(
                (regime_data == 3) & non_floodplain & (data['alkaline'] != 1)
                & (data['fire'] >= 2000) & (data['fire'] <= 2015)
                & (~np.isin(data['type'], wet_types))
                & ((data['water'] < 35) & (dwflooded_sum < 20)),
                0, regime_data)

            # Correct C (3) to non-wetland where water evidence does not support C on non-floodplains
            regime_data = np.where(
                (regime_data == 3) & non_floodplain & (data['alkaline'] != 1)
                & (~np.isin(data['type'], wet_types))
                & ((data['water'] < 25) & (dwflooded_sum < 20)),
                0, regime_data)

            # Correct severe burns on unsloped permafrost non-wetlands to B (2)
            regime_data = np.where(
                (regime_data == 0)
                & (data['mtbs'] == 4)
                & (data['perm200'] >= 75)
                & (data['slope'] >= 0) & (data['slope'] < 3),
                2, regime_data)

            # Define stream and river filters
            stream_or_river = (
                ((data['stream'] >= 0) & (data['stream'] <= 30) & (data['slope'] >= 2))
                | ((data['river'] >= 0) & (data['river'] <= 30) & (data['slope'] >= 1))
            )
            protected_classes = [nodata_value, 6, 8, 11, 12, 13, 14, 15, 19]

            # Correct stream and river lines to C (3) for non-peatlands
            regime_data = np.where(
                (~np.isin(regime_data, protected_classes))
                & ((data['peat20'] < 70) & (data['peat40'] < 51))
                & stream_or_river,
                3, regime_data)

            # Correct stream and river lines to E (5) for peatlands
            regime_data = np.where(
                (~np.isin(regime_data, protected_classes))
                & ((data['peat20'] >= 70) | (data['peat40'] >= 51))
                & stream_or_river,
                5, regime_data)

            # Correct A temporarily flooded floodplains for aspen dominance
            regime_data = np.where(
                (regime_data == 1) & (data['poptre'] >= 15),
                0, regime_data)

            # Correct deep peat non-temperate permafrost-elevated peatlands
            regime_data = np.where(
                ((regime_data == 0) | (regime_data == 1))
                & (data['bioclim'] != 9) & (data['peat40'] >= 51)
                & elev_peat & (data['perm200'] >= 75),
                2, regime_data)

            # Correct deep peat non-temperate non-elevated (or non-permafrost) peatlands
            regime_data = np.where(
                ((regime_data == 0) | (regime_data == 1) | (regime_data == 2))
                & (data['bioclim'] != 9) & (data['peat40'] >= 51)
                & ((~elev_peat) | (data['perm200'] < 75)),
                4, regime_data)

            # Correct shallow non-temperate peat
            regime_data = np.where(
                ((regime_data == 0) | (regime_data == 1))
                & (data['bioclim'] != 9) & (data['peat20'] >= 70),
                2, regime_data)

            # Correct shallow temperate peat
            regime_data = np.where(
                ((regime_data == 0) | (regime_data == 1) | (regime_data == 2))
                & (data['bioclim'] == 9) & ((data['peat20'] >= 70) | (data['peat40'] >= 51)),
                4, regime_data)

            # Correct water regime for non-temperate Sphagnum
            regime_data = np.where(
                ((regime_data == 0) | (regime_data == 1))
                & (data['bioclim'] != 9) & (data['sphagn'] >= 12),
                2, regime_data)

            # Correct water regime for temperate Sphagnum
            regime_data = np.where(
                ((regime_data == 0) | (regime_data == 1) | (regime_data == 2))
                & (data['bioclim'] == 9) & (data['sphagn'] >= 8),
                4, regime_data)

            # Correct water regime for hydrophytic indicators
            regime_data = np.where(
                (regime_data == 0)
                & ((data['wetforb'] >= 30) | (data['wetsed'] >= 8) | (data['bromos'] >= 50)),
                2, regime_data)

            # Correct water regime for tussock tundra underlain by near-surface permafrost
            regime_data = np.where(
                (regime_data == 0)
                & ((data['type'] == 272) | (data['type'] == 274))
                & (data['perm200'] >= 75),
                2, regime_data)

            # Correct water regime for flood-dependent graminoids
            regime_data = np.where(
                ((regime_data == 0) | (regime_data == 1)) & (data['wetgram'] >= 50),
                3, regime_data)
            regime_data = np.where(
                ((regime_data == 2) | (regime_data == 4)) & (data['wetgram'] >= 50),
                5, regime_data)

            # Correct water regime to F semipermanently flooded
            regime_data = np.where(
                (regime_data == 5)
                & ((data['mtbs'] != 3) & (data['mtbs'] != 4))
                & flooded_criteria,
                6, regime_data)

            # Correct infrastructure to non-wetland
            regime_data = np.where(infra_data == 1, 0, regime_data)

            # Create sieved slope for bridging filters
            zero_slope = np.where(
                data['slope'] < 0, nodata_value,
                np.where(data['slope'] == 0, 0, 1)
            ).astype(np.int8)
            slope_filter = sieve_no_fill(
                zero_slope, size=80, connectivity=4,
                no_fill_classes=(0,), nodata_value=nodata_value)

            # Bridge unconnected class 8, 3, and 6 channels through masks, then widen to 5 px
            print('\tBridging and widening class 8, 3, and 6 channels...')
            water_h_allow = (data['water'] >= 25) & (data['dwwater'] >= 25) & (data['wetsed'] < 8)
            stream_c_allow = (
                    (data['stream'] >= 0) & (data['stream'] <= 50)
                    & ((data['neetre'] < 18) | (slope_filter > 0))
                    & (data['peat40'] < 100))
            water_f_allow = (data['water'] >= 18)
            bridge_3_excluded = [nodata_value, 6, 8, 11, 12, 13, 14, 15, 19]
            widen_8_excluded = [nodata_value, 11, 19]
            widen_other_excluded = [nodata_value, 8, 11, 19]

            # Bridge H (8) along paths with water >= 25%, dwwater >= 25%, and wetsed < 8%, then widen to 5 px
            bridge_8_allow = (
                water_h_allow
                & (data['coast'] != 1)
                & (~infra_mask)
                & (~np.isin(regime_data, [nodata_value, 11, 12, 13, 14, 15, 19]))
            )
            bridge_8_mask = bridge_class_along_mask(
                seed_mask=(regime_data == 8),
                allow_mask=bridge_8_allow,
                max_dist_m=bridge_max_dist_m,
                pixel_size_m=res_x,
                widen_within_allow_px=0,
                four_connected_path=True,
                seed_connectivity=4
            )
            if np.any(bridge_8_mask):
                bridge_8_wide = (
                    ndimage.binary_dilation(bridge_8_mask, structure=disk_r2)
                    & (~infra_mask)
                    & (~np.isin(regime_data, widen_8_excluded))
                )
                regime_data = np.where(bridge_8_wide, 8, regime_data)

            # Bridge C (3) along paths with 0 <= stream <= 50 and (neetre < 18 or slope > 0), then widen to 5 px
            bridge_3_allow = (
                stream_c_allow
                & (~infra_mask)
                & (~np.isin(regime_data, bridge_3_excluded))
            )
            bridge_3_mask = bridge_class_along_mask(
                seed_mask=(regime_data == 3),
                allow_mask=bridge_3_allow,
                max_dist_m=bridge_max_dist_m,
                pixel_size_m=res_x,
                widen_within_allow_px=0,
                four_connected_path=True,
                seed_connectivity=4
            )
            if np.any(bridge_3_mask):
                bridge_3_wide = (
                    ndimage.binary_dilation(bridge_3_mask, structure=disk_r2)
                    & (~infra_mask)
                    & (~np.isin(regime_data, widen_other_excluded))
                )
                regime_data = np.where(bridge_3_wide, 3, regime_data)

            # Bridge F (6) along paths with regime_data == 5 & water >= 18%, then widen to 5 px
            bridge_6_allow = (
                (regime_data == 5)
                & water_f_allow
                & (~infra_mask)
            )
            bridge_6_mask = bridge_class_along_mask(
                seed_mask=(regime_data == 6),
                allow_mask=bridge_6_allow,
                max_dist_m=bridge_max_dist_m,
                pixel_size_m=res_x,
                widen_within_allow_px=0,
                four_connected_path=True,
                seed_connectivity=4
            )
            if np.any(bridge_6_mask):
                bridge_6_wide = (
                    ndimage.binary_dilation(bridge_6_mask, structure=disk_r2)
                    & (~infra_mask)
                    & (~np.isin(regime_data, widen_other_excluded))
                )
                regime_data = np.where(bridge_6_wide, 6, regime_data)

            # Preserve pre-expansion regimes so wetland and narrow C/E/F expansions do not stack
            base_regime = regime_data.copy()

            # Expand non-water wetland regimes into non-wetland (0)
            expand_mask = (base_regime > 0) & (base_regime != 8) & (base_regime != 11)
            labeled_wet, n_wet = ndimage.label(expand_mask, structure=struct8)
            if n_wet > 0:
                wet_counts = np.bincount(labeled_wet.ravel())
                wet_counts[0] = 0
                expand_mask = (wet_counts >= expand_min_pixels)[labeled_wet]
            if np.any(expand_mask):
                dist, indices = ndimage.distance_transform_edt(
                    ~expand_mask, return_indices=True
                )
                nearest_regime = base_regime[indices[0], indices[1]]
                expand_target = (
                    (regime_data == 0)
                    & (dist <= wetland_expand_pixels)
                    & (~infra_mask)
                )
                regime_data = np.where(expand_target, nearest_regime, regime_data)

            # Expand narrow C (3), E (5), and F (6) (1-3 pixels wide) to ~5 px width
            cef_mask = np.isin(base_regime, [3, 5, 6])
            if np.any(cef_mask):
                wide_cef_ge4 = ndimage.binary_opening(cef_mask, structure=disk_d4)
                narrow_cef = cef_mask & (~wide_cef_ge4)
                labeled_cef, n_cef = ndimage.label(narrow_cef, structure=struct8)
                if n_cef > 0:
                    cef_counts = np.bincount(labeled_cef.ravel())
                    cef_counts[0] = 0
                    narrow_cef = (cef_counts > expand_min_pixels)[labeled_cef]
                if np.any(narrow_cef):
                    wide_cef_ge3 = ndimage.binary_opening(cef_mask, structure=cross3)
                    narrow_cef_12 = narrow_cef & (~wide_cef_ge3)
                    # Define valid target for C/E/F expansion
                    valid_cef_target = (
                        (~cef_mask)
                        & (~np.isin(base_regime, [nodata_value, 8, 11, 12, 13, 14, 15, 19]))
                        & (~infra_mask)
                    )
                    # Width 3 -> +1 px each side (5 px); width 1-2 -> +2 px each side (5-6 px)
                    dist_cef, idx_cef = ndimage.distance_transform_edt(
                        ~narrow_cef, return_indices=True
                    )
                    nearest_cef = base_regime[idx_cef[0], idx_cef[1]]
                    cef_r1 = valid_cef_target & (dist_cef <= 1.5)
                    regime_data = np.where(cef_r1, nearest_cef, regime_data)
                    if np.any(narrow_cef_12):
                        dist_cef_12, idx_cef_12 = ndimage.distance_transform_edt(
                            ~narrow_cef_12, return_indices=True
                        )
                        nearest_cef_12 = base_regime[idx_cef_12[0], idx_cef_12[1]]
                        cef_r2 = valid_cef_target & (~cef_r1) & (dist_cef_12 <= 2.25)
                        regime_data = np.where(cef_r2, nearest_cef_12, regime_data)

            # Split freshwater-tidal based on tidal zone
            regime_data = np.where(
                (regime_data == 3) & (data['coast'] == 1),
                16, regime_data)
            regime_data = np.where(
                (regime_data == 1) & (data['coast'] == 1),
                17, regime_data)
            regime_data = np.where(
                (regime_data == 6) & (data['coast'] == 1),
                18, regime_data)

            # Correct missing ocean water
            regime_data = np.where(
                (data['type'] == 998) & (regime_data == nodata_value) & (data['coast'] == 1),
                11, regime_data)

            # Apply stepped minimum mapping unit sieve
            print('\tApplying size threshold...')
            sieve_data = sieve_no_fill(
                regime_data, size=mmu_pixels // 4, connectivity=8,
                no_fill_classes=(0, 8, 11), nodata_value=nodata_value)
            sieve_data = bridge_narrow_gaps(
                sieve_data, include_diagonals=False,
                exclude_classes=[8, 11], nodata_value=nodata_value)
            sieve_data = sieve_no_fill(
                sieve_data, size=mmu_pixels // 2, connectivity=4,
                no_fill_classes=(0, 8, 11), nodata_value=nodata_value)
            sieve_data = bridge_narrow_gaps(
                sieve_data, include_diagonals=False,
                exclude_classes=[8, 11], nodata_value=nodata_value)
            sieve_data = sieve_no_fill(
                sieve_data, size=mmu_pixels, connectivity=4,
                no_fill_classes=(8, 11), nodata_value=nodata_value)
            sieve_data = bridge_narrow_gaps(
                sieve_data, include_diagonals=False,
                exclude_classes=[8, 11], nodata_value=nodata_value)
            sieve_data = sieve_no_fill(
                sieve_data, size=mmu_pixels, connectivity=4,
                no_fill_classes=(8, 11), nodata_value=nodata_value)

            # Generalize the raster shapes with majority filter
            print('\tApplying majority filter...')
            filter_data = apply_smoothing_filter(sieve_data, window_size=9, iterations=1)
            filter_data = apply_smoothing_filter(filter_data, window_size=5, iterations=3)

            # Reconnect narrow class 8, 3, and 6 channels broken by majority filter, then widen to 5 px
            print('\tReconnecting class 8, 3, and 6 channels after smoothing...')
            bridge_8_allow_post = (
                water_h_allow
                & (data['coast'] != 1)
                & (~infra_mask)
                & (~np.isin(filter_data, [nodata_value, 11, 12, 13, 14, 15, 19]))
            )
            bridge_8_post_mask = bridge_class_along_mask(
                seed_mask=(filter_data == 8),
                allow_mask=bridge_8_allow_post,
                max_dist_m=bridge_max_dist_m,
                pixel_size_m=res_x,
                widen_within_allow_px=0,
                four_connected_path=True,
                seed_connectivity=4
            )
            if np.any(bridge_8_post_mask):
                bridge_8_post_wide = (
                    ndimage.binary_dilation(bridge_8_post_mask, structure=disk_r2)
                    & (~infra_mask)
                    & (~np.isin(filter_data, widen_8_excluded))
                )
                filter_data = np.where(bridge_8_post_wide, 8, filter_data)

            bridge_3_allow_post = (
                stream_c_allow
                & (data['coast'] != 1)
                & (~infra_mask)
                & (~np.isin(filter_data, bridge_3_excluded))
            )
            bridge_3_post_mask = bridge_class_along_mask(
                seed_mask=(filter_data == 3),
                allow_mask=bridge_3_allow_post,
                max_dist_m=bridge_max_dist_m,
                pixel_size_m=res_x,
                widen_within_allow_px=0,
                four_connected_path=True,
                seed_connectivity=4
            )
            if np.any(bridge_3_post_mask):
                bridge_3_post_wide = (
                    ndimage.binary_dilation(bridge_3_post_mask, structure=disk_r2)
                    & (~infra_mask)
                    & (~np.isin(filter_data, widen_other_excluded))
                )
                filter_data = np.where(bridge_3_post_wide, 3, filter_data)

            bridge_6_allow_post = (
                (filter_data == 5)
                & water_f_allow
                & (data['coast'] != 1)
                & (~infra_mask)
            )
            bridge_6_post_mask = bridge_class_along_mask(
                seed_mask=(filter_data == 6),
                allow_mask=bridge_6_allow_post,
                max_dist_m=bridge_max_dist_m,
                pixel_size_m=res_x,
                widen_within_allow_px=0,
                four_connected_path=True,
                seed_connectivity=4
            )
            if np.any(bridge_6_post_mask):
                bridge_6_post_wide = (
                    ndimage.binary_dilation(bridge_6_post_mask, structure=disk_r2)
                    & (~infra_mask)
                    & (~np.isin(filter_data, widen_other_excluded))
                )
                filter_data = np.where(bridge_6_post_wide, 6, filter_data)

            # Apply second minimum mapping unit sieve
            print('\tApplying size threshold...')
            sieve_data = sieve_no_fill(
                filter_data, size=mmu_pixels, connectivity=4,
                no_fill_classes=(8, 11), nodata_value=nodata_value)

            # Enforce study area boundary and crop to export extent
            export_data = np.where(data['area'] == 1, sieve_data, nodata_value)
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

# Close all opened rasters
for src in raster_sources.values():
    src.close()

# Create and upload finished marker file
print('Writing final output message...')
finished_output = os.path.join(post_folder, f'{processor:02d}_Finished.txt')
with open(finished_output, 'w') as file:
    file.write('finished')
final_gcs_output = f'{gcs_post_base}/{processor:02d}_Finished.txt'
upload_to_gcs(finished_output, final_gcs_output, storage_client)
os.remove(finished_output)
print('Processing finished.')
