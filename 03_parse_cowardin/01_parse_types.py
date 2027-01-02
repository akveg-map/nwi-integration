# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Parse Cowardin types
# Author: Timm Nawrocki
# Last Updated: 2027-01-01
# Usage: Must be executed in a Python 3.12+ installation.
# Description: "Parse Cowardin types" conducts the post-processing smoothing and spatial filtering before merging all raster tiles into a single cloud-optimized geotiff.
# ---------------------------------------------------------------------------

# Define execution parameters
processors = 12
processor = 1
nodata_src = -128
nodata_dst = -32768
mmu_pixels = 100
expand_min_pixels = 6
wetland_expand_pixels = 3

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
gcs_parse_base = f'{gcs_base}/cowardin_gridded'

# Set root directory
drive = '/home'
root_folder = 'twnawrocki'

# Define folder structure
region_folder = os.path.join(drive, root_folder, 'data_input/region_data')
region_geopackage = os.path.join(region_folder, 'region_data_3338.gpkg')
ancillary_folder = os.path.join(drive, root_folder, 'data_input/ancillary_data')
mtbs_folder = os.path.join(drive, root_folder, 'data_input/mtbs_data')
foliar_folder = os.path.join(drive, root_folder, 'data_input/foliar_data')
parse_folder = os.path.join(drive, root_folder, 'data_output/cowardin_gridded')
output_folder = os.path.join(drive, root_folder, 'data_output/rasters_final')

# Define input files and fields
area_input = os.path.join(region_folder, 'alaska_domain_v2p1_10m_3338.tif')
regime_input = os.path.join(output_folder, 'water_regime_10m_3338.tif')
bioclim_input = os.path.join(ancillary_folder, 'AlaskaYukon_VegetationRegions_10m_3338.tif')
peat20_input = os.path.join(ancillary_folder, 'peat_20cm_v1p7_10m_3338.tif')
peat40_input = os.path.join(ancillary_folder, 'peat_40cm_v1p7_10m_3338.tif')
perm200_input = os.path.join(ancillary_folder, 'permafrost_200cm_v1p7_10m_3338.tif')
slope_input = os.path.join(ancillary_folder, 'slope_10m_3338.tif')
coast_input = os.path.join(ancillary_folder, 'range_coast_10m_3338.tif')
alkaline_input = os.path.join(ancillary_folder, 'alkaline_10m_3338.tif')
type_input = os.path.join(ancillary_folder, 'types_10m_3338.tif')
mtbs_vrt = os.path.join(mtbs_folder, 'mtbs_decade_2015_2024_10m_3338.vrt')
fire_input = os.path.join(ancillary_folder, 'fire_year_10m_3338.tif')
grid_layer = 'tiles_010_v2p1_3338'
domain_layer = 'alaska_domain_v2p1_3338'

# Define coniferous tree inputs
neetre_input = os.path.join(foliar_folder, 'neetre_cvr_10m_3338.tif')
picgla_input = os.path.join(foliar_folder, 'picgla_cvr_10m_3338.tif')
picmar_input = os.path.join(foliar_folder, 'picmar_cvr_10m_3338.tif')
picsit_input = os.path.join(foliar_folder, 'picsit_cvr_10m_3338.tif')
tsumer_input = os.path.join(foliar_folder, 'tsumer_cvr_10m_3338.tif')
tsuhet_input = os.path.join(foliar_folder, 'tsuhet_cvr_10m_3338.tif')
abies_input = os.path.join(foliar_folder, 'abies_dst_10m_3338.tif')
calnoo_input = os.path.join(foliar_folder, 'calnoo_dst_10m_3338.tif')
larlar_input = os.path.join(foliar_folder, 'larlar_dst_10m_3338.tif')
pinus_input = os.path.join(foliar_folder, 'pinus_dst_10m_3338.tif')

# Define broadleaf tree inputs
brotre_input = os.path.join(foliar_folder, 'brotre_cvr_10m_3338.tif')
bettre_input = os.path.join(foliar_folder, 'bettre_cvr_10m_3338.tif')
poptre_input = os.path.join(foliar_folder, 'poptre_cvr_10m_3338.tif')
populbt_input = os.path.join(foliar_folder, 'populbt_cvr_10m_3338.tif')

# Define shrub inputs
alnus_input = os.path.join(foliar_folder, 'alnus_cvr_10m_3338.tif')
betshr_input = os.path.join(foliar_folder, 'betshr_cvr_10m_3338.tif')
ndsalix_input = os.path.join(foliar_folder, 'ndsalix_cvr_10m_3338.tif')
rubspe_input = os.path.join(foliar_folder, 'rubspe_cvr_10m_3338.tif')
bderishr_input = os.path.join(foliar_folder, 'bderishr_cvr_10m_3338.tif')
rhoshr_input = os.path.join(foliar_folder, 'rhoshr_cvr_10m_3338.tif')
vaculi_input = os.path.join(foliar_folder, 'vaculi_cvr_10m_3338.tif')

# Define dwarf shrub inputs
dryas_input = os.path.join(foliar_folder, 'dryas_cvr_10m_3338.tif')
dsalix_input = os.path.join(foliar_folder, 'dsalix_cvr_10m_3338.tif')
empnig_input = os.path.join(foliar_folder, 'empnig_cvr_10m_3338.tif')
nerishr_input = os.path.join(foliar_folder, 'nerishr_cvr_10m_3338.tif')
vacvit_input = os.path.join(foliar_folder, 'vacvit_cvr_10m_3338.tif')

# Define herbaceous inputs
forb_input = os.path.join(foliar_folder, 'forb_cvr_10m_3338.tif')
wetforb_input = os.path.join(foliar_folder, 'wetforb_cvr_10m_3338.tif')
gramin_input = os.path.join(foliar_folder, 'gramin_cvr_10m_3338.tif')
beach_input = os.path.join(foliar_folder, 'beach_cvr_10m_3338.tif')
halgra_input = os.path.join(foliar_folder, 'halgra_cvr_10m_3338.tif')
erivag_input = os.path.join(foliar_folder, 'erivag_cvr_10m_3338.tif')
mwcalama_input = os.path.join(foliar_folder, 'mwcalama_cvr_10m_3338.tif')
wetsed_input = os.path.join(foliar_folder, 'wetsed_cvr_10m_3338.tif')
wetgram_input = os.path.join(foliar_folder, 'wetgram_dst_10m_3338.tif')

# Define moss and lichen inputs
bromos_input = os.path.join(foliar_folder, 'bromos_dst_10m_3338.tif')
feather_input  = os.path.join(foliar_folder, 'feather_cvr_10m_3338.tif')
sphagn_input = os.path.join(foliar_folder, 'sphagn_cvr_10m_3338.tif')
lichen_input = os.path.join(foliar_folder, 'lichen_cvr_10m_3338.tif')

# Define vegetation summary inputs
tree_input = os.path.join(summary_folder, 'trees_cvr_10m_3338.tif')
decratio_input = os.path.join(summary_folder, 'deciduous_ratio_10m_3338.tif')
picratio_input = os.path.join(summary_folder, 'picea_ratio_10m_3338.tif')
shrub_input = os.path.join(summary_folder, 'shrub_cvr_10m_3338.tif')
ndshrub_input = os.path.join(summary_folder, 'ndshrub_cvr_10m_3338.tif')
erishrub_input = os.path.join(summary_folder, 'erishrub_cvr_10m_3338.tif')
eridwarf_input = os.path.join(summary_folder, 'eridwarf_cvr_10m_3338.tif')
tussock_input = os.path.join(summary_folder, 'tussock_ratio_10m_3338.tif')
wetind_input = os.path.join(summary_folder, 'wetind_cvr_10m_3338.tif')
herbac_input = os.path.join(summary_folder, 'herbac_cvr_10m_3338.tif')

# Define AKVEG floodplain types to exclude from upland burn rules
flood_mesic_types = [21, 22, 24, 212, 213, 214]
flood_wet_types = [
    23, 84, 85, 86, 87, 88,
    104, 105, 106,
    221, 222, 223, 224,
    311, 312, 313, 314, 315
]
flood_types = flood_mesic_types + flood_wet_types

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
# target_grids = ['AK010H193V063', 'AK010H187V052', 'AK010H253V049', 'AK010H266V061', 'AK010H181V118', 'AK010H211V004', 'AK010H208V015', 'AK010H258V101', 'AK010H241V065']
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
print(f'Processor {processor} of {processors} assigned {len(grid_data):,} grid(s).')
end_timing(start_time)

#### POST-PROCESS PREDICTION GRIDS
####____________________________________________________

# Create a dictionary of input names and paths
raster_paths = {
    'area': area_input,
    'regime': vrt_input,
    'bioclim': bioclim_input,
    'coast': coast_input,
    'alkaline': alkaline_input,
    'type': type_input,
    'slope': slope_input,
    'peat20': peat20_input,
    'peat40': peat40_input,
    'perm200': perm200_input,
    'mtbs': mtbs_vrt,
    'fire': fire_input,
    'neetre': neetre_input,
    'picgla': picgla_input,
    'picmar': picmar_input,
    'picsit': picsit_input,
    'tsumer': tsumer_input,
    'tsuhet': tsuhet_input,
    'abies': abies_input,
    'calnoo': calnoo_input,
    'larlar': larlar_input,
    'pinus': pinus_input,
    'brotre': brotre_input,
    'bettre': bettre_input,
    'poptre': poptre_input,
    'populbt': populbt_input,
    'alnus': alnus_input,
    'betshr': betshr_input,
    'ndsalix': ndsalix_input,
    'rubspe': rubspe_input,
    'bderishr': bderishr_input,
    'rhoshr': rhoshr_input,
    'vaculi': vaculi_input,
    'dryas': dryas_input,
    'dsalix': dsalix_input,
    'empnig': empnig_input,
    'nerishr': nerishr_input,
    'vacvit': vacvit_input,
    'forb': forb_input,
    'wetforb': wetforb_input,
    'gramin': gramin_input,
    'beach': beach_input,
    'halgra': halgra_input,
    'erivag': erivag_input,
    'mwcalama': mwcalama_input,
    'wetsed': wetsed_input,
    'wetgram': wetgram_input,
    'bromos': bromos_input,
    'feather': feather_input,
    'sphagn': sphagn_input,
    'lichen': lichen_input,
    'tree': tree_input,
    'decratio': decratio_input,
    'picratio': picratio_input,
    'shrub': shrub_input,
    'ndshrub': ndshrub_input,
    'erishrub': erishrub_input,
    'eridwarf': eridwarf_input,
    'tussock': tussock_input,
    'wetind': wetind_input,
    'herbac': herbac_input
}

# Explicit boundless-read fill values for critical layers
fill_values = {
    'area': 0,
    'regime': nodata_value,
    'mtbs': 0
}

# Iterate through input paths to open them into a dictionary
raster_sources = {name: rasterio.open(path) for name, path in raster_paths.items()}

# Precompute structuring elements for water erosion and 8-connected speckle filtering
y_grid, x_grid = np.ogrid[-2:3, -2:3]
disk_r2 = (x_grid ** 2 + y_grid ** 2) <= 4
struct8 = np.ones((3, 3), dtype=bool)

# Post-process water regime for each assigned grid
for grid_count, (_, row) in enumerate(grid_data.iterrows(), start=1):
    # Define grid code and output paths
    grid = row['grid_code']
    output_name = f'cowardin_{grid}_10m_3338.tif'
    regime_output = os.path.join(parse_folder, output_name)
    gcs_output = f'{gcs_parse_base}/{output_name}'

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

            vegetation_dict = {
                1: 'barren',
                2: 'lichen - ML2',
                3: 'moss - ML1',
                4: 'emergent persistent - EM1',
                5: 'shrub broadleaf-deciduous - SS1',
                6: 'shrub needleleaf-deciduous - SS2',
                7: 'shrub broadleaf-evergreen - SS3',
                8: 'shrub needleleaf-evergreen - SS4',
                9: 'forested broadleaf-deciduous - FO1',
                10: 'forested needleleaf-deciduous - FO2',
                11: 'forested broadleaf-evergreen - FO3',
                12: 'forested needleleaf-evergreen - FO4'
            }

            # Process barren
            vegetation_data = np.where(
                ((data['tree'] + data['shrub'] + data['herbac']
                  + data['sphagn'] + data['feather'] + data['lichen']) < 25),
                1, nodata_dst).astype(np.int16)

            # Process palustrine lichen
            vegetation_data = np.where(
                (vegetation_data == nodata_dst)
                & ((data['sphagn'] + data['feather'] + data['lichen']) >= 25)
                & ((data['tree'] + data['shrub'] + data['herbac']) <= 35)
                & (data['lichen'] >= 25),
                2, nodata_dst)

            # Process palustrine moss
            vegetation_data = np.where(
                (vegetation_data == nodata_dst)
                & ((data['sphagn'] + data['feather'] + data['lichen']) >= 25)
                & ((data['tree'] + data['shrub'] + data['herbac']) < 35)
                & (data['lichen'] < 25),
                3, vegetation_data)

            # Process palustrine persistent emergent (EM1)
            vegetation_data = np.where(
                (vegetation_data == nodata_dst)
                & ((data['tree'] + data['ndshrub']) < 35)
                & (data['herbac'] >= 35),
                4, vegetation_data)

            # Define mature, non-stunted tree conditions
            tree_criteria = (
                    (vegetation_data == nodata_dst)
                    & (data['peat20'] < 70) & (data['peat40'] < 51)
                    & (data['mtbs'] != 3) & (data['mtbs'] != 4)
                    & ((data['fire'] < 2000) | (data['fire'] >= 2015)))

            # Process palustrine forested broadleaf (FO1)
            vegetation_data = np.where(
                (vegetation_data == nodata_dst)
                & (data['tree'] >= 25)
                & (data['neetre'] < data['brotre'])
                & tree_criteria,
                9, vegetation_data)

            # Process palustrine forested needleleaf (FO4)
            vegetation_data = np.where(
                (vegetation_data == nodata_dst)
                & (data['tree'] >= 25)
                & (data['neetre'] >= data['brotre'])
                & tree_criteria,
                12, vegetation_data)

            # Process stunted palustrine trees broadleaf as shrub-scrub
            vegetation_data = np.where(
                (vegetation_data == nodata_dst)
                & ((data['tree'] + data['ndshrub']) >= 25)
                & (data['neetre'] < data['brotre'])
                & ~tree_criteria,
                5, vegetation_data)

            # Process stunted palustrine trees needleleaf as shrub-scrub
            vegetation_data = np.where(
                (vegetation_data == nodata_dst)
                & ((data['tree'] + data['ndshrub']) >= 25)
                & (data['neetre'] >= data['brotre'])
                & ~tree_criteria,
                8, vegetation_data)

            # Process palustrine shrub-scrub broadleaf
            vegetation_data = np.where(
                (vegetation_data == nodata_dst)
                & (data['shrub'] >= 25) & (data['ndshrub'] >= 15),
            )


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
final_gcs_output = f'{gcs_parse_base}/{processor:02d}_Finished.txt'
upload_to_gcs(finished_output, final_gcs_output, storage_client)
os.remove(finished_output)
print('Processing finished.')