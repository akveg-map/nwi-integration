# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Assign EPSG 3338
# Author: Timm Nawrocki
# Last Updated: 2026-12-19
# Usage: Must be executed in a Python 3.12+ installation.
# Description: "Assign EPSG 3338" registers the projection to the corresponding EPSG code for all feature classes in the NWI Alaska geopackage (downloaded from FWS).
# ---------------------------------------------------------------------------

# Import packages
import os
import sqlite3
from osgeo import osr

# Configure OSR
osr.UseExceptions()

#### SET UP DIRECTORIES AND FILES
####____________________________________________________

drive = 'C:/'
root_folder = 'ACCS_Work'

project_folder = os.path.join(drive, root_folder, 'Projects/VegetationEcology/AKVEG_Map/Data')
wetlands_folder = os.path.join(project_folder, 'data_input/surficial_wetlands')
source_geopackage = os.path.join(wetlands_folder, 'source/AK_geopackage_wetlands.gpkg')

#### ASSIGN OFFICIAL EPSG:3338 DEFINITIONS
####____________________________________________________

# Define the formal SRS from EPSG
srs = osr.SpatialReference()
srs.ImportFromEPSG(3338)
wkt1 = srs.ExportToWkt()
wkt2 = srs.ExportToWkt(['FORMAT=WKT2_2018'])

# Connect to the geopackage as a sqlite database to assign new SRS
conn = sqlite3.connect(source_geopackage)
try:
    # Create the cursor
    cur = conn.cursor()

    # Find all srs_ids currently referenced by feature layers
    cur.execute('SELECT DISTINCT srs_id FROM gpkg_geometry_columns')
    used_srs_ids = [row[0] for row in cur.fetchall()]

    # Check if the WKT2 column (definition_12_063) exists in gpkg_spatial_ref_sys
    cur.execute('PRAGMA table_info(gpkg_spatial_ref_sys)')
    srs_cols = {row[1] for row in cur.fetchall()}
    has_wkt2 = 'definition_12_063' in srs_cols

    # Update the SRS
    with conn:
        for srs_id in used_srs_ids:
            if has_wkt2:
                cur.execute(
                    '''
                    UPDATE gpkg_spatial_ref_sys
                    SET srs_name = ?,
                        organization = ?,
                        organization_coordsys_id = ?,
                        definition = ?,
                        definition_12_063 = ?
                    WHERE srs_id = ?
                    ''',
                    ('NAD83 / Alaska Albers', 'EPSG', 3338, wkt1, wkt2, srs_id)
                )
            else:
                cur.execute(
                    '''
                    UPDATE gpkg_spatial_ref_sys
                    SET srs_name = ?,
                        organization = ?,
                        organization_coordsys_id = ?,
                        definition = ?
                    WHERE srs_id = ?
                    ''',
                    ('NAD83 / Alaska Albers', 'EPSG', 3338, wkt1, srs_id)
                )

    print(f'Updated srs_id(s) {used_srs_ids} in place to EPSG:3338.')
finally:
    conn.close()
