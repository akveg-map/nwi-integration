# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Assign NWI water regime
# Author: Timm Nawrocki
# Last Updated: 2026-12-19
# Usage: Must be executed in a Python 3.12+ installation.
# Description: "Assign NWI water regime" creates a new field in the NWI wetland feature class to store the water regime value code assigned through a metadata dictionary.
# ---------------------------------------------------------------------------

# Set execution parameters
nodata_value = -128
chunk_size = 100000

# Import packages
import os
import re
import time
import sqlite3
import collections
from akutils import *

#### SET UP DIRECTORIES, FILES, AND FIELDS
####____________________________________________________

# Set root directory
drive = 'C:/'
root_folder = 'ACCS_Work'

# Define folder structure
project_folder = os.path.join(drive, root_folder, 'Projects/VegetationEcology/AKVEG_Map/Data')
wetlands_folder = os.path.join(project_folder, 'data_input/surficial_wetlands')
source_geopackage = os.path.join(wetlands_folder, 'source/AK_geodatabase_wetlands.gpkg')

# Define input layer and fields
wetlands_input = 'AK_Wetlands_3338'
attribute_field = 'ATTRIBUTE'
regime_field = 'water_regime'

# Define Cowardin water regime metadata -- value: (letter_code, is_tidal, description)
regime_metadata = {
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

# Derive lookup dictionary for letter value
regime_dict = {meta[0]: val for val, meta in regime_metadata.items()}

#### POPULATE WATER REGIME FIELD
####____________________________________________________
print(f'Updating {regime_field} field in {wetlands_input} via sqlite3...')
start_time = time.time()

# Compile regex to extract the last uppercase letter
regime_pattern = re.compile(r'([A-Z])[^A-Z]*$')
value_counts = collections.Counter()

# Connect to GeoPackage (SQLite database)
conn = sqlite3.connect(source_geopackage)
try:
    read_cur = conn.cursor()
    write_cur = conn.cursor()

    # Check existing columns in the feature table
    read_cur.execute(f'PRAGMA table_info("{wetlands_input}")')
    existing_cols = [row[1] for row in read_cur.fetchall()]
    if not existing_cols:
        raise RuntimeError(f'Layer "{wetlands_input}" not found in {source_geopackage}.')

    # Drop existing water_regime column if present, then add a fresh INTEGER column
    if regime_field in existing_cols:
        print(f'Removing existing field: {regime_field}')
        write_cur.execute(f'ALTER TABLE "{wetlands_input}" DROP COLUMN "{regime_field}"')
    write_cur.execute(f'ALTER TABLE "{wetlands_input}" ADD COLUMN "{regime_field}" INTEGER')

    # Stream rowid and ATTRIBUTE in chunks and update in bulk
    read_cur.execute(f'SELECT rowid, "{attribute_field}" FROM "{wetlands_input}"')
    update_sql = f'UPDATE "{wetlands_input}" SET "{regime_field}" = ? WHERE rowid = ?'
    while True:
        rows = read_cur.fetchmany(chunk_size)
        if not rows:
            break
        updates = []
        for rowid, attr_val in rows:
            match = regime_pattern.search(str(attr_val)) if attr_val is not None else None
            regime_val = regime_dict.get(match.group(1), nodata_value) if match else nodata_value
            updates.append((regime_val, rowid))
            value_counts[regime_val] += 1
        write_cur.executemany(update_sql, updates)

    # Commit changes
    conn.commit()
except Exception:
    conn.rollback()
    raise
finally:
    conn.close()
end_timing(start_time)

# Print spot-check summary
print('\nFeature count summary:')
for value, count in sorted(value_counts.items()):
    label = regime_metadata[value][0] if value in regime_metadata else 'NoData'
    print(f'  {value:>4} ({label}): {count:,}')
