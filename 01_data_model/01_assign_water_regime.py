# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Assign NWI water regime
# Author: Timm Nawrocki
# Last Updated: 2026-12-20
# Usage: Must be executed in a Python 3.12+ installation.
# Description: "Assign NWI water regime" creates a new field in the NWI wetland feature class to store the water regime value code assigned through a metadata dictionary.
# ---------------------------------------------------------------------------

# Set execution parameters
nodata_value = -128

# Import packages
import os
import re
import time
import sqlite3
from akutils import *

#### SET UP DIRECTORIES, FILES, AND FIELDS
####____________________________________________________

# Set root directory
drive = 'C:/'
root_folder = 'ACCS_Work'

# Define folder structure
project_folder = os.path.join(drive, root_folder, 'Projects/VegetationEcology/AKVEG_Map/Data')
wetlands_folder = os.path.join(project_folder, 'data_input/surficial_wetlands')
source_geopackage = os.path.join(wetlands_folder, 'source/AK_geopackage_wetlands.gpkg')

if not os.path.exists(source_geopackage):
    raise FileNotFoundError(f'GeoPackage not found: {source_geopackage}')

# Define input layer and fields
wetlands_input = 'AK_Wetlands'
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
print(f'Updating {regime_field} field in {wetlands_input}...')
start_time = time.time()

# Compile regex to extract the last uppercase letter
regime_pattern = re.compile(r'([A-Z])[^A-Z]*$')

# Connect to geopackage (SQLite database)
conn = sqlite3.connect(source_geopackage)
conn.isolation_level = None  # Enable explicit transaction control for DDL + DML

# Create a cursor
cur = conn.cursor()

try:
    # Tune SQLite PRAGMAs for high-RAM bulk updates
    cur.execute('PRAGMA cache_size = -4000000')   # 4 GB page cache in RAM
    cur.execute('PRAGMA temp_store = MEMORY')     # Keep temp tables in RAM
    cur.execute('PRAGMA synchronous = NORMAL')    # Reduce disk fsync overhead
    cur.execute('PRAGMA mmap_size = 8589934592')  # 8 GB memory-mapped I/O

    # Check existing columns in the feature table
    cur.execute(f'PRAGMA table_info("{wetlands_input}")')
    existing_cols = [row[1] for row in cur.fetchall()]
    if not existing_cols:
        raise RuntimeError(f'Layer "{wetlands_input}" not found in {source_geopackage}.')

    # Save existing triggers on the table so they can be restored after the update
    print('\tSaving existing triggers...')
    cur.execute(
        'SELECT name, sql FROM sqlite_master WHERE type = "trigger" AND tbl_name = ?',
        (wetlands_input,)
    )
    saved_triggers = cur.fetchall()

    # Extract distinct ATTRIBUTE strings and parse once in Python
    print('\tParsing distinct attribute codes...')
    cur.execute(f'SELECT DISTINCT "{attribute_field}" FROM "{wetlands_input}" WHERE "{attribute_field}" IS NOT NULL')
    mapping = []
    for (attr_val,) in cur.fetchall():
        match = regime_pattern.search(str(attr_val))
        if match:
            regime_val = regime_dict.get(match.group(1), nodata_value)
            if regime_val != nodata_value:
                mapping.append((attr_val, regime_val))
    print(f'\tMapped {len(mapping):,} distinct valid attribute codes.')

    # Begin explicit transaction
    cur.execute('BEGIN')

    # Temporarily drop spatial index triggers (geometry is not being modified)
    print('\tDropping spatial index triggers...')
    for trig_name, _ in saved_triggers:
        cur.execute(f'DROP TRIGGER "{trig_name}"')

    # Drop existing water_regime column if present, then add fresh column defaulting to nodata_value
    if regime_field in existing_cols:
        print(f'\tRemoving existing field: {regime_field}')
        cur.execute(f'ALTER TABLE "{wetlands_input}" DROP COLUMN "{regime_field}"')
    cur.execute(f'ALTER TABLE "{wetlands_input}" ADD COLUMN "{regime_field}" INTEGER DEFAULT {nodata_value}')

    # Load lookup mapping into an in-memory temp table
    cur.execute('CREATE TEMP TABLE _regime_map (attr TEXT PRIMARY KEY, val INTEGER) WITHOUT ROWID')
    cur.executemany('INSERT INTO _regime_map (attr, val) VALUES (?, ?)', mapping)

    # Perform single set-based UPDATE inside SQLite
    print('\tExecuting bulk SQL update...')
    cur.execute(f'''
        UPDATE "{wetlands_input}"
        SET "{regime_field}" = _regime_map.val
        FROM _regime_map
        WHERE "{wetlands_input}"."{attribute_field}" = _regime_map.attr
    ''')

    # Restore all saved triggers
    print('\tRestoring spatial index triggers...')
    for _, trig_sql in saved_triggers:
        cur.execute(trig_sql)

    # Commit changes
    cur.execute('COMMIT')

    # Query feature count summary directly in SQL
    print('\tQuerying feature count summary...')
    cur.execute(f'SELECT "{regime_field}", COUNT(*) FROM "{wetlands_input}" GROUP BY "{regime_field}" ORDER BY "{regime_field}"')
    summary_rows = cur.fetchall()

except Exception:
    if conn.in_transaction:
        cur.execute('ROLLBACK')
    raise
finally:
    conn.close()
end_timing(start_time)

# Print spot-check summary
print('\nFeature count summary:')
for value, count in summary_rows:
    label = regime_metadata[value][0] if value in regime_metadata else 'NoData'
    print(f'  {value:>4} ({label}): {count:,}')
