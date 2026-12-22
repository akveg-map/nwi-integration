# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Audit NWI water regime
# Author: Timm Nawrocki
# Last Updated: 2026-12-21
# Usage: Must be executed in a Python 3.12+ installation.
# Description: "Audit NWI water regime" performs a read only compilation of all ATTRIBUTE codes and corresponding Cowardin water regimes to assess code mapping and completeness.
# ---------------------------------------------------------------------------

# Set execution parameters
nodata_value = -128

# Import packages
import os
import re
import time
import sqlite3
from pathlib import Path
import pandas as pd
from akutils import *

#### SET UP DIRECTORIES, FILES, AND FIELDS
####____________________________________________________

# Set root directory
drive = 'C:/'
root_folder = 'ACCS_Work'

# Define local folder structure and GeoPackage path
project_folder = os.path.join(drive, root_folder, 'Projects/VegetationEcology/AKVEG_Map/data')
source_folder = os.path.join(project_folder, 'data_input/surficial_wetlands/source_data')
source_geopackage = os.path.join(source_folder, 'AK_geopackage_wetlands.gpkg')

# Define input files and fields
wetlands_input = 'AK_Wetlands'
attribute_field = 'ATTRIBUTE'

# Define output files
audit_output = os.path.join(source_folder, 'nwi_attribute_check.csv')

# Define Cowardin water regime lookup (letter_code -> integer value)
regime_dict = {
    'A': 1,  'B': 2,  'C': 3,  'D': 4,  'E': 5,
    'F': 6,  'G': 7,  'H': 8,  'J': 9,  'K': 10,
    'L': 11, 'M': 12, 'N': 13, 'P': 14, 'Q': 15,
    'R': 16, 'S': 17, 'T': 18, 'V': 19
}

# Compile structural Cowardin regex to capture the water regime modifier letter
regime_pattern = re.compile(
    r'^[MERLP][1-5]?[A-Z]{2}[1-7]?(?:/(?:[A-Z]{2}[1-7]?|[1-7]))?([A-HJ-NP-TV])[a-z0-9]*$'
)

#### QUERY AND AUDIT ATTRIBUTE CODES
####____________________________________________________
print(f'Auditing {attribute_field} values in {wetlands_input}...')
start_time = time.time()

# Build Windows-safe read-only SQLite URI and open GeoPackage
gpkg_uri = f'{Path(source_geopackage).resolve().as_uri()}?mode=ro'
conn = sqlite3.connect(gpkg_uri, uri=True)

# Configure SQLite for high-RAM read-only scanning (128 GB workstation)
conn.execute('PRAGMA cache_size = -16777216;')    # 16 GB page cache in RAM
conn.execute('PRAGMA mmap_size = 68719476736;')   # 64 GB memory-mapped I/O
conn.execute('PRAGMA temp_store = MEMORY;')       # Keep GROUP BY aggregation in RAM
conn.execute('PRAGMA threads = 4;')               # Enable helper threads for sorting

# Count polygons per distinct ATTRIBUTE code
cur = conn.cursor()
cur.execute(f'SELECT "{attribute_field}", COUNT(*) FROM "{wetlands_input}" GROUP BY "{attribute_field}"')
rows = cur.fetchall()
conn.close()

# Evaluate regex against each distinct ATTRIBUTE value and record mapping status
records = []
for attr, count in rows:
    # Flag null ATTRIBUTE values as unmapped
    if attr is None:
        records.append({
            'attribute': '<NULL>',
            'status': 'unmapped',
            'regime_code': '',
            'regime_value': nodata_value,
            'polygon_count': int(count)
        })
        continue

    # Match non-null ATTRIBUTE strings against the structural Cowardin pattern
    attr_str = str(attr).strip()
    match = regime_pattern.match(attr_str)
    if match:
        code = match.group(1)
        records.append({
            'attribute': attr_str,
            'status': 'mapped',
            'regime_code': code,
            'regime_value': regime_dict[code],
            'polygon_count': int(count)
        })
    else:
        records.append({
            'attribute': attr_str,
            'status': 'unmapped',
            'regime_code': '',
            'regime_value': nodata_value,
            'polygon_count': int(count)
        })

# Assemble audit table with unmapped codes sorted to the top by descending polygon count
audit_data = pd.DataFrame(records).sort_values(
    by=['status', 'polygon_count'],
    ascending=[False, False]
).reset_index(drop=True)

# Export audit table to local CSV
audit_data.to_csv(audit_output, index=False)
end_timing(start_time)
