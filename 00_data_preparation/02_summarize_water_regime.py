# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Summarize NWI water regime
# Author: Timm Nawrocki
# Last Updated: 2026-12-21
# Usage: Must be executed in a Python 3.12+ installation.
# Description: "Summarize NWI water regime" calculates the percentages of data for each water class. Percentages are calculated by number of polygons rather than by area.
# ---------------------------------------------------------------------------

# Import packages
import os
import time
import pandas as pd
from akutils import *

#### SET UP DIRECTORIES, FILES, AND LOOKUPS
####____________________________________________________

# Set root directory
drive = 'C:/'
root_folder = 'ACCS_Work'

# Define local folder structure
project_folder = os.path.join(drive, root_folder, 'Projects/VegetationEcology/AKVEG_Map/data')
source_folder = os.path.join(project_folder, 'data_input/surficial_wetlands/source_data')

# Define input files
audit_input = os.path.join(source_folder, 'nwi_attribute_check.csv')

# Define output files
summary_output = os.path.join(source_folder, 'nwi_water_regime_summary.csv')

# Define Cowardin water regime names (letter_code -> descriptive name)
regime_names = {
    'A': 'Temporarily Flooded',
    'B': 'Seasonally Saturated',
    'C': 'Seasonally Flooded',
    'D': 'Continuously Saturated',
    'E': 'Seasonally Flooded/Saturated',
    'F': 'Semipermanently Flooded',
    'G': 'Intermittently Exposed',
    'H': 'Permanently Flooded',
    'J': 'Intermittently Flooded',
    'K': 'Artificially Flooded',
    'L': 'Subtidal',
    'M': 'Irregularly Exposed',
    'N': 'Regularly Flooded',
    'P': 'Irregularly Flooded',
    'Q': 'Regularly Flooded',
    'R': 'Seasonally Flooded',
    'S': 'Temporarily Flooded',
    'T': 'Semipermanently Flooded',
    'V': 'Permanently Flooded'
}

# Define Cowardin tidal vs. freshwater regime groups
regime_types = {
    'A': 'Freshwater',       'B': 'Freshwater',       'C': 'Freshwater',
    'D': 'Freshwater',       'E': 'Freshwater',       'F': 'Freshwater',
    'G': 'Freshwater',       'H': 'Freshwater',       'J': 'Freshwater',
    'K': 'Freshwater',
    'L': 'Saltwater Tidal',  'M': 'Saltwater Tidal',  'N': 'Saltwater Tidal',
    'P': 'Saltwater Tidal',
    'Q': 'Freshwater Tidal', 'R': 'Freshwater Tidal', 'S': 'Freshwater Tidal',
    'T': 'Freshwater Tidal', 'V': 'Freshwater Tidal'
}

#### SUMMARIZE WATER REGIME AUDIT TABLE
####____________________________________________________
print('Summarizing mapped water regimes...')
start_time = time.time()

# Read audit CSV and filter to mapped ATTRIBUTE codes
audit_data = pd.read_csv(audit_input)
mapped_data = audit_data[audit_data['status'] == 'mapped'].copy()

# Aggregate polygon counts and distinct ATTRIBUTE codes by water regime
summary_data = (
    mapped_data
    .groupby(['regime_code', 'regime_value'], as_index=False)
    .agg(
        polygon_count=('polygon_count', 'sum'),
        distinct_codes=('attribute', 'count')
    )
)

# Attach regime descriptions, tidal/freshwater group, and percentage of mapped polygons
total_mapped = summary_data['polygon_count'].sum()
summary_data['regime_name'] = summary_data['regime_code'].map(regime_names)
summary_data['regime_type'] = summary_data['regime_code'].map(regime_types)
summary_data['pct_of_total'] = (summary_data['polygon_count'] / total_mapped * 100).round(4)

# Reorder columns and sort by descending polygon count
summary_data = (
    summary_data[[
        'regime_code',
        'regime_name',
        'regime_type',
        'regime_value',
        'polygon_count',
        'pct_of_total',
        'distinct_codes'
    ]]
    .sort_values(by='polygon_count', ascending=False)
    .reset_index(drop=True)
)

# Export summary table to local CSV
summary_data.to_csv(summary_output, index=False)
end_timing(start_time)
