# ---------------------------------------------------------------------------
# Simplify water regime schema
# Author: Timm Nawrocki, Alaska Center for Conservation Science
# Last Updated: 2026-12-29
# Usage: Must be executed in a Python 3.12+ installation.
# Description: 'Simplify water regime schema' simplify water regime schema to merge freshwater-tidal regimes into their equivalent freshwater regimes until a saline zonation for the state is produced, which may be integrated as a new covariate or applied as a post-hoc zonal split.
# ---------------------------------------------------------------------------

# Define execution parameters
value_col = 'regime_value'
code_col = 'regime_code'
tidal_frac = 0.10
fresh_frac = 0.90
random_state = 314

# Import packages
import os
import time
import pandas as pd
from akutils import *

#### SET UP DIRECTORIES, FILES, AND RULES
####____________________________________________________

# Set root directory
drive = 'C:/'
root_folder = 'ACCS_Work'

# Define folder structure
project_folder = os.path.join(drive, root_folder, 'Projects/VegetationEcology/AKVEG_Map/data')
sample_folder = os.path.join(project_folder, 'data_input/surficial_wetlands/sample_data')

# Define input and output files
input_parquet = os.path.join(sample_folder, 'water_regime_covariates_3338.parquet')
output_parquet = os.path.join(sample_folder, 'water_regime_covariates_merged_3338.parquet')

# Define merge rules -- (tidal_value, freshwater_value, target_code)
merge_rules = [
    (16, 3, 'C'),  # R -> C (Seasonally Flooded)
    (17, 1, 'A'),  # S -> A (Temporarily Flooded)
    (18, 6, 'F')   # T -> F (Semipermanently Flooded)
]

#### LOAD INPUT DATA AND MERGE REGIMES
####____________________________________________________

# Read extracted covariate Parquet file into a DataFrame
print('Loading input sample data...')
start_time = time.time()
input_data = pd.read_parquet(input_parquet, engine='pyarrow')

# Verify target column exists
if value_col not in input_data.columns:
    raise KeyError(f"Column '{value_col}' not found in {input_parquet}.")

orig_value_dtype = input_data[value_col].dtype
print(f'\tLoaded {len(input_data):,} total rows.')
end_timing(start_time)

# Sample and merge freshwater-tidal regimes into freshwater regimes
print('Sampling and merging freshwater-tidal regimes...')
start_time = time.time()

affected_values = {val for tidal_val, fresh_val, _ in merge_rules for val in (tidal_val, fresh_val)}

# Retain all unaffected classes (including any nodata rows) unchanged
merged_frames = [input_data.loc[~input_data[value_col].isin(affected_values)].copy()]

for tidal_val, fresh_val, target_code in merge_rules:
    fresh_df = input_data.loc[input_data[value_col] == fresh_val]
    tidal_df = input_data.loc[input_data[value_col] == tidal_val]

    if len(fresh_df) == 0:
        print(f'\tWarning: No rows found for freshwater class {fresh_val}.')
    if len(tidal_df) == 0:
        print(f'\tWarning: No rows found for freshwater-tidal class {tidal_val}.')

    # Randomly select 90% of freshwater sites and 10% of freshwater-tidal sites
    fresh_sample = fresh_df.sample(frac=fresh_frac, random_state=random_state).copy()
    tidal_sample = tidal_df.sample(frac=tidal_frac, random_state=random_state).copy()

    # Reassign merged tidal samples to the target freshwater value and code
    tidal_sample[value_col] = fresh_val
    if code_col in tidal_sample.columns:
        tidal_sample[code_col] = target_code

    merged_frames.extend([fresh_sample, tidal_sample])

    total_merged = len(fresh_sample) + len(tidal_sample)
    print(f'\tMerged {tidal_val} -> {fresh_val} ({target_code}): '
          f'{len(fresh_sample):,}/{len(fresh_df):,} freshwater + '
          f'{len(tidal_sample):,}/{len(tidal_df):,} tidal = '
          f'{total_merged:,} total')

# Combine all subsets and restore original column dtype
output_data = pd.concat(merged_frames, ignore_index=True)
output_data[value_col] = output_data[value_col].astype(orig_value_dtype)

# Print final class count summary
print('\nFinal class counts:')
for cls_val, cls_cnt in output_data[value_col].value_counts(dropna=False).sort_index().items():
    print(f'\tClass {cls_val}: {cls_cnt:,}')

# Export merged training dataset to Parquet
print(f'\nWriting merged dataset ({len(output_data):,} rows) to {output_parquet}...')
output_data.to_parquet(output_parquet, engine='pyarrow', compression='snappy', index=False)
end_timing(start_time)
