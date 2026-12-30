# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Train and validate random forest multiclassification
# Author: Timm Nawrocki
# Last Updated: 2026-12-29
# Usage: Must be executed in a Python 3.12+ installation.
# Description: 'Train and validate random forest multiclassification' trains, exports, and validates a random forest classifier for NWI water regime classes using 100 km spatial block cross-validation.
# ---------------------------------------------------------------------------

# Define execution parameters
obs_class = 'original_value'
nodata_value = -32768
min_class_samples = 5000

# Import packages
import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.utils import shuffle
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from akutils import *

#### SET UP DIRECTORIES, FILES, AND FIELDS
####____________________________________________________

# Set root directory
drive = 'C:/'
root_folder = 'ACCS_Work'

# Define folder structure
project_folder = os.path.join(drive, root_folder, 'Projects/VegetationEcology/AKVEG_Map/data')
sample_folder = os.path.join(project_folder, 'data_input/surficial_wetlands/sample_data')
model_folder = os.path.join(project_folder,
                            f'data_output/surficial_data/water_regime_20261220/model_{obs_class}')
os.makedirs(model_folder, exist_ok=True)

# Define input file
training_parquet = os.path.join(sample_folder, 'water_regime_covariates_merged_3338.parquet')

# Define output files tagged by response column so runs do not overwrite each other
classifier_output = os.path.join(model_folder, f'water_regime_{obs_class}_classifier.joblib')
results_output = os.path.join(model_folder, f'water_regime_{obs_class}_results.parquet')
importance_output = os.path.join(model_folder, f'water_regime_{obs_class}_importances.csv')
confusion_output = os.path.join(model_folder, f'water_regime_{obs_class}_confusion_matrix.xlsx')

# Define covariate sets
predictor_env = ['coast', 'stream', 'river', 'wetness',
                 'elevation', 'exposure', 'heatload', 'position',
                 'aspect', 'relief', 'roughness', 'slope',
                 'summer', 'january', 'precip']
predictor_s1 = ['s1_1_vha', 's1_1_vhd', 's1_1_vva', 's1_1_vvd',
                's1_2_vha', 's1_2_vhd', 's1_2_vva', 's1_2_vvd',
                's1_3_vha', 's1_3_vhd', 's1_3_vva', 's1_3_vvd']
predictor_s2 = [f's2_{i}_{band}' for i in range(1, 6) for band in
                ['blue', 'green', 'red', 'redge1', 'redge2', 'redge3', 'nir',
                 'redge4', 'swir1', 'swir2', 'nbr', 'ngrdi', 'ndmi', 'ndsi',
                 'ndvi', 'ndwi']]
predictor_cvr = ['alnus', 'bderishr', 'beach', 'betshr', 'bettre', 'brotre',
                 'dryas', 'dsalix', 'empnig', 'erivag', 'feather', 'forb', 'gramin',
                 'halgra', 'lichen', 'mwcalama', 'ndsalix', 'neetre', 'nerishr',
                 'picgla', 'picmar', 'picsit', 'poptre', 'populbt', 'rhoshr',
                 'rubspe', 'sphagn', 'tsuhet', 'tsumer', 'vaculi', 'vacvit',
                 'water', 'wetforb', 'wetsed']
predictor_anc = ['relelev_32_10k']
predictor_soil = ['peat_20cm', 'peat_40cm', 'permafrost_200cm']

# Dynamically build predictor_all list from selected covariate sets
predictor_names = ['env', 's1', 's2', 'cvr', 'anc', 'soil']
predictor_map = {
    'env': predictor_env,
    's1': predictor_s1,
    's2': predictor_s2,
    'cvr': predictor_cvr,
    'anc': predictor_anc,
    'soil': predictor_soil
}
predictor_all = []
for name in predictor_names:
    if name in predictor_map:
        predictor_all.extend(predictor_map[name])
    else:
        print(f'Warning: Predictor set {name} not recognized and will be skipped.')
if not predictor_all:
    raise ValueError('No valid predictor sets were provided. Exiting.')

# Define spatial group, coordinate, and metadata field names (always preserve both targets without duplicates)
validation_col = 'valid'
coord_cols = ['cent_x', 'cent_y']
meta_cols = coord_cols + ['grid_code', 'valid_code', validation_col,
                          'regime_value', 'regime_code', 'original_value', 'original_code']

# Define Cowardin water regime metadata -- value: (regime_code, regime_type, regime_name)
regime_metadata = {
    0:  'X - Non-wetland',
    1:  'A - Freshwater Temporarily Flooded',
    2:  'B - Freshwater Seasonally Saturated',
    3:  'C - Freshwater Seasonally Flooded',
    4:  'D - Freshwater Continuously Saturated',
    5:  'E - Freshwater Seasonally Flooded/Saturated',
    6:  'F - Freshwater Semipermanently Flooded',
    7:  'G - Freshwater Intermittently Exposed',
    8:  'H - Freshwater Permanently Flooded',
    9:  'J - Freshwater Intermittently Flooded',
    10: 'K - Freshwater Artificially Flooded',
    11: 'L - Subtidal',
    12: 'M - Tidal Irregularly Exposed',
    13: 'N - Tidal Regularly Flooded',
    14: 'P - Tidal Irregularly Flooded',
    15: 'Q - Freshwater-Tidal Regularly Flooded',
    16: 'R - Freshwater-Tidal Seasonally Flooded',
    17: 'S - Freshwater-Tidal Temporarily Flooded',
    18: 'T - Freshwater-Tidal Semipermanently Flooded',
    19: 'V - Freshwater-Tidal Permanently Flooded'
}

# Create a standardized parameter set for the random forest classifier
classifier_params = {
    'n_estimators': 100,
    'criterion': 'gini',
    'max_depth': 25,
    'min_samples_split': 20,
    'min_samples_leaf': 10,
    'min_weight_fraction_leaf': 0.0,
    'max_features': 'sqrt',
    'bootstrap': True,
    'max_samples': 0.5,
    'oob_score': False,
    'warm_start': False,
    'class_weight': None,
    'n_jobs': 8,
    'random_state': 314
}

# Define spatial group cross-validation splitter
outer_cv_splits = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=314)

#### PREPARE INPUT DATA
####____________________________________________________

# Read extracted covariate Parquet file into a DataFrame
print(f'Loading input data for {obs_class}...')
start_time = time.time()
input_data = pd.read_parquet(training_parquet, engine='pyarrow')

# Verify target column exists and filter out nodata (-32768) or NaN target rows
if obs_class not in input_data.columns:
    raise KeyError(f"Target column '{obs_class}' not found in {training_parquet}.")

n_initial = len(input_data)
valid_target = input_data[obs_class].notna() & (input_data[obs_class] != nodata_value)
n_dropped_nodata = int((~valid_target).sum())
if n_dropped_nodata > 0:
    print(f'\tDropped {n_dropped_nodata:,} rows with missing/nodata ({nodata_value}) in {obs_class}.')
input_data = input_data.loc[valid_target].reset_index(drop=True)

# Optionally filter ultra-rare classes below min_class_samples
if min_class_samples is not None:
    class_counts = input_data[obs_class].value_counts()
    keep_classes = class_counts[class_counts >= min_class_samples].index
    dropped_classes = class_counts[class_counts < min_class_samples]
    if len(dropped_classes) > 0:
        print(f'\tDropping {len(dropped_classes)} rare class(es) with < {min_class_samples:,} samples:')
        for cls_val, cls_cnt in dropped_classes.sort_index().items():
            print(f'\t\tClass {cls_val}: {cls_cnt:,} samples')
        input_data = input_data.loc[input_data[obs_class].isin(keep_classes)].reset_index(drop=True)

if len(input_data) == 0:
    raise RuntimeError(f'No valid training rows remain after filtering {obs_class}.')

# Warn if any retained class has fewer samples than CV folds
remaining_counts = input_data[obs_class].value_counts().sort_index()
sparse_classes = remaining_counts[remaining_counts < outer_cv_splits.n_splits]
if len(sparse_classes) > 0:
    print(f'\tWarning: {len(sparse_classes)} class(es) have fewer than {outer_cv_splits.n_splits} samples '
          f'and may be absent from some CV folds: {sparse_classes.to_dict()}')

# Shuffle rows and reset index
shuffled_data = shuffle(input_data, random_state=314).reset_index(drop=True)

# Extract feature matrix, target array, and 100 km spatial block group IDs
X_all = shuffled_data[predictor_all].to_numpy(dtype=np.float32)
y_all = shuffled_data[obs_class].to_numpy(dtype=np.int32)
groups_all = shuffled_data[validation_col].to_numpy(dtype=np.int32)
meta_data = shuffled_data[meta_cols].copy()

# Free intermediate DataFrames before model fitting
del input_data, shuffled_data

# Report dataset dimensions and unique spatial group count
n_groups = len(np.unique(groups_all))
print(f'Loaded {X_all.shape[0]:,} training samples ({n_initial:,} total) with {X_all.shape[1]} covariates '
      f'across {len(remaining_counts)} classes and {n_groups:,} spatial blocks.')
end_timing(start_time)

# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# PART 1: TRAIN FINAL MODEL ON FULL DATASET
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #

# Print section header for final model training
print('\n' + '=' * 50)
print(f'PART 1: TRAINING FINAL MODEL')
print('=' * 50)

#### TRAIN AND EXPORT FINAL MODEL
####____________________________________________________

# Start timing for final model training
print('Training and exporting final model...')
start_time = time.time()

# Train final random forest classifier on the full dataset
print('\tTraining final classifier...')
final_classifier = RandomForestClassifier(**classifier_params)
final_classifier.fit(X_all, y_all)

# Export final classifier to disk using joblib compression
joblib.dump(final_classifier, classifier_output, compress=3)
del final_classifier
end_timing(start_time)

# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# PART 2: PERFORM SPATIAL CROSS-VALIDATION
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #

# Print section header for spatial cross-validation
print('\n' + '=' * 50)
print(f'PART 2: PERFORMING SPATIAL CROSS-VALIDATION')
print('=' * 50)

#### CONDUCT MODEL VALIDATION
####____________________________________________________

# Pre-allocate arrays for out-of-fold predictions and fold assignments
oof_preds = np.empty(len(y_all), dtype=np.int32)
oof_split = np.empty(len(y_all), dtype=np.int16)
importance_frames = []

# Iterate through spatial group cross-validation folds without duplicating the dataset in RAM
for outer_cv_i, (train_idx, test_idx) in enumerate(
        outer_cv_splits.split(X_all, y_all, groups=groups_all), start=1):
    # Start timing for current spatial fold
    print(f'Conducting outer spatial CV iteration {outer_cv_i} of {outer_cv_splits.n_splits}...')
    iter_start_time = time.time()

    # Slice training and test arrays for current fold
    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_test = X_all[test_idx]

    # Train fold classifier
    print('\tTraining outer classifier...')
    outer_classifier = RandomForestClassifier(**classifier_params)
    outer_classifier.fit(X_train, y_train)

    # Record feature importances for current fold
    classifier_imp = pd.DataFrame({
        'covariate': predictor_all,
        'importance': outer_classifier.feature_importances_,
        'component': 'classifier',
        'outer_cv_i': outer_cv_i
    })
    importance_frames.append(classifier_imp)

    # Predict held-out spatial blocks and store out-of-fold results
    print('\tPredicting outer test data...')
    oof_preds[test_idx] = outer_classifier.predict(X_test)
    oof_split[test_idx] = outer_cv_i

    # Release fold classifier from memory and stop timing
    del outer_classifier
    end_timing(iter_start_time)

#### CALCULATE PERFORMANCE AND STORE VALIDATION RESULTS
####____________________________________________________

# Start timing for metrics calculation and export
print('Calculating performance metrics and storing validation results...')
start_time = time.time()

# Assemble validation results and feature importance DataFrames
outer_results = meta_data.assign(
    obs_class=y_all,
    pred_class=oof_preds,
    outer_split_n=oof_split
)
importance_results = pd.concat(importance_frames, ignore_index=True)

# Identify unique sorted class values present in the filtered dataset
class_values = sorted(np.unique(y_all).tolist())

# Generate confusion matrix
cm = confusion_matrix(y_all, oof_preds, labels=class_values)

# Calculate per-class recall (producer's accuracy) and precision (user's accuracy)
with np.errstate(divide='ignore', invalid='ignore'):
    recall = np.nan_to_num(np.diag(cm) / np.sum(cm, axis=1))
    precision = np.nan_to_num(np.diag(cm) / np.sum(cm, axis=0))

# Calculate overall accuracy
overall_acc = np.sum(np.diag(cm)) / np.sum(cm)

# Export full confusion matrix workbook to Excel
export_confusion_matrix_excel(
    cm, class_values, regime_metadata, confusion_output
)

# Export validation predictions to Parquet and feature importances to CSV
outer_results.to_parquet(results_output, engine='pyarrow', compression='snappy', index=False)
importance_results.to_csv(importance_output, header=True, index=False, sep=',', encoding='utf-8')

# Print final validation score to console and stop timing
print(f'\n--- Final Spatial CV Validation Metrics ({obs_class}) ---')
print(f'Overall Accuracy: {round(overall_acc * 100, 1)}%')
end_timing(start_time)
