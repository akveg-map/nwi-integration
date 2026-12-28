# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Train and validate random forest multiclassification
# Author: Timm Nawrocki
# Last Updated: 2026-12-26
# Usage: Must be executed in a Python 3.12+ installation.
# Description: 'Train and validate random forest multiclassification' trains, exports, and validates a random forest classifier for NWI water regime classes using 100 km spatial block cross-validation.
# ---------------------------------------------------------------------------

# Define execution parameters
obs_class = 'regime_value'
nodata_value = -32768
min_class_samples = 5000

# Import packages
import os
import time
import joblib
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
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
training_parquet = os.path.join(sample_folder, 'water_regime_covariates_3338.parquet')

# Define output files tagged by response column so runs do not overwrite each other
classifier_output = os.path.join(model_folder, f'water_regime_{obs_class}_classifier.joblib')
results_output = os.path.join(model_folder, f'water_regime_{obs_class}_results.parquet')
importance_output = os.path.join(model_folder, f'water_regime_{obs_class}_importances.csv')
metrics_output = os.path.join(model_folder, f'water_regime_{obs_class}_accuracy_metrics.txt')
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
    0:  ('X', 'Non-wetland', 'Non-wetland'),
    1:  ('A', 'Freshwater', 'Temporarily Flooded'),
    2:  ('B', 'Freshwater', 'Seasonally Saturated'),
    3:  ('C', 'Freshwater', 'Seasonally Flooded'),
    4:  ('D', 'Freshwater', 'Continuously Saturated'),
    5:  ('E', 'Freshwater', 'Seasonally Flooded/Saturated'),
    6:  ('F', 'Freshwater', 'Semipermanently Flooded'),
    7:  ('G', 'Freshwater', 'Intermittently Exposed'),
    8:  ('H', 'Freshwater', 'Permanently Flooded'),
    9:  ('J', 'Freshwater', 'Intermittently Flooded'),
    10: ('K', 'Freshwater', 'Artificially Flooded'),
    11: ('L', 'Saltwater Tidal', 'Subtidal'),
    12: ('M', 'Saltwater Tidal', 'Irregularly Exposed'),
    13: ('N', 'Saltwater Tidal', 'Regularly Flooded'),
    14: ('P', 'Saltwater Tidal', 'Irregularly Flooded'),
    15: ('Q', 'Freshwater Tidal', 'Regularly Flooded'),
    16: ('R', 'Freshwater Tidal', 'Seasonally Flooded'),
    17: ('S', 'Freshwater Tidal', 'Temporarily Flooded'),
    18: ('T', 'Freshwater Tidal', 'Semipermanently Flooded'),
    19: ('V', 'Freshwater Tidal', 'Permanently Flooded')
}

# Create a standardized parameter set for the random forest classifier
classifier_params = {
    'n_estimators': 100,
    'criterion': 'gini',
    'max_depth': None,
    'min_samples_split': 10,
    'min_samples_leaf': 5,
    'min_weight_fraction_leaf': 0.0,
    'max_features': 'sqrt',
    'bootstrap': True,
    'max_samples': 1.0,
    'oob_score': False,
    'warm_start': False,
    'class_weight': None,
    'n_jobs': 8,
    'random_state': 314
}

# Define spatial group cross-validation splitter
outer_cv_splits = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=314)


#### DEFINE FUNCTIONS
####____________________________________________________

def export_confusion_matrix_excel(cm, class_labels, class_names, regime_metadata,
                                  output_path, obs_class='regime_value'):
    """
    Export a formatted confusion matrix Excel workbook with three sheets:
    1. 'Confusion Matrix': raw counts with row/column totals, producer's accuracy,
       user's accuracy, and overall accuracy formulas.
    2. 'Row-Normalized (%)': observed-class percentages highlighting omission errors.
    3. 'Class Accuracy': per-class summary table (counts, recall, precision, F1).
    """
    wb = openpyxl.Workbook()
    n_classes = len(class_labels)

    # Define shared formatting styles
    header_fill = PatternFill(start_color='1E4D5C', end_color='1E4D5C', fill_type='solid')
    sub_fill = PatternFill(start_color='2E6B7E', end_color='2E6B7E', fill_type='solid')
    diag_fill = PatternFill(start_color='D9EFE7', end_color='D9EFE7', fill_type='solid')
    total_fill = PatternFill(start_color='E8EFF2', end_color='E8EFF2', fill_type='solid')
    acc_fill = PatternFill(start_color='F4F7F9', end_color='F4F7F9', fill_type='solid')
    overall_fill = PatternFill(start_color='D6E6EE', end_color='D6E6EE', fill_type='solid')

    title_font = Font(name='Calibri', size=13, bold=True, color='163A46')
    header_font = Font(name='Calibri', size=10, bold=True, color='FFFFFF')
    bold_font = Font(name='Calibri', size=10, bold=True, color='1F2933')
    body_font = Font(name='Calibri', size=10, color='1F2933')
    diag_font = Font(name='Calibri', size=10, bold=True, color='14533D')

    thin_side = Side(border_style='thin', color='CFD8DC')
    med_side = Side(border_style='medium', color='1E4D5C')
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
    total_border = Border(left=thin_side, right=thin_side, top=med_side, bottom=thin_side)

    # Build concise predicted column headers (e.g., "0 (X)")
    short_labels = []
    for label in class_labels:
        code = regime_metadata[label][0] if label in regime_metadata else '?'
        short_labels.append(f'{label} ({code})')

    # --- Sheet 1: Confusion Matrix (Counts) ---
    ws_cm = wb.active
    ws_cm.title = 'Confusion Matrix'

    first_pred_col = 2
    last_pred_col = first_pred_col + n_classes - 1
    total_col = last_pred_col + 1
    prod_col = last_pred_col + 2

    title_row = 1
    banner_row = 3
    header_row = 4
    first_data_row = 5
    last_data_row = first_data_row + n_classes - 1
    total_row = last_data_row + 1
    user_row = last_data_row + 2

    ws_cm.merge_cells(start_row=title_row, start_column=1, end_row=title_row, end_column=prod_col)
    ws_cm.cell(row=title_row, column=1,
               value=f'Water Regime ({obs_class}) — Spatial CV Confusion Matrix (Counts)').font = title_font
    ws_cm.row_dimensions[title_row].height = 24

    ws_cm.merge_cells(start_row=banner_row, start_column=first_pred_col,
                      end_row=banner_row, end_column=last_pred_col)
    banner_cell = ws_cm.cell(row=banner_row, column=first_pred_col, value='Predicted Class')
    banner_cell.font = header_font
    banner_cell.fill = header_fill
    banner_cell.alignment = Alignment(horizontal='center', vertical='center')
    ws_cm.row_dimensions[banner_row].height = 22

    corner_cell = ws_cm.cell(row=header_row, column=1, value='Observed Class')
    corner_cell.font = header_font
    corner_cell.fill = header_fill
    corner_cell.alignment = Alignment(horizontal='left', vertical='center')
    corner_cell.border = cell_border

    for j, short_lbl in enumerate(short_labels):
        c = ws_cm.cell(row=header_row, column=first_pred_col + j, value=short_lbl)
        c.font = header_font
        c.fill = sub_fill
        c.alignment = Alignment(horizontal='center', vertical='center')
        c.border = cell_border

    for col_idx, hdr_text in [(total_col, 'Observed Total'), (prod_col, "Producer's Accuracy")]:
        c = ws_cm.cell(row=header_row, column=col_idx, value=hdr_text)
        c.font = header_font
        c.fill = header_fill
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        c.border = cell_border
    ws_cm.row_dimensions[header_row].height = 28

    first_pred_letter = get_column_letter(first_pred_col)
    last_pred_letter = get_column_letter(last_pred_col)
    total_col_letter = get_column_letter(total_col)
    diag_refs = []

    for i, label in enumerate(class_labels):
        r = first_data_row + i
        c_lbl = ws_cm.cell(row=r, column=1, value=f'{label}: {class_names[label]}')
        c_lbl.font = bold_font
        c_lbl.fill = acc_fill
        c_lbl.alignment = Alignment(horizontal='left', vertical='center')
        c_lbl.border = cell_border

        for j in range(n_classes):
            col_idx = first_pred_col + j
            val_cell = ws_cm.cell(row=r, column=col_idx, value=int(cm[i, j]))
            val_cell.number_format = '#,##0'
            val_cell.alignment = Alignment(horizontal='right', vertical='center')
            val_cell.border = cell_border
            if i == j:
                val_cell.fill = diag_fill
                val_cell.font = diag_font
                diag_refs.append(f'{get_column_letter(col_idx)}{r}')
            else:
                val_cell.font = body_font

        c_rtot = ws_cm.cell(
            row=r, column=total_col,
            value=f'=SUM({first_pred_letter}{r}:{last_pred_letter}{r})'
        )
        c_rtot.font = bold_font
        c_rtot.fill = total_fill
        c_rtot.number_format = '#,##0'
        c_rtot.alignment = Alignment(horizontal='right', vertical='center')
        c_rtot.border = cell_border

        diag_col_letter = get_column_letter(first_pred_col + i)
        c_prod = ws_cm.cell(
            row=r, column=prod_col,
            value=f'=IF({total_col_letter}{r}>0,{diag_col_letter}{r}/{total_col_letter}{r},0)'
        )
        c_prod.font = bold_font
        c_prod.fill = acc_fill
        c_prod.number_format = '0.0%'
        c_prod.alignment = Alignment(horizontal='right', vertical='center')
        c_prod.border = cell_border
        ws_cm.row_dimensions[r].height = 20

    # Predicted totals row
    c_ctot_lbl = ws_cm.cell(row=total_row, column=1, value='Predicted Total')
    c_ctot_lbl.font = bold_font
    c_ctot_lbl.fill = total_fill
    c_ctot_lbl.alignment = Alignment(horizontal='left', vertical='center')
    c_ctot_lbl.border = total_border

    for j in range(n_classes):
        col_idx = first_pred_col + j
        col_letter = get_column_letter(col_idx)
        c = ws_cm.cell(
            row=total_row, column=col_idx,
            value=f'=SUM({col_letter}{first_data_row}:{col_letter}{last_data_row})'
        )
        c.font = bold_font
        c.fill = total_fill
        c.number_format = '#,##0'
        c.alignment = Alignment(horizontal='right', vertical='center')
        c.border = total_border

    c_gtot = ws_cm.cell(
        row=total_row, column=total_col,
        value=f'=SUM({total_col_letter}{first_data_row}:{total_col_letter}{last_data_row})'
    )
    c_gtot.font = bold_font
    c_gtot.fill = total_fill
    c_gtot.number_format = '#,##0'
    c_gtot.alignment = Alignment(horizontal='right', vertical='center')
    c_gtot.border = total_border

    c_oa_lbl = ws_cm.cell(row=total_row, column=prod_col, value='Overall Accuracy')
    c_oa_lbl.font = bold_font
    c_oa_lbl.fill = overall_fill
    c_oa_lbl.alignment = Alignment(horizontal='center', vertical='center')
    c_oa_lbl.border = total_border
    ws_cm.row_dimensions[total_row].height = 22

    # User's accuracy row
    c_u_lbl = ws_cm.cell(row=user_row, column=1, value="User's Accuracy")
    c_u_lbl.font = bold_font
    c_u_lbl.fill = acc_fill
    c_u_lbl.alignment = Alignment(horizontal='left', vertical='center')
    c_u_lbl.border = cell_border

    for j in range(n_classes):
        col_idx = first_pred_col + j
        col_letter = get_column_letter(col_idx)
        diag_row = first_data_row + j
        c = ws_cm.cell(
            row=user_row, column=col_idx,
            value=f'=IF({col_letter}{total_row}>0,{col_letter}{diag_row}/{col_letter}{total_row},0)'
        )
        c.font = bold_font
        c.fill = acc_fill
        c.number_format = '0.0%'
        c.alignment = Alignment(horizontal='right', vertical='center')
        c.border = cell_border

    diag_sum_expr = '+'.join(diag_refs) if diag_refs else '0'
    c_corr = ws_cm.cell(row=user_row, column=total_col, value=f'={diag_sum_expr}')
    c_corr.font = bold_font
    c_corr.fill = overall_fill
    c_corr.number_format = '#,##0'
    c_corr.alignment = Alignment(horizontal='right', vertical='center')
    c_corr.border = cell_border

    c_oa = ws_cm.cell(
        row=user_row, column=prod_col,
        value=f'=IF({total_col_letter}{total_row}>0,{total_col_letter}{user_row}/{total_col_letter}{total_row},0)'
    )
    c_oa.font = Font(name='Calibri', size=11, bold=True, color='163A46')
    c_oa.fill = overall_fill
    c_oa.number_format = '0.0%'
    c_oa.alignment = Alignment(horizontal='right', vertical='center')
    c_oa.border = cell_border
    ws_cm.row_dimensions[user_row].height = 22

    max_row_lbl = max((len(f'{lbl}: {class_names[lbl]}') for lbl in class_labels), default=20)
    ws_cm.column_dimensions['A'].width = max(24, max_row_lbl + 3)
    for col_idx in range(first_pred_col, last_pred_col + 1):
        ws_cm.column_dimensions[get_column_letter(col_idx)].width = 11
    ws_cm.column_dimensions[get_column_letter(total_col)].width = 15
    ws_cm.column_dimensions[get_column_letter(prod_col)].width = 18
    ws_cm.freeze_panes = 'B5'

    # --- Sheet 2: Row-Normalized (%) ---
    ws_pct = wb.create_sheet(title='Row-Normalized (%)')
    ws_pct.merge_cells(start_row=1, start_column=1, end_row=1, end_column=total_col)
    ws_pct.cell(row=1, column=1,
                value=f'Water Regime ({obs_class}) — Row-Normalized (% of Observed Class)').font = title_font
    ws_pct.row_dimensions[1].height = 24

    ws_pct.merge_cells(start_row=3, start_column=first_pred_col, end_row=3, end_column=last_pred_col)
    b2 = ws_pct.cell(row=3, column=first_pred_col, value='Predicted Class (%)')
    b2.font = header_font
    b2.fill = header_fill
    b2.alignment = Alignment(horizontal='center', vertical='center')
    ws_pct.row_dimensions[3].height = 22

    h2 = ws_pct.cell(row=4, column=1, value='Observed Class')
    h2.font = header_font
    h2.fill = header_fill
    h2.alignment = Alignment(horizontal='left', vertical='center')
    h2.border = cell_border

    for j, short_lbl in enumerate(short_labels):
        c = ws_pct.cell(row=4, column=first_pred_col + j, value=short_lbl)
        c.font = header_font
        c.fill = sub_fill
        c.alignment = Alignment(horizontal='center', vertical='center')
        c.border = cell_border

    c_sum_hdr = ws_pct.cell(row=4, column=total_col, value='Row Total')
    c_sum_hdr.font = header_font
    c_sum_hdr.fill = header_fill
    c_sum_hdr.alignment = Alignment(horizontal='center', vertical='center')
    c_sum_hdr.border = cell_border
    ws_pct.row_dimensions[4].height = 26

    cm_sheet_ref = "'Confusion Matrix'"
    for i, label in enumerate(class_labels):
        r = first_data_row + i
        c_lbl = ws_pct.cell(row=r, column=1, value=f'{label}: {class_names[label]}')
        c_lbl.font = bold_font
        c_lbl.fill = acc_fill
        c_lbl.alignment = Alignment(horizontal='left', vertical='center')
        c_lbl.border = cell_border

        for j in range(n_classes):
            col_idx = first_pred_col + j
            col_letter = get_column_letter(col_idx)
            c = ws_pct.cell(
                row=r, column=col_idx,
                value=f'=IF({cm_sheet_ref}!${total_col_letter}{r}>0,{cm_sheet_ref}!{col_letter}{r}/{cm_sheet_ref}!${total_col_letter}{r},0)'
            )
            c.number_format = '0.0%'
            c.alignment = Alignment(horizontal='right', vertical='center')
            c.border = cell_border
            if i == j:
                c.fill = diag_fill
                c.font = diag_font
            else:
                c.font = body_font

        c_rtot = ws_pct.cell(row=r, column=total_col,
                             value=f'=SUM({first_pred_letter}{r}:{last_pred_letter}{r})')
        c_rtot.font = bold_font
        c_rtot.fill = total_fill
        c_rtot.number_format = '0.0%'
        c_rtot.alignment = Alignment(horizontal='right', vertical='center')
        c_rtot.border = cell_border
        ws_pct.row_dimensions[r].height = 20

    ws_pct.column_dimensions['A'].width = max(24, max_row_lbl + 3)
    for col_idx in range(first_pred_col, last_pred_col + 1):
        ws_pct.column_dimensions[get_column_letter(col_idx)].width = 11
    ws_pct.column_dimensions[get_column_letter(total_col)].width = 13
    ws_pct.freeze_panes = 'B5'

    # --- Sheet 3: Per-Class Accuracy Summary ---
    ws_acc = wb.create_sheet(title='Class Accuracy')
    ws_acc.merge_cells('A1:J1')
    ws_acc['A1'] = f'Water Regime ({obs_class}) — Spatial CV Accuracy Summary'
    ws_acc['A1'].font = title_font
    ws_acc.row_dimensions[1].height = 24

    acc_headers = [
        'Value', 'Code', 'Regime Type', 'Regime Name',
        'Observed', 'Predicted', 'Correct',
        "Producer's Acc. (Recall)", "User's Acc. (Precision)", 'F1-Score'
    ]
    acc_widths = [8, 8, 18, 30, 13, 13, 13, 22, 22, 12]
    for col_idx, (h_text, width) in enumerate(zip(acc_headers, acc_widths), start=1):
        c = ws_acc.cell(row=3, column=col_idx, value=h_text)
        c.font = header_font
        c.fill = header_fill
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        c.border = cell_border
        ws_acc.column_dimensions[get_column_letter(col_idx)].width = width
    ws_acc.row_dimensions[3].height = 28

    for i, label in enumerate(class_labels):
        r = 4 + i
        cm_r = first_data_row + i
        cm_c_letter = get_column_letter(first_pred_col + i)
        if label in regime_metadata:
            r_code, r_type, r_name = regime_metadata[label]
        else:
            r_code, r_type, r_name = '', '', f'Unknown Water Regime {label}'

        vals = [
            int(label),
            r_code,
            r_type,
            r_name,
            f'={cm_sheet_ref}!{total_col_letter}{cm_r}',
            f'={cm_sheet_ref}!{cm_c_letter}{total_row}',
            f'={cm_sheet_ref}!{cm_c_letter}{cm_r}',
            f'=IF(E{r}>0,G{r}/E{r},0)',
            f'=IF(F{r}>0,G{r}/F{r},0)',
            f'=IF((H{r}+I{r})>0,2*H{r}*I{r}/(H{r}+I{r}),0)'
        ]
        for col_idx, v in enumerate(vals, start=1):
            c = ws_acc.cell(row=r, column=col_idx, value=v)
            c.font = bold_font if col_idx in (1, 2) else body_font
            c.border = cell_border
            if col_idx in (1, 2):
                c.alignment = Alignment(horizontal='center', vertical='center')
            elif col_idx in (3, 4):
                c.alignment = Alignment(horizontal='left', vertical='center')
            elif col_idx in (5, 6, 7):
                c.alignment = Alignment(horizontal='right', vertical='center')
                c.number_format = '#,##0'
            else:
                c.alignment = Alignment(horizontal='right', vertical='center')
                c.number_format = '0.0%'
        ws_acc.row_dimensions[r].height = 20

    sum_r = 4 + n_classes
    last_acc_r = sum_r - 1
    ws_acc.merge_cells(start_row=sum_r, start_column=1, end_row=sum_r, end_column=4)
    ws_acc.cell(row=sum_r, column=1, value='Total / Macro Average')
    ws_acc.cell(row=sum_r, column=5, value=f'=SUM(E4:E{last_acc_r})')
    ws_acc.cell(row=sum_r, column=6, value=f'=SUM(F4:F{last_acc_r})')
    ws_acc.cell(row=sum_r, column=7, value=f'=SUM(G4:G{last_acc_r})')
    ws_acc.cell(row=sum_r, column=8, value=f'=AVERAGE(H4:H{last_acc_r})')
    ws_acc.cell(row=sum_r, column=9, value=f'=AVERAGE(I4:I{last_acc_r})')
    ws_acc.cell(row=sum_r, column=10, value=f'=AVERAGE(J4:J{last_acc_r})')

    for col_idx in range(1, 11):
        c = ws_acc.cell(row=sum_r, column=col_idx)
        c.font = bold_font
        c.fill = total_fill
        c.border = total_border
        if col_idx == 1:
            c.alignment = Alignment(horizontal='right', vertical='center')
        elif col_idx in (5, 6, 7):
            c.alignment = Alignment(horizontal='right', vertical='center')
            c.number_format = '#,##0'
        elif col_idx in (8, 9, 10):
            c.alignment = Alignment(horizontal='right', vertical='center')
            c.number_format = '0.0%'
    ws_acc.row_dimensions[sum_r].height = 22

    oa_r = sum_r + 1
    ws_acc.merge_cells(start_row=oa_r, start_column=1, end_row=oa_r, end_column=7)
    ws_acc.cell(row=oa_r, column=1, value='Overall Accuracy')
    ws_acc.cell(row=oa_r, column=8, value=f'=IF(E{sum_r}>0,G{sum_r}/E{sum_r},0)')
    for col_idx in range(1, 11):
        c = ws_acc.cell(row=oa_r, column=col_idx)
        c.font = bold_font
        c.fill = overall_fill
        c.border = cell_border
    ws_acc.cell(row=oa_r, column=1).alignment = Alignment(horizontal='right', vertical='center')
    ws_acc.cell(row=oa_r, column=8).alignment = Alignment(horizontal='right', vertical='center')
    ws_acc.cell(row=oa_r, column=8).number_format = '0.0%'
    ws_acc.row_dimensions[oa_r].height = 22
    ws_acc.freeze_panes = 'A4'

    wb.save(output_path)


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
print(f'PART 1: TRAINING FINAL MODEL ({obs_class})')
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
print(f'PART 2: PERFORMING SPATIAL CROSS-VALIDATION ({obs_class})')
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

# Identify unique sorted class labels and map to informative Cowardin regime names
class_labels = sorted(np.unique(y_all).tolist())
class_names = {}
for label in class_labels:
    if label in regime_metadata:
        regime_code, regime_type, regime_name = regime_metadata[label]
        if regime_type == regime_name:
            class_names[label] = f'{regime_code} - {regime_name}'
        else:
            class_names[label] = f'{regime_code} - {regime_name}, {regime_type}'
    else:
        class_names[label] = f'Unknown Water Regime {label}'

# Generate confusion matrix
cm = confusion_matrix(y_all, oof_preds, labels=class_labels)

# Calculate per-class recall (producer's accuracy) and precision (user's accuracy)
with np.errstate(divide='ignore', invalid='ignore'):
    recall = np.nan_to_num(np.diag(cm) / np.sum(cm, axis=1))
    precision = np.nan_to_num(np.diag(cm) / np.sum(cm, axis=0))

# Calculate overall accuracy
overall_acc = np.sum(np.diag(cm)) / np.sum(cm)

# Write accuracy metrics summary to text file
with open(metrics_output, 'w', encoding='utf-8') as f:
    f.write(f'--- WATER REGIME MULTICLASS SPATIAL CV ACCURACY ({obs_class}) ---\n')
    f.write(f'Target Column: {obs_class}\n')
    f.write(f'Samples Evaluated: {len(y_all):,} (dropped {n_dropped_nodata:,} nodata)\n')
    f.write(f'Overall Accuracy: {round(overall_acc * 100, 1)}%\n\n')
    for i, label in enumerate(class_labels):
        name = class_names[label]
        recall_exp = round(recall[i] * 100, 1)
        precision_exp = round(precision[i] * 100, 1)
        f.write(f'Class {label} ({name}):\n')
        f.write(f'\tRecall (Producer\'s Accuracy): {recall_exp}%\n')
        f.write(f'\tPrecision (User\'s Accuracy): {precision_exp}%\n\n')

# Export full confusion matrix workbook to Excel
export_confusion_matrix_excel(
    cm, class_labels, class_names, regime_metadata,
    confusion_output, obs_class=obs_class
)

# Export validation predictions to Parquet and feature importances to CSV
outer_results.to_parquet(results_output, engine='pyarrow', compression='snappy', index=False)
importance_results.to_csv(importance_output, header=True, index=False, sep=',', encoding='utf-8')

# Print final validation score to console and stop timing
print(f'\n--- Final Spatial CV Validation Metrics ({obs_class}) ---')
print(f'Overall Accuracy: {round(overall_acc * 100, 1)}%')
end_timing(start_time)
