<div align="left">
  <img src="assets/akveg_logo.png" width="300" style="margin-bottom: -20px;" alt="AKVEG logo with text: Alaska Vegetation Map">
</div>


# National Wetlands Inventory Integration for AKVEG

[![Project Status: Active](https://img.shields.io/badge/Project%20Status-Active-brightgreen.svg)](#)
[![Python Version](https://img.shields.io/badge/Python-3.12+-blue.svg)](#)

Water regime modeling informed by modern NWI data with vegetation assignment from the AKVEG Map to produce modeled NWI data for Alaska circa 2023

*Author*: Timm W. Nawrocki, Alaska Center for Conservation Science, University of Alaska Anchorage

*Created On*: 2026-12-19

*Last Updated*: 2026-12-21

*Description*: Scripts for auditing, rasterizing, post-processing, and sampling National Wetlands Inventory (NWI) Cowardin water regimes and training spatially cross-validated multiclass Random Forest models at 10-m resolution across Alaska. Programmatic key to Cowardin classification by combining modeled water regime with AKVEG data.

## About the Project

This repository contains the processing scripts, workflows, and spatial algorithms to prepare National Wetlands Inventory (NWI) wetland polygons and model Cowardin water regimes at 10-m resolution across Alaska. These data support the surficial features component of the Alaska Vegetation ([AKVEG](https://akveg.org)) Map and integrate with the [categorical vegetation map](https://github.com/akveg-map/akveg-types) and [continuous foliar cover maps](https://github.com/akveg-map/foliar-cover).

To bridge gaps in NWI spatial coverage and temporal currency across Alaska, this workflow audits and standardizes USFWS NWI Cowardin `ATTRIBUTE` codes, converts wetland polygons and project metadata to 10-m Cloud-Optimized GeoTIFFs (COGs), and applies programmatic quality-control filters using AKVEG vegetation types, NWI imagery acquisition years, and bioclimatic regions. From the corrected reference raster, the workflow draws a spatially thinned, stratified random sample of training points, extracts 107 multi-seasonal Sentinel-1, Sentinel-2, topographic, hydrographic, and climate covariates directly from Google Cloud Storage (GCS), and trains a multiclass Random Forest classifier evaluated via 100-km spatial block cross-validation.

## Getting Started

These instructions will enable you to run the scripts to audit NWI water regime codes, prepare 10-m reference rasters, generate training datasets, and train multiclass water regime models. The workflow runs in Python 3.12+ across both Google Cloud Compute virtual machines (for cloud-native rasterization, post-processing, sampling, and covariate extraction) and a local workstation (for read-only GeoPackage auditing and model training). Reproducing the results requires comparable processing environments and access to the AKVEG covariate layers hosted in Google Cloud Storage; we suggest updating all software and packages to the most recent stable versions. For more information on the AKVEG Map, see the project website at [https://akveg.org](https://akveg.org).

### Prerequisites

To execute the code successfully, you will need a Python 3.12+ geospatial and machine learning environment. We recommend setting up a Python environment using a [MiniForge installation](https://github.com/conda-forge/miniforge). Cloud-based data preparation scripts also require a valid Google Cloud project and authenticated credentials with access to Google Cloud Storage. Software versions provided are the minimum tested versions for this workflow, but we suggest updating to the most recent available versions.

#### Python 3.12+

##### Standard Packages

* `os`
* `re`
* `glob`
* `time`
* `math`
* `collections`
* `sqlite3`
* `zipfile`
* `pathlib`

##### Data Management and Manipulation Packages

* `numpy` (v2.3.5) — *Foundational array and matrix manipulation.*
* `pandas` (v2.3.3) — *Tabular data manipulation, auditing, and summary statistics.*
* `pyarrow` (v19.0.0+) — *Fast columnar Parquet I/O and Arrow-backed GeoPackage exports.*
* `google-cloud-storage` (v2.14.1+) — *Python interface to Google Cloud Storage for uploading and downloading raster and tabular datasets.*
* `requests` (v2.31.0+) — *HTTP client to programmatically stream the NWI GeoPackage archive from USFWS.*
* `dbf` (v0.99.3) — *Interface to dBase database files to generate and read raster attribute tables (`.vat.dbf`).*
* `akutils` (v1.2.4) — *Utilities to simplify processing scripts, timing, and GCS transfers.*

##### Geospatial Data Packages

* `geopandas` (v1.1.1) — *Vector data processing, spatial joins, and coordinate reference system management.*
* `pyogrio` (v0.10.0+) — *High-speed vector I/O with bounding-box spatial index filtering.*
* `fiona` (v1.10.0+) — *Vector layer management for GeoPackage outputs.*
* `gdal` (v3.10.3) — *Rasterization, Virtual Raster (VRT) merging, COG translation, and SRS registration (`osgeo.gdal`, `osgeo.osr`).*
* `rasterio` (v1.4.4) — *Block-windowed raster reading, masking, rasterization, and coordinate transforms.*
* `shapely` (v2.1.2) — *Geometric operations and tile boundary buffering.*

##### Statistical Modeling Packages

* `scikit-learn` (v1.8.0) — *Multiclass Random Forest classification, `StratifiedGroupKFold` spatial cross-validation, and accuracy metrics.*
* `joblib` (v1.5.3) — *Compressed model serialization and persistence.*

## Methods

This repository contains the scripted workflow to audit NWI water regime attributes, generate a quality-controlled 10-m reference raster, sample and extract covariates, and train a multiclass water regime classifier. Folders and scripts are numbered to indicate the order of operations necessary for successful execution of the workflow.

### 00. Data Audit

Scripts in this folder perform a read-only audit of the USFWS NWI GeoPackage on a local workstation to verify Cowardin water regime extraction before launching statewide rasterization.

* **`01_audit_water_regime.py`**: Opens `AK_geopackage_wetlands.gpkg` in read-only SQLite mode with high-RAM memory-mapped I/O (`PRAGMA mmap_size` and `cache_size`) to query all distinct `ATTRIBUTE` strings and polygon counts from `AK_Wetlands`. Each code is evaluated against a structural Cowardin regular expression that extracts the water regime modifier letter (`A–V`) across standard and split-class wetland codes. Results are exported to `nwi_attribute_check.csv` with unmapped codes sorted to the top.
* **`02_summarize_water_regime.py`**: Aggregates mapped records from `nwi_attribute_check.csv` by water regime, attaches descriptive Cowardin regime names and tidal/freshwater groupings (`Freshwater`, `Saltwater Tidal`, `Freshwater Tidal`), calculates polygon counts and percentages, and exports `nwi_water_regime_summary.csv`.

### 01. Data Model

Scripts in this folder download and standardize the NWI GeoPackage, rasterize water regimes and imagery metadata, apply post-processing corrections, generate spatially thinned training points, and extract modeling covariates.

* **`00a_download_nwi_geopackage.py`**: Streams the pre-packaged Alaska NWI GeoPackage archive (`AK_geopackage_wetlands.zip`) from USFWS in 8 MB chunks and extracts `AK_geopackage_wetlands.gpkg` locally.
* **`00b_assign_epsg_3338.py`**: Registers official EPSG:3338 (`NAD83 / Alaska Albers`) WKT1 and WKT2 definitions in place within the GeoPackage `gpkg_spatial_ref_sys` table for all referenced feature layers.
* **`01_prepare_image_year.py`**: Rasterizes the `IMAGE_YR` field from `AK_Wetlands_Project_Metadata` to 10-m resolution (`Int16`) aligned to the Alaska map domain, translates the output to a compressed COG (`nwi_year_10m_3338.tif`), and uploads it to GCS.
* **`02_rasterize_water_regime.py`**: Performs spatially parallelized (20-VM) rasterization of `AK_Wetlands` across 10-km processing tiles (`tiles_010_v2p1_3338`) intersecting the Alaska map domain. Each tile uses `pyogrio` bounding-box spatial-index reads, maps `ATTRIBUTE` strings to integer water regimes (`1–19`) on the fly via the structural Cowardin regex, rasterizes polygons at 10-m resolution (`int8`, `nodata = -128`), and uploads completed tiles to GCS.
* **`03_correct_water_regime.py`**: Downloads all tiled water regime rasters from GCS, builds a seamless VRT, and applies block-windowed post-processing corrections:
  * Converts unmapped NWI background within valid project areas to `0` (`Non-wetland`).
  * Masks out conflicts between NWI labels and AKVEG categorical vegetation types (`types_10m_3338.tif`) using fast 1D boolean lookup tables for mesic (`mesic_lut`) and wetland (`wet_lut`) types.
  * Filters out legacy NWI imagery years prior to 2013, retaining 2002 imagery within the Arctic bioclimatic region (`bioclim_block == 1`, NPR-A).
  * Omits ultra-rare or spectrally mismatched water regimes (`G`, `J`, `K`, `Q` → `-128`) and merges sparse tidal regimes into hydrologically adjacent classes (`M` → `L`; `S` → `R`).
  * Enforces the study area boundary, translates the corrected raster to a COG (`water_regime_10m_3338.tif`), builds a dBASE Value Attribute Table (`.vat.dbf`) and UTF-8 codepage file (`.vat.cpg`), and uploads all outputs to GCS.
* **`04_sample_water_regime.py`**: Reads class pixel totals from `water_regime_10m_3338.tif.vat.dbf` and draws a stratified random sample targeting 100,000 points per water regime class (with a 2× oversampling buffer). Candidate points are shuffled and thinned using a 2D spatial hash grid to enforce a 20-m minimum separation distance, exported to `water_regime_training_3338.gpkg` via `pyogrio`/`pyarrow`, and uploaded to GCS.
* **`05_extract_covariate_values.py`**: Spatially joins training points to the 100-km validation grid (`tiles_100_v2p1_3338`) to assign spatial cross-validation group IDs (`valid`), sorts points into 10-km tiles for cache-efficient windowed reads, and extracts 107 covariates directly from GCS via GDAL `/vsigs/` and VRTs:
  * **Environmental (15):** Hydrography (`coast`, `stream`, `river`, `wetness`), topography (`elevation`, `exposure`, `heatload`, `position`, `aspect`, `relief`, `roughness`, `slope`), and climate (`summer`, `january`, `precip`).
  * **Sentinel-1 SAR (12):** Multi-seasonal (growing, autumn, winter) VH and VV ascending/descending backscatter with ascending/descending nodata cross-filling.
  * **Sentinel-2 Multispectral (80):** Five phenological seasons (green-up, early summer, midsummer, late summer, senescence) × 10 spectral bands (gap-filled with a growing-season median composite) plus 6 normalized difference indices (`nbr`, `ngrdi`, `ndmi`, `ndsi`, `ndvi`, `ndwi`).
  * Drops rows containing nodata values, exports `water_regime_covariates_3338.parquet`, and uploads it to GCS.

### 02. Model Regime

Scripts in this folder train, persist, and spatially validate multiclass water regime classification models.

* **`01_train_multiclass_RF.py`**: Loads `water_regime_covariates_3338.parquet`, shuffles the dataset, and executes a two-part modeling workflow:
  1. **Final Model Training:** Fits a 300-tree `RandomForestClassifier` (`max_depth=25`, `min_samples_split=30`, `min_samples_leaf=15`, `max_samples=0.2`) on the full training dataset and exports the compressed model (`water_regime_classifier.joblib`).
  2. **Spatial Cross-Validation:** Runs 10-fold `StratifiedGroupKFold` grouped by the 100-km validation blocks (`valid`) to prevent spatial autocorrelation bias. Exports out-of-fold predictions (`water_regime_results.parquet`), per-fold feature importances (`water_regime_importances.csv`), and overall plus per-class recall (producer's accuracy) and precision (user's accuracy) metrics (`water_regime_accuracy_metrics.txt`).

## Input Datasets

This section describes the input datasets required to run the NWI water regime modeling workflow:

1. **National Wetlands Inventory (USFWS)**: Alaska state-download GeoPackage (`AK_geopackage_wetlands.gpkg`) containing `AK_Wetlands` polygons and `AK_Wetlands_Project_Metadata` imagery year polygons. Downloaded and processed in `00_data_preparation` and `02_revise_regime`.
2. **Alaska Map Domain & Processing Grids**: Raster domain (`alaska_domain_v2p1_10m_3338.tif`) and vector grids (`region_data_3338.gpkg`, including `alaska_domain_v2p1_3338`, 10-km `tiles_010_v2p1_3338`, and 100-km `tiles_100_v2p1_3338`) defining extent, alignment, parallelization, and spatial cross-validation blocks.
3. **AKVEG Categorical Vegetation Map**: 10-m categorical vegetation map (`types_10m_3338.tif`) derived from the [akveg-types repository](https://github.com/akveg-map/akveg-types), used in `03_correct_water_regime.py` to mask mesic/wetland label conflicts.
4. **USNVC Vegetation Regions**: 10-m raster (`AlaskaYukon_VegetationRegions_10m_3338.tif`; Nawrocki et al. 2026) used to apply regional NWI imagery year exceptions.
5. **AKVEG Multi-Seasonal & Environmental Covariates**: 107 10-m resolution rasters hosted in GCS (Sentinel-1 SAR, Sentinel-2 seasonal/median composites, topography, hydrography, and SNAP climate), developed in the [foliar-cover repository](https://github.com/akveg-map/foliar-cover) and extracted in `05_extract_covariate_values.py`.

## Credits

If you use these scripts to process data for your research, please cite this software repository:

> Nawrocki, T.W., and M.J. Macander. 2026. National Wetlands Inventory Water Regime Modeling for Alaska. Code Archive. Available: [insert DOI]

### Acknowledgements

[Insert funding sources, grant numbers, and collaborator acknowledgements.] The AKVEG Map is coordinated by the Alaska Vegetation Working Group of the Alaska Geospatial Council.

### License

All scripts and configuration files in this repository are licensed under the [MIT License](LICENSE). You are free to copy, modify, distribute, and use this software, including for private and commercial purposes. If you wish to re-distribute this code, please include the original copyright notice and permission notice in your code package.

### Software References

**We provide the following references to software and packages that we used to develop the NWI water regime modeling workflow. Please refer to the "Prerequisites" section for a complete list of software and versions.**

den Bossche, J.V., K. Jordahl, M. Fleischmann, M. Richards, J. McBride, J. Wasserman, A.G. Badaracco, A.D. Snow, P. Roggemans, B. Ward, et al. 2025. geopandas. Python package. Available: https://doi.org/10.5281/zenodo.2585848

Gillies, S., C. van der Well, J.V. den Bossche, M.W. Taves, J. Arnott, B.C. Ward, et al. 2025. shapely: Manipulation and analysis of geometric objects in the Cartesian plane. Python package. Available: https://doi.org/10.5281/zenodo.5597138

Gillies, S., et al. 2025. rasterio: geospatial raster I/O for Python programmers. Python package. Available: https://github.com/rasterio/rasterio

Google. 2026. Google Cloud Storage Client Library for Python. Python package. Available: https://github.com/googleapis/python-storage

Harris, C.R., K.J. Millman, S.J. van der Walt, R. Gommers, P. Virtanen, D. Cournapeau, E. Wieser, J. Taylor, S. Berg, N.J. Smith, et al. 2020. Array programming with NumPy. Nature. 585:357–362.

Joblib contributors. 2025. joblib. Python package. Available: https://doi.org/10.5281/zenodo.14915601

McKinney, W. 2010. Data Structures for Statistical Computing in Python. Proceedings of the 9th Python in Science Conference. 56–61.

Nawrocki, T.W. 2026. akutils. Python package. Available: https://github.com/accs-uaa/akutils

Pedregosa, F., G. Varoquaux, A. Gramfort, V. Michel, B. Thirion, O. Grisel, M. Blondel, P. Prettenhofer, R. Weiss, V. Duborg, et al. 2011. Scikit-learn: machine learning in python. Journal of Machine Learning Research. 12:2825–2830.

Rouault, E., F. Warmerdam, K. Schwehr, A. Kiselev, H. Butler, M. Łoskot, T. Szekeres, E. Tourigny, M. Landa, I. Miara, et al. 2025. Geospatial Data Abstraction Library. Python package. Open Source Geospatial Foundation. Available: https://doi.org/10.5281/zenodo.5884351

### Methods References

Cowardin, L.M., V. Carter, F.C. Golet, and E.T. LaRoe. 1979. Classification of wetlands and deepwater habitats of the United States. FWS/OBS-79/31. U.S. Fish and Wildlife Service, Washington, D.C. 131 pp.

Federal Geographic Data Committee (FGDC). 2013. Classification of wetlands and deepwater habitats of the United States. FGDC-STD-004-2013. Second Edition. Wetlands Subcommittee, Federal Geographic Data Committee and U.S. Fish and Wildlife Service, Washington, D.C.

Nawrocki, T.W., L.A. Flagstad, A.F. Wells, G.V. Frost, M.T. Jorgenson, M.J. Macander, and T.V. Boucher. 2026. Bioclimatic zones and vegetation regions of Alaska and adjacent Canada for U.S. National Vegetation Classification [dataset]. NSF Arctic Data Center. Available: https://doi.org/10.18739/A2NP1WM5K

U.S. Fish and Wildlife Service (USFWS). 2026. National Wetlands Inventory: Alaska GeoPackage [dataset]. U.S. Department of the Interior, Fish and Wildlife Service, Washington, D.C. Available: https://www.fws.gov/program/national-wetlands-inventory