# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Download NWI geopackage
# Author: Timm Nawrocki
# Last Updated: 2026-12-20
# Usage: Must be executed in a Python 3.12+ installation.
# Description: "Download NWI geopackage" downloads the pre-packaged NWI for Alaska from the FWS source as a zip-archived geopackage. This script also extracts the geopackage from the zip archive.
# ---------------------------------------------------------------------------

# Import packages
import os
import time
import zipfile
import requests
from akutils import *

#### SET UP DIRECTORIES AND FILES
####____________________________________________________

# Set root directory
drive = '/home'
root_folder = 'twnawrocki'

# Define folder structure
source_folder = os.path.join(drive, root_folder, 'data_input/source_data')

# Define files and download URL
nwi_url = 'https://documentst.ecosphere.fws.gov/wetlands/data/State-Downloads/AK_geopackage_wetlands.zip'
archive_file = os.path.join(source_folder, 'AK_geopackage_wetlands.zip')
source_geopackage = os.path.join(source_folder, 'AK_geopackage_wetlands.gpkg')

#### DOWNLOAD GEOPACKAGE
####____________________________________________________
if not os.path.exists(archive_file):
    print('Downloading NWI GeoPackage archive...')
    start_time = time.time()

    # Set download parameters
    chunk_size = 8 * 1024 * 1024  # 8 MB chunks
    downloaded_bytes = 0
    last_pct = 0

    # Stream file download in chunks
    with requests.get(nwi_url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total_bytes = int(response.headers.get('content-length', 0))
        with open(archive_file, 'wb') as out_file:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    out_file.write(chunk)
                    downloaded_bytes += len(chunk)
                    if total_bytes > 0:
                        pct = int((downloaded_bytes / total_bytes) * 100)
                        if pct > last_pct:
                            print(f'\tProgress {pct}%...')
                            last_pct = pct
    end_timing(start_time)

#### UNZIP GEOPACKAGE
####____________________________________________________
print('Unzipping NWI GeoPackage archive...')
start_time = time.time()

# Extract geopackage from archive
with zipfile.ZipFile(archive_file, 'r') as zip_ref:
    zip_ref.extractall(source_folder)
end_timing(start_time)
