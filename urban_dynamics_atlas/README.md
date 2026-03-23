# Urban Dynamics Atlas

> **Integrated Analysis of Land Use Change, Urban Heat Islands, Flood Risk, and Transit Accessibility**

**Study Area:** Pune Municipal Corporation, Maharashtra, India  
**Period:** 2013 (baseline) → 2023 (current)  
**Analysis CRS:** EPSG:32643 (UTM Zone 43N) | **Web Outputs:** EPSG:4326

---

## Project Overview

The **Urban Dynamics Atlas** is a complete geospatial data science project that integrates four satellite-driven analytical modules into a unified Streamlit dashboard:

| Module | Key Outputs |
|--------|-------------|
| 🗺️ Module 1 — LULC Change Detection | Classified maps, transition matrix, area stats, accuracy report |
| 🌡️ Module 2 — Urban Heat Island (UHI) | LST rasters (°C), UHI index, thermal change, NDBI–LST correlation |
| 🌊 Module 3 — Flood Risk Mapping | MCE weighted overlay, 4-class risk zones, flood stats CSV |
| 🚌 Module 4 — Transit Accessibility | Isochrones, accessibility score grid, underserved zones |

---

## Folder Structure

```
urban_dynamics_atlas/
├── data/
│   ├── raw/          ← GEE downloads + OSM data
│   ├── processed/    ← Intermediate rasters (classified, LST, etc.)
│   └── outputs/      ← Final GeoTIFFs, CSVs, PNGs, reports
├── notebooks/
│   ├── 01_lulc_change.ipynb
│   ├── 02_uhi_mapping.ipynb
│   ├── 03_flood_risk.ipynb
│   └── 04_transit_access.ipynb
├── src/
│   ├── data_download.py   ← GEE + OSM acquisition
│   ├── preprocessing.py   ← Reproject, clip, resample, indices
│   ├── lulc.py            ← RandomForest classification + change
│   ├── uhi.py             ← LST + UHI index
│   ├── flood.py           ← Weighted overlay flood risk
│   ├── transit.py         ← OSMnx + accessibility score
│   ├── correlation.py     ← Cross-module spatial correlations
│   └── visualize.py       ← Static maps + folium helpers
├── dashboard/
│   └── app.py             ← Streamlit 6-page dashboard
├── tests/
│   └── test_core.py       ← pytest unit tests
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Create Environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Google Earth Engine Authentication

You'll need a free GEE account at [earthengine.google.com](https://earthengine.google.com).

```bash
python -c "import ee; ee.Authenticate()"
```

Then set your GEE project in `src/data_download.py`:

```python
authenticate_gee(project="your-gee-project-id")
```

### 4. Quick Start (Demo Mode)

The dashboard ships with **DEMO_MODE=True** — it generates synthetic rasters so you can explore the full UI without GEE data:

```bash
streamlit run dashboard/app.py
# Open: http://localhost:8501
```

---

## Data Download Guide

Once GEE is authenticated, download all raw inputs by running each notebook Section 2, or call the module directly:

```python
# In a Python shell / notebook from the project root
from src import data_download
import geopandas as gpd

# Load your study boundary
boundary = gpd.read_file("data/raw/pune_boundary.geojson")

# Download Sentinel-2 composites (exports to Google Drive)
data_download.download_sentinel2_composite(boundary, year=2013, out_path="data/raw/S2_2013.tif")
data_download.download_sentinel2_composite(boundary, year=2023, out_path="data/raw/S2_2023.tif")

# Download Landsat thermal
data_download.download_landsat_thermal(boundary, year=2013, out_path="data/raw/B10_2013.tif")
data_download.download_landsat_thermal(boundary, year=2023, out_path="data/raw/B10_2023.tif")

# Download SRTM DEM, CHIRPS rainfall, WorldPop
data_download.download_srtm_dem(boundary, out_path="data/raw/DEM.tif")
data_download.download_chirps_rainfall(boundary, year=2023, out_path="data/raw/rainfall_2023.tif")
data_download.download_worldpop(boundary, year=2020, out_path="data/raw/worldpop_2020.tif")
```

> All GEE exports are sent to your Google Drive folder `urban_dynamics_atlas/`. Download them manually and place in `data/raw/`.

---

## Running the Modules

### Option A — Jupyter Notebooks (recommended)

```bash
jupyter lab
```

Open notebooks in order:
1. `notebooks/01_lulc_change.ipynb`
2. `notebooks/02_uhi_mapping.ipynb`
3. `notebooks/03_flood_risk.ipynb`
4. `notebooks/04_transit_access.ipynb`

### Option B — Python API

```python
from src import lulc, uhi, flood, transit, correlation

# Example: classify LULC for 2023
X, y = lulc.collect_training_samples("data/raw/S2_2023.tif", "data/raw/labels_2023.tif")
model = lulc.train_random_forest(X, y)
lulc.classify_raster(model, "data/raw/S2_2023.tif", "data/processed/classified_2023.tif")
```

### Unit Tests

```bash
pytest tests/test_core.py -v
```

---

## Dashboard Pages

| Page | Description |
|------|-------------|
| **Overview** | KPI cards, folium basemap, module summary |
| **LULC Change** | Side-by-side maps, transition heatmap, area bar chart |
| **Heat Island** | LST colourmap, time slider, boxplot per LULC class |
| **Flood Risk** | 4-class choropleth, risk stats, area chart |
| **Transit** | Stop map + 500m buffers, accessibility heatmap, underserved table |
| **Correlations** | 2×2 scatter grid, coefficient table, auto-generated insights |

---

## Technical Standards

- All functions have **docstrings** with parameters and returns documentation
- Progress uses **logging** (not print) — set `LOG_LEVEL=INFO` to see output
- All raster operations handle **nodata** values explicitly
- Analysis in **EPSG:32643**; final folium exports in **EPSG:4326**
- All file paths via **`pathlib.Path`** — no hardcoded strings

---

## Generated Outputs

| File | Description |
|------|-------------|
| `classified_2013.tif`, `classified_2023.tif` | LULC classified rasters (6 classes) |
| `change_map.tif` | Change-encoded raster (class_2013 × 10 + class_2023) |
| `transition_matrix.csv` | LULC transition areas in km² |
| `lulc_area_stats.csv` | Class areas 2013 & 2023 + net change |
| `accuracy_report.txt` | OA, Kappa, PA, UA per class |
| `LST_2013.tif`, `LST_2023.tif` | Land Surface Temperature in °C |
| `UHI_index_2013.tif`, `UHI_index_2023.tif` | Standardised UHI index (σ) |
| `thermal_change.tif` | LST change 2023 − 2013 |
| `uhi_lulc_stats.csv` | Mean LST per class per year |
| `flood_risk_2013.tif`, `flood_risk_2023.tif` | 4-class risk maps |
| `flood_risk_change.tif` | Risk change raster |
| `flood_stats.csv` | % area per risk class |
| `accessibility_grid.tif` | Transit accessibility score raster |
| `underserved_zones.geojson` | Urban zones with low transit access |
| `transit_coverage_stats.csv` | Coverage statistics |
| `correlation_matrix.csv` | Cross-module Pearson r table |
| `scatterplot_grid.png` | 2×2 correlation scatterplot figure |
| `summary_report.pdf` | One-page PDF summary |

---

## Sample Output Screenshots

> *Screenshots will be added after running the full pipeline with real GEE data.*  
> In demo mode, visit `http://localhost:8501` to preview all 6 dashboard pages.

---

## Citation & Data Sources

- **Sentinel-2:** ESA Copernicus / Google Earth Engine
- **Landsat 8/9:** USGS / Google Earth Engine
- **SRTM 30m DEM:** NASA / USGS ([USGS/SRTMGL1_003](https://developers.google.com/earth-engine/datasets/catalog/USGS_SRTMGL1_003))
- **CHIRPS Rainfall:** UCSB Climate Hazards Group
- **WorldPop:** University of Southampton / WorldPop Hub
- **Street Network & Transit:** OpenStreetMap contributors via [osmnx](https://github.com/gboeing/osmnx)
