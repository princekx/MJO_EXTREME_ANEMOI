#!/usr/bin/env python3
"""
download_era5.py
================
Download ERA5 data for MJO forecasting from the Copernicus Climate
Data Store (CDS) using the cdsapi library.

Data is downloaded in yearly batches (to stay within CDS request size
limits) and saved as GRIB files in a structured directory:

    data/raw/
    ├── plev/
    │   ├── era5_mjo_plev_1979.grib
    │   ├── era5_mjo_plev_1980.grib
    │   └── ...
    └── sfc/
        ├── era5_mjo_sfc_1979.grib
        ├── era5_mjo_sfc_1980.grib
        └── ...

Prerequisites
-------------
1. Register at https://cds.climate.copernicus.eu and accept the ERA5
   licence.
2. Install the CDS API key in ~/.cdsapirc:
       url: https://cds.climate.copernicus.eu/api
       key: <UID>:<API-key>
3. Install cdsapi:
       pip install cdsapi

Usage
-----
    # Full download (1979–2023, ~45 years × 2 streams)
    python scripts/download_era5.py

    # Custom date range
    python scripts/download_era5.py --start-year 2000 --end-year 2010

    # Test with a single year first (recommended!)
    python scripts/download_era5.py --start-year 2020 --end-year 2020

    # Resume interrupted downloads (existing files are skipped)
    python scripts/download_era5.py            # just re-run; files already present are skipped

Variables downloaded
---------------------
Pressure levels (200 hPa, 850 hPa):
    u  — zonal wind (u-component)           [m s-1]
    v  — meridional wind (v-component)      [m s-1]

Single levels:
    ttr — top_net_thermal_radiation (OLR)   [J m-2, accumulated]
    msl — mean_sea_level_pressure           [Pa]
    skt — skin_temperature                  [K]

Domain  : global (90°N–90°S, 180°W–180°E)
Grid    : 1.0° × 1.0° regular lat-lon
Time    : 12 UTC only (daily snapshot, avoids diurnal cycle issues)
"""

import argparse
import logging
import os
from pathlib import Path

import cdsapi

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# All 12 months
ALL_MONTHS = [f"{m:02d}" for m in range(1, 13)]

# All calendar days (CDS ignores invalid combinations like 30-Feb)
ALL_DAYS = [f"{d:02d}" for d in range(1, 32)]

# Download at 12 UTC only → daily data, avoids diurnal cycle contamination
TIMES = ["12:00"]

# 1-degree global grid
GRID   = ["1.0", "1.0"]
AREA   = [90, -180, -90, 180]   # N, W, S, E  (global)

# Output directory layout
RAW_DATA_DIR = Path("data/raw")
PLEV_DIR     = RAW_DATA_DIR / "plev"
SFC_DIR      = RAW_DATA_DIR / "sfc"

# ---------------------------------------------------------------------------
# CDS request definitions
# ---------------------------------------------------------------------------

def plev_request(year: int) -> dict:
    """CDS request dict for pressure-level winds (u, v) at 200 & 850 hPa."""
    return {
        "product_type": "reanalysis",
        "variable": [
            "u_component_of_wind",
            "v_component_of_wind",
        ],
        "pressure_level": ["200", "850"],
        "year": str(year),
        "month": ALL_MONTHS,
        "day": ALL_DAYS,
        "time": TIMES,
        "area": AREA,
        "grid": GRID,
        "data_format": "grib",    # download as GRIB (smaller & faster)
        "download_format": "unarchived",
    }


def sfc_request(year: int) -> dict:
    """
    CDS request dict for single-level fields:
        ttr  — top net thermal radiation (OLR proxy)
        msl  — mean sea level pressure
        skt  — skin temperature
    """
    return {
        "product_type": "reanalysis",
        "variable": [
            "top_net_thermal_radiation",
            "mean_sea_level_pressure",
            "skin_temperature",
        ],
        "year": str(year),
        "month": ALL_MONTHS,
        "day": ALL_DAYS,
        "time": TIMES,
        "area": AREA,
        "grid": GRID,
        "data_format": "grib",
        "download_format": "unarchived",
    }


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def download_year(
    client: cdsapi.Client,
    year: int,
    dataset_plev: str,
    dataset_sfc: str,
    skip_existing: bool = True,
) -> None:
    """
    Download one year of ERA5 data (pressure-level + single-level).

    Parameters
    ----------
    client        : Authenticated cdsapi.Client instance.
    year          : Year to download (e.g. 1979).
    dataset_plev  : CDS dataset name for pressure-level data.
    dataset_sfc   : CDS dataset name for single-level data.
    skip_existing : If True and the output file already exists, skip.
    """
    # ---- Pressure levels ----
    plev_out = PLEV_DIR / f"era5_mjo_plev_{year}.grib"
    if skip_existing and plev_out.exists():
        log.info("[%d] PLEV file already exists, skipping: %s", year, plev_out)
    else:
        log.info("[%d] Downloading pressure-level fields → %s", year, plev_out)
        client.retrieve(dataset_plev, plev_request(year), str(plev_out))
        log.info("[%d] ✅ PLEV download complete.", year)

    # ---- Single levels ----
    sfc_out = SFC_DIR / f"era5_mjo_sfc_{year}.grib"
    if skip_existing and sfc_out.exists():
        log.info("[%d] SFC file already exists, skipping: %s", year, sfc_out)
    else:
        log.info("[%d] Downloading single-level fields → %s", year, sfc_out)
        client.retrieve(dataset_sfc, sfc_request(year), str(sfc_out))
        log.info("[%d] ✅ SFC download complete.", year)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description="Download ERA5 MJO variables from the Copernicus CDS."
    )
    p.add_argument(
        "--start-year", type=int, default=1979,
        help="First year to download. Default: 1979"
    )
    p.add_argument(
        "--end-year", type=int, default=2023,
        help="Last year to download (inclusive). Default: 2023"
    )
    p.add_argument(
        "--output-dir", default="data/raw",
        help="Root directory for downloaded GRIB files. Default: data/raw"
    )
    p.add_argument(
        "--no-skip", action="store_true",
        help="Re-download files even if they already exist."
    )
    p.add_argument(
        "--dataset-plev",
        default="reanalysis-era5-pressure-levels",
        help="CDS dataset name for pressure-level data.",
    )
    p.add_argument(
        "--dataset-sfc",
        default="reanalysis-era5-single-levels",
        help="CDS dataset name for single-level data.",
    )
    args = p.parse_args()

    # Override output paths if user supplied a different --output-dir
    global RAW_DATA_DIR, PLEV_DIR, SFC_DIR
    RAW_DATA_DIR = Path(args.output_dir)
    PLEV_DIR     = RAW_DATA_DIR / "plev"
    SFC_DIR      = RAW_DATA_DIR / "sfc"

    PLEV_DIR.mkdir(parents=True, exist_ok=True)
    SFC_DIR.mkdir(parents=True, exist_ok=True)

    years = list(range(args.start_year, args.end_year + 1))
    log.info("Downloading ERA5 MJO data for %d years (%d–%d)",
             len(years), args.start_year, args.end_year)
    log.info("Output: %s", RAW_DATA_DIR.resolve())

    # Initialise CDS client (reads ~/.cdsapirc automatically)
    client = cdsapi.Client()

    failed_years = []
    for year in years:
        try:
            download_year(
                client=client,
                year=year,
                dataset_plev=args.dataset_plev,
                dataset_sfc=args.dataset_sfc,
                skip_existing=not args.no_skip,
            )
        except Exception as exc:
            log.error("[%d] Download FAILED: %s", year, exc)
            failed_years.append(year)

    # Summary
    log.info("=" * 55)
    log.info("Download complete. %d / %d years succeeded.",
             len(years) - len(failed_years), len(years))
    if failed_years:
        log.warning("Failed years (re-run to retry): %s", failed_years)
    else:
        log.info("All years downloaded successfully ✅")
    log.info("PLEV files : %s", PLEV_DIR)
    log.info("SFC  files : %s", SFC_DIR)
    log.info("=" * 55)
    log.info(
        "Next step: run the anemoi-datasets recipe to build the zarr:\n"
        "    anemoi-datasets create \\\n"
        "        configs/dataset/mjo_era5_local.yaml \\\n"
        "        data/era5_mjo_raw.zarr"
    )


if __name__ == "__main__":
    main()
