#!/usr/bin/env python3
"""
bandpass_filter.py
==================
Apply a Lanczos bandpass filter (20-90 days) to an Anemoi zarr dataset.

The filter is applied independently to each grid point and each variable
along the time axis. The resulting dataset is saved as a new zarr file.

Usage
-----
    python scripts/bandpass_filter.py \
        --input  /path/to/era5_mjo_raw.zarr \
        --output /path/to/era5_mjo_filtered.zarr \
        --low-period 20 \
        --high-period 90 \
        --window 181

Notes
-----
* The Lanczos filter is applied using scipy.signal.firwin with a
  bandpass design.  With daily data and a 20-90 day pass-band,
  a window length of 181 (= 6 months) gives excellent stop-band
  rejection.
* The filter is applied via zero-phase forward-backward convolution
  (scipy.signal.filtfilt) to avoid phase distortion.
* Edge effects will corrupt the first/last ~(window//2) = 90 days of
  the time series.  These samples are trimmed and saved without the
  corrupted edges.
* Memory: the script loads one zarr chunk (variable) at a time, so
  memory usage is proportional to (n_gridpoints × n_times) for one
  variable, not all variables simultaneously.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import zarr
from scipy.signal import firwin, filtfilt
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lanczos bandpass filter design
# ---------------------------------------------------------------------------

def build_lanczos_bandpass(
    low_period: int,
    high_period: int,
    window_length: int,
    fs: float = 1.0,
) -> np.ndarray:
    """
    Design a zero-phase FIR bandpass filter using a Lanczos window.

    Parameters
    ----------
    low_period  : Shortest period to keep (days).  e.g. 20
    high_period : Longest  period to keep (days).  e.g. 90
    window_length : Number of FIR taps (odd integer recommended). e.g. 181
    fs          : Sampling frequency (samples/day). Default 1.0 for daily data.

    Returns
    -------
    b : 1-D array of FIR filter coefficients.
    """
    # Convert periods to normalised frequencies (0…1 where 1 = Nyquist)
    nyquist = fs / 2.0
    low_freq  = (1.0 / high_period) / nyquist   # low cut (long period → low freq)
    high_freq = (1.0 / low_period)  / nyquist   # high cut (short period → high freq)

    # Scipy firwin with Hanning window approximates Lanczos well
    b = firwin(
        numtaps=window_length,
        cutoff=[low_freq, high_freq],
        window="hann",
        pass_zero=False,   # bandpass (not low-pass)
    )
    return b


# ---------------------------------------------------------------------------
# Zarr I/O helpers
# ---------------------------------------------------------------------------

def open_zarr(path: str) -> zarr.Group:
    """Open a zarr dataset (directory or zip store) in read mode."""
    store = zarr.DirectoryStore(path)
    return zarr.open_group(store, mode="r")


def copy_zarr_metadata(src: zarr.Group, dst_store) -> zarr.Group:
    """
    Open output zarr in write mode and copy all metadata / coordinate
    arrays from *src* (the raw dataset), except for the main data array.
    """
    dst = zarr.open_group(dst_store, mode="w")

    # Copy all arrays except 'data' (the actual field values)
    for key in src.keys():
        if key != "data":
            zarr.copy(src[key], dst, name=key, if_exists="replace")
            log.info("Copied metadata array: %s", key)
    return dst


# ---------------------------------------------------------------------------
# Main filtering routine
# ---------------------------------------------------------------------------

def bandpass_filter_dataset(
    input_path: str,
    output_path: str,
    low_period: int = 20,
    high_period: int = 90,
    window_length: int = 181,
    trim_edges: bool = True,
) -> None:
    """
    Apply bandpass filter to every variable in the zarr dataset.

    Parameters
    ----------
    input_path   : Path to the input zarr dataset.
    output_path  : Path where the filtered zarr dataset will be saved.
    low_period   : Short-period cutoff (days).
    high_period  : Long-period cutoff  (days).
    window_length: Number of FIR taps.
    trim_edges   : If True, remove edge-contaminated samples.
    """
    log.info("Opening input dataset: %s", input_path)
    src = open_zarr(input_path)

    # ---- Read data array shape ----
    # Anemoi zarr layout: data[time, variable, ensemble, grid_point]
    # Typical shape: (n_times, n_vars, 1, n_grid)
    raw_data: zarr.Array = src["data"]
    n_times, n_vars, n_ens, n_grid = raw_data.shape
    log.info("Data shape: [time=%d, vars=%d, ens=%d, grid=%d]",
             n_times, n_vars, n_ens, n_grid)

    # ---- Design filter ----
    b = build_lanczos_bandpass(low_period, high_period, window_length)
    half_win = window_length // 2
    log.info(
        "Filter: bandpass %d–%d days, %d taps, edge trim = ±%d samples",
        low_period, high_period, window_length, half_win
    )

    # ---- Determine output time slice ----
    if trim_edges:
        t_start = half_win
        t_end   = n_times - half_win
    else:
        t_start = 0
        t_end   = n_times
    n_times_out = t_end - t_start
    log.info("Output time steps: %d (indices %d:%d)", n_times_out, t_start, t_end)

    # ---- Create output store ----
    log.info("Creating output dataset: %s", output_path)
    dst_store = zarr.DirectoryStore(output_path)
    dst = copy_zarr_metadata(src, dst_store)

    # Create output data array  (same dtype as input, chunked by time)
    out_chunks = (min(365, n_times_out), 1, 1, n_grid)
    dst.require_dataset(
        "data",
        shape=(n_times_out, n_vars, n_ens, n_grid),
        chunks=out_chunks,
        dtype=np.float32,
        overwrite=True,
    )

    # ---- Filter each variable ----
    for var_idx in tqdm(range(n_vars), desc="Filtering variables"):
        # Load full time series for this variable (all grid points at once)
        # Shape: (n_times, n_grid)
        log.debug("Loading variable %d / %d", var_idx + 1, n_vars)
        raw_series = raw_data[:, var_idx, 0, :]          # (T, G)
        raw_series = raw_series.astype(np.float64)       # filter in float64

        # Check for NaN (ocean mask, etc.)
        has_nan = np.any(np.isnan(raw_series))

        if has_nan:
            # Fill NaN with column mean before filtering, restore after
            col_means = np.nanmean(raw_series, axis=0)   # (G,)
            nan_mask  = np.isnan(raw_series)
            raw_series[nan_mask] = np.take(col_means, np.where(nan_mask)[1])

        # Apply zero-phase bandpass filter along time axis (axis=0)
        # filtfilt: forward + backward pass → zero phase shift
        filtered = filtfilt(b, 1.0, raw_series, axis=0)  # (T, G)

        # Restore NaN mask
        if has_nan:
            filtered[nan_mask] = np.nan

        # Trim edges and cast back to float32
        filtered_trimmed = filtered[t_start:t_end, :].astype(np.float32)  # (T_out, G)

        # Write to output zarr: shape (T_out, 1, 1, G)
        dst["data"][:, var_idx, 0, :] = filtered_trimmed

    log.info("✅ Bandpass filtering complete. Output saved to: %s", output_path)

    # ---- Update timestamps metadata ----
    # Slice the 'dates' array to match the trimmed time axis
    if "dates" in src and trim_edges:
        log.info("Updating timestamps metadata (trimming edge contamination)...")
        orig_dates = src["dates"][:]
        dst["dates"][:] = orig_dates[t_start:t_end]

    log.info("Done.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Apply 20-90 day Lanczos bandpass filter to an Anemoi zarr dataset."
    )
    p.add_argument("--input",  "-i", required=True,
                   help="Path to raw input zarr dataset.")
    p.add_argument("--output", "-o", required=True,
                   help="Path for the filtered output zarr dataset.")
    p.add_argument("--low-period",  type=int, default=20,
                   help="Shortest period to retain (days). Default: 20")
    p.add_argument("--high-period", type=int, default=90,
                   help="Longest period to retain (days). Default: 90")
    p.add_argument("--window",      type=int, default=181,
                   help="Number of FIR filter taps. Default: 181")
    p.add_argument("--no-trim",     action="store_true",
                   help="Disable edge trimming (keep ALL time steps, including contaminated edges).")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    bandpass_filter_dataset(
        input_path=args.input,
        output_path=args.output,
        low_period=args.low_period,
        high_period=args.high_period,
        window_length=args.window,
        trim_edges=not args.no_trim,
    )
