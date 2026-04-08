# MJO Extreme Anemoi 🌊

A **graph neural network (GNN)** model for forecasting the **Madden-Julian Oscillation (MJO)** at lead times up to **20 days**, built entirely on the [Anemoi](https://anemoi.readthedocs.io) framework from ECMWF.

---

## Overview

The MJO is the dominant mode of tropical intraseasonal variability (20–90 days), driving large-scale modulation of rainfall, winds and extreme weather worldwide. This project trains a data-driven forecast model on bandpass-filtered ERA5 data to predict the MJO evolution of key variables:

| Variable | Description |
|---|---|
| `u_200`, `v_200` | Zonal & Meridional wind at 200 hPa |
| `u_850`, `v_850` | Zonal & Meridional wind at 850 hPa |
| `ttr` | Top net thermal radiation (OLR proxy) |
| `msl` | Mean sea level pressure |
| `skt` | Skin temperature |

---

## Architecture

```
ERA5 (CDS)
    │
    ▼
anemoi-datasets  ──→  era5_mjo_raw.zarr
    │
    ▼
Lanczos bandpass filter (20–90 days)  ──→  era5_mjo_filtered.zarr
    │
    ▼
anemoi-graphs  ──→  mjo_global_graph.pt
(ICO mesh, resolution 5, ~20k nodes)
    │
    ▼
anemoi-training
  Stage 1: rollout=1    (80 epochs)
  Stage 2: rollout=1→20 (50 epochs)
    │
    ▼
Evaluation: RMSE / ACC @ 5, 10, 15, 20 days
```

The model uses a **Graph Transformer Encoder-Processor-Decoder** (`AnemoiModelEncProcDec`) with:
- 512-channel latent space
- 8 transformer processor layers
- Icosahedron hidden mesh (resolution 5, ≈20 480 nodes)

---

## Project Structure

```
mjo_extreme_anemoi/
├── configs/
│   ├── dataset/
│   │   ├── mjo_era5.yaml           # Direct CDS streaming recipe
│   │   └── mjo_era5_local.yaml     # Local GRIB files recipe
│   ├── graph/
│   │   └── mjo_global_graph.yaml   # Anemoi-graphs ICO graph recipe
│   └── training/
│       └── mjo_training.yaml       # Anemoi-training Hydra config
├── scripts/
│   ├── setup_cds.sh                # Configure CDS API key
│   ├── download_era5.py            # Download ERA5 from CDS (year-by-year)
│   ├── bandpass_filter.py          # Lanczos 20–90 day bandpass filter
│   ├── train_mjo.py                # Two-stage training launcher
│   └── evaluate_mjo.py             # Forecast evaluation & skill scores
└── requirements.txt
```

---

## Quick Start

### 1. Install

```bash
python -m venv ~/envs/anemoi_mjo
source ~/envs/anemoi_mjo/bin/activate
pip install -r requirements.txt
```

### 2. Set Up CDS API Key

Register at [https://cds.climate.copernicus.eu](https://cds.climate.copernicus.eu), then:

```bash
bash scripts/setup_cds.sh
```

### 3. Download ERA5 Data

```bash
# Test with one year first
python scripts/download_era5.py --start-year 2020 --end-year 2020

# Full download (1979–2023) — downloads ~45 GRIB files per stream
python scripts/download_era5.py --start-year 1979 --end-year 2023
```

Downloads are saved to `data/raw/plev/` and `data/raw/sfc/`. Already-downloaded years are skipped automatically on re-run.

### 4. Build Zarr Dataset

```bash
mkdir -p data
anemoi-datasets create \
    configs/dataset/mjo_era5_local.yaml \
    data/era5_mjo_raw.zarr
```

### 5. Apply Bandpass Filter (20–90 days)

```bash
python scripts/bandpass_filter.py \
    --input  data/era5_mjo_raw.zarr \
    --output data/era5_mjo_filtered.zarr \
    --low-period 20 \
    --high-period 90 \
    --window 181
```

### 6. Build the Graph

```bash
anemoi-graphs create \
    configs/graph/mjo_global_graph.yaml \
    data/mjo_global_graph.pt
```

### 7. Train — Stage 1 (single-step)

Update the paths in `configs/training/mjo_training.yaml`, then:

```bash
anemoi-training train \
    --config-dir configs/training \
    --config-name mjo_training \
    training.rollout.max=1 \
    training.max_epochs=80
```

### 8. Train — Stage 2 (rollout to 20 days)

```bash
anemoi-training train \
    --config-dir configs/training \
    --config-name mjo_training \
    training.rollout.start=1 \
    training.rollout.max=20 \
    training.rollout.epoch_increment=1 \
    training.max_epochs=50 \
    training.fork_run_id=mjo_gnn_v1_stage1 \
    training.lr.rate=0.00003
```

### 9. Evaluate

```bash
python scripts/evaluate_mjo.py \
    --checkpoint experiments/mjo_gnn_v1/stage2/checkpoints/best.ckpt \
    --dataset    data/era5_mjo_filtered.zarr \
    --graph      data/mjo_global_graph.pt \
    --lead-times 5 10 15 20 \
    --n-forecasts 100
```

---

## Configuration

Key settings in `configs/training/mjo_training.yaml`:

| Parameter | Default | Description |
|---|---|---|
| `model.num_channels` | 512 | Latent space width |
| `model.processor.num_layers` | 8 | Number of transformer layers |
| `training.rollout.max` | 20 | Maximum forecast lead time (days) |
| `training.lr.rate` | 3e-4 | Peak learning rate |
| `hardware.num_gpus_per_node` | 1 | GPUs per node |

---

## Dependencies

See [requirements.txt](requirements.txt). Core packages:

- [anemoi-datasets](https://anemoi.readthedocs.io/projects/datasets)
- [anemoi-graphs](https://anemoi.readthedocs.io/projects/graphs)
- [anemoi-models](https://anemoi.readthedocs.io/projects/models)
- [anemoi-training](https://anemoi.readthedocs.io/projects/training)
- PyTorch ≥ 2.1, torch-geometric ≥ 2.4
- SciPy (for Lanczos filter)

---

## License

Apache 2.0

---

## References

- Lang et al. (2024) — [AIFS: ECMWF's data-driven forecasting system](https://arxiv.org/abs/2406.01465)
- Wheeler & Hendon (2004) — RMM MJO index
- ECMWF Anemoi documentation — https://anemoi.readthedocs.io
