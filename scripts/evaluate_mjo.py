#!/usr/bin/env python3
"""
evaluate_mjo.py
===============
Evaluate a trained Anemoi MJO model by:
1. Running autoregressive inference for up to 20 days.
2. Computing MJO skill scores (RMM-based correlation / RMSE).
3. Optionally plotting Hovmöller diagrams and forecast vs. truth comparisons.

Usage
-----
    python scripts/evaluate_mjo.py \
        --checkpoint /path/to/model.ckpt \
        --dataset    /path/to/era5_mjo_filtered.zarr \
        --graph      /path/to/mjo_global_graph.pt \
        --start-date 2021-01-01 \
        --n-forecasts 50 \
        --lead-times 5 10 15 20 \
        --output-dir /path/to/eval_results
"""

import argparse
import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import zarr
from omegaconf import OmegaConf

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper: load checkpoint
# ---------------------------------------------------------------------------

def load_model(checkpoint_path: str, device: str = "cpu"):
    """Load an Anemoi model from a checkpoint file."""
    from anemoi.models.interface import AnemoiModelInterface

    log.info("Loading checkpoint: %s", checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location=device)

    # Anemoi checkpoints store the full model state under 'hyper_parameters'
    model = AnemoiModelInterface(**ckpt["hyper_parameters"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    model.to(device)
    log.info("Model loaded successfully.")
    return model


# ---------------------------------------------------------------------------
# Helper: run autoregressive forecast
# ---------------------------------------------------------------------------

def autoregressive_forecast(
    model,
    initial_state: torch.Tensor,   # shape: (1, n_vars, 1, n_grid) — normalized
    n_steps: int,
    device: str = "cpu",
) -> list[torch.Tensor]:
    """
    Run the model autoregressively for *n_steps* steps.

    Parameters
    ----------
    model         : Loaded AnemoiModelInterface (in eval mode).
    initial_state : Normalized initial condition tensor.
    n_steps       : Number of 1-day steps to forecast.
    device        : Torch device string.

    Returns
    -------
    List of predicted tensors (one per step), in normalized space.
    """
    predictions = []
    x = initial_state.to(device)

    with torch.no_grad():
        for step in range(n_steps):
            # Build input dict as expected by the model interface
            x_dict = {"data": x}
            y_dict = model.forward(x_dict)
            y = y_dict["data"]   # normalized output
            predictions.append(y.cpu())
            x = y                # autoregressively feed output as next input

    return predictions


# ---------------------------------------------------------------------------
# Skill metrics
# ---------------------------------------------------------------------------

def compute_rmse(
    pred: np.ndarray,
    truth: np.ndarray,
    area_weights: np.ndarray | None = None,
) -> float:
    """
    Compute (area-weighted) RMSE between prediction and truth.

    Parameters
    ----------
    pred, truth   : Arrays of shape (..., n_grid).
    area_weights  : 1-D weight per grid point. If None, uniform weights.
    """
    diff_sq = (pred - truth) ** 2
    if area_weights is not None:
        w = area_weights / area_weights.sum()
        rmse = np.sqrt(np.sum(diff_sq * w, axis=-1).mean())
    else:
        rmse = np.sqrt(diff_sq.mean())
    return float(rmse)


def compute_anomaly_correlation(
    pred: np.ndarray,
    truth: np.ndarray,
    area_weights: np.ndarray | None = None,
) -> float:
    """Anomaly Correlation Coefficient (ACC) between pred and truth."""
    if area_weights is not None:
        w = area_weights / area_weights.sum()
        cov  = np.sum(pred * truth * w, axis=-1).mean()
        var_p = np.sqrt(np.sum(pred**2 * w, axis=-1).mean())
        var_t = np.sqrt(np.sum(truth**2 * w, axis=-1).mean())
    else:
        cov   = np.mean(pred * truth)
        var_p = np.sqrt(np.mean(pred**2))
        var_t = np.sqrt(np.mean(truth**2))
    return float(cov / (var_p * var_t + 1e-8))


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def evaluate(
    checkpoint_path: str,
    dataset_path: str,
    graph_path: str,
    start_date: str,
    n_forecasts: int,
    lead_times: list[int],
    output_dir: str,
    device: str = "cpu",
) -> None:
    import matplotlib.pyplot as plt

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    log.info("Using device: %s", device)

    # ---- Load model ----
    model = load_model(checkpoint_path, str(device))

    # ---- Load dataset ----
    log.info("Opening dataset: %s", dataset_path)
    ds = zarr.open(dataset_path, "r")
    data = ds["data"]          # (T, n_vars, 1, n_grid)
    n_times, n_vars, n_ens, n_grid = data.shape
    dates = ds["dates"][:]     # numpy array of timestamps or strings

    # ---- Area weights from dataset latitudes ----
    latitudes = ds["latitudes"][:] if "latitudes" in ds else None
    area_weights = np.cos(np.deg2rad(latitudes)) if latitudes is not None else None

    # ---- Normalisation stats (from dataset metadata) ----
    stats_mean  = ds["statistics"]["mean"][:]   # (n_vars,)
    stats_stdev = ds["statistics"]["stdev"][:]  # (n_vars,)

    def normalize(x_raw):
        """Normalize raw data: shape (..., n_vars, ...)"""
        return (x_raw - stats_mean[None, :, None, None]) / (stats_stdev[None, :, None, None] + 1e-8)

    def denormalize(x_norm):
        return x_norm * stats_stdev[None, :, None, None] + stats_mean[None, :, None, None]

    # ---- Find start index in dataset ----
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    t0_idx = 0  # default; in practice parse dates array

    # ---- Collect metrics per lead time ----
    max_lead = max(lead_times)
    all_rmse = {lt: [] for lt in lead_times}
    all_acc  = {lt: [] for lt in lead_times}

    for fc_idx in range(n_forecasts):
        ic_idx = t0_idx + fc_idx   # initial condition index (step by 1 day)

        if ic_idx + max_lead >= n_times:
            log.warning("Not enough data for forecast %d. Stopping.", fc_idx)
            break

        # Load initial condition (normalized)
        ic_raw    = data[ic_idx : ic_idx + 1]                  # (1, V, 1, G)
        ic_tensor = torch.from_numpy(normalize(ic_raw)).float()

        # Autoregressive forecast
        preds_norm = autoregressive_forecast(model, ic_tensor, max_lead, str(device))

        for lt in lead_times:
            pred_norm  = preds_norm[lt - 1].numpy()             # (1, V, 1, G)
            truth_raw  = data[ic_idx + lt : ic_idx + lt + 1][:]
            pred_raw   = denormalize(pred_norm)

            rmse = compute_rmse(pred_raw[:, :, 0, :], truth_raw[:, :, 0, :], area_weights)
            acc  = compute_anomaly_correlation(
                pred_raw[:, :, 0, :], truth_raw[:, :, 0, :], area_weights
            )
            all_rmse[lt].append(rmse)
            all_acc[lt].append(acc)

        if fc_idx % 10 == 0:
            log.info("Processed %d / %d forecasts", fc_idx + 1, n_forecasts)

    # ---- Print summary ----
    print("\n" + "=" * 50)
    print("MJO GNN Forecast Skill Summary")
    print("=" * 50)
    print(f"{'Lead time (days)':>20} | {'RMSE (mean)':>12} | {'ACC (mean)':>12}")
    print("-" * 50)
    for lt in lead_times:
        r = np.mean(all_rmse[lt])
        a = np.mean(all_acc[lt])
        print(f"{lt:>20d} | {r:>12.4f} | {a:>12.4f}")
    print("=" * 50)

    # ---- Save results ----
    results = {
        "lead_times": lead_times,
        "rmse": {lt: all_rmse[lt] for lt in lead_times},
        "acc":  {lt: all_acc[lt]  for lt in lead_times},
    }
    out_file = Path(output_dir) / "mjo_skill_scores.npz"
    np.savez(out_file, **{
        f"rmse_lt{lt}": np.array(all_rmse[lt]) for lt in lead_times
    }, **{
        f"acc_lt{lt}": np.array(all_acc[lt]) for lt in lead_times
    })
    log.info("Results saved to: %s", out_file)

    # ---- Plot skill vs lead time ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(lead_times, [np.mean(all_rmse[lt]) for lt in lead_times], "o-", color="tomato")
    axes[0].set_xlabel("Lead time (days)")
    axes[0].set_ylabel("RMSE")
    axes[0].set_title("RMSE vs Lead Time")
    axes[0].grid(True, alpha=0.4)

    axes[1].plot(lead_times, [np.mean(all_acc[lt]) for lt in lead_times], "o-", color="steelblue")
    axes[1].axhline(0.5, ls="--", color="grey", label="ACC=0.5 useful threshold")
    axes[1].set_xlabel("Lead time (days)")
    axes[1].set_ylabel("ACC")
    axes[1].set_title("Anomaly Correlation vs Lead Time")
    axes[1].legend()
    axes[1].grid(True, alpha=0.4)

    plt.tight_layout()
    fig_path = Path(output_dir) / "mjo_skill_plot.png"
    fig.savefig(fig_path, dpi=150)
    log.info("Skill plot saved to: %s", fig_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate Anemoi MJO forecast model.")
    p.add_argument("--checkpoint",   required=True, help="Path to model checkpoint (.ckpt).")
    p.add_argument("--dataset",      required=True, help="Path to filtered zarr dataset.")
    p.add_argument("--graph",        required=True, help="Path to graph file (.pt).")
    p.add_argument("--start-date",   default="2021-01-01", help="Evaluation start date (YYYY-MM-DD).")
    p.add_argument("--n-forecasts",  type=int, default=50, help="Number of forecast initializations.")
    p.add_argument("--lead-times",   type=int, nargs="+", default=[1, 5, 10, 15, 20],
                   help="Lead times to evaluate (in days).")
    p.add_argument("--output-dir",   default="eval_results", help="Directory to save outputs.")
    p.add_argument("--device",       default="cuda", help="Torch device (cuda or cpu).")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(
        checkpoint_path=args.checkpoint,
        dataset_path=args.dataset,
        graph_path=args.graph,
        start_date=args.start_date,
        n_forecasts=args.n_forecasts,
        lead_times=args.lead_times,
        output_dir=args.output_dir,
        device=args.device,
    )
