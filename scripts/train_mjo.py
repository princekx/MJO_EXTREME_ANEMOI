#!/usr/bin/env python3
"""
train_mjo.py
============
Two-stage training script for the Anemoi MJO forecasting GNN.

Stage 1 — Single-step training:
    Trains the model with rollout=1 (1-day prediction) for many epochs.
    This stabilizes the model weights before increasing the rollout.

Stage 2 — Rollout fine-tuning:
    Resumes from the Stage 1 checkpoint and incrementally increases the
    rollout from 1 up to 20 (= 20-day lead time).

Usage
-----
    # Stage 1
    python scripts/train_mjo.py --stage 1 --config configs/training/mjo_training.yaml

    # Stage 2 (after stage 1 is complete)
    python scripts/train_mjo.py --stage 2 --config configs/training/mjo_training.yaml \
        --checkpoint /path/to/stage1_checkpoint.ckpt

    # Or use anemoi-training directly (recommended):
    anemoi-training train --config-dir configs/training --config-name mjo_training
"""

import argparse
import logging
import os
import subprocess
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def run_anemoi_train(
    config_dir: str,
    config_name: str,
    overrides: list[str],
) -> int:
    """
    Invoke the anemoi-training CLI programmatically.
    Returns the process returncode.
    """
    cmd = [
        sys.executable, "-m", "anemoi.training.train",
        f"--config-dir={config_dir}",
        f"--config-name={config_name}",
    ] + overrides

    log.info("Running command:\n  %s", " ".join(cmd))
    result = subprocess.run(cmd)
    return result.returncode


def stage1(config_dir: str, config_name: str) -> None:
    """Single-step training (rollout.max=1). Run until convergence."""
    log.info("=" * 60)
    log.info("STAGE 1: Single-step training (rollout=1)")
    log.info("=" * 60)

    overrides = [
        "training.rollout.start=1",
        "training.rollout.max=1",
        "training.rollout.epoch_increment=0",     # no increment in stage 1
        "training.max_epochs=80",
        "training.run_id=mjo_gnn_v1_stage1",
        "training.lr.rate=0.0003",
        "training.lr.iterations=100000",
    ]

    rc = run_anemoi_train(config_dir, config_name, overrides)
    if rc != 0:
        log.error("Stage 1 training failed (returncode=%d).", rc)
        sys.exit(rc)
    log.info("Stage 1 complete ✅")


def stage2(config_dir: str, config_name: str, checkpoint: str) -> None:
    """
    Fine-tune with incrementally increasing rollout (1 → 20).
    Runs at a lower LR to avoid overfitting.
    """
    log.info("=" * 60)
    log.info("STAGE 2: Rollout fine-tuning (rollout 1 → 20)")
    log.info("=" * 60)
    log.info("Resuming from checkpoint: %s", checkpoint)

    overrides = [
        "training.rollout.start=1",
        "training.rollout.max=20",
        "training.rollout.epoch_increment=1",
        "training.max_epochs=50",
        "training.run_id=mjo_gnn_v1_stage2",
        f"training.fork_run_id=mjo_gnn_v1_stage1",
        # Lower LR for fine-tuning
        "training.lr.rate=0.00003",
        "training.lr.min=0.000003",
        "training.lr.iterations=50000",
        # Limit batches to avoid overfitting on specific time windows
        "dataloader.training.limit_batches=200",
    ]

    rc = run_anemoi_train(config_dir, config_name, overrides)
    if rc != 0:
        log.error("Stage 2 training failed (returncode=%d).", rc)
        sys.exit(rc)
    log.info("Stage 2 complete ✅")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Two-stage MJO GNN training via Anemoi."
    )
    p.add_argument("--stage", type=int, choices=[1, 2], required=True,
                   help="Training stage: 1 (single-step) or 2 (rollout fine-tune).")
    p.add_argument("--config", default="configs/training/mjo_training.yaml",
                   help="Path to the Hydra training config YAML.")
    p.add_argument("--checkpoint", default=None,
                   help="[Stage 2] Path to Stage 1 checkpoint (.ckpt).")
    args = p.parse_args()

    config_path = os.path.abspath(args.config)
    config_dir  = os.path.dirname(config_path)
    config_name = os.path.splitext(os.path.basename(config_path))[0]

    if args.stage == 1:
        stage1(config_dir, config_name)
    elif args.stage == 2:
        if args.checkpoint is None:
            log.error("--checkpoint is required for stage 2.")
            sys.exit(1)
        stage2(config_dir, config_name, args.checkpoint)


if __name__ == "__main__":
    main()
