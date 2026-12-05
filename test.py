"""Calibrate AeroQuant on validation snapshots and evaluate on held-out snapshots."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from dataloader import FEATURE_NAMES, REGIONS, TASKS
from model import AeroQuant
from module import SplineCRPSLoss
from utils import (
    DEFAULT_OPT, calibration_offsets, configure_runtime, evaluate, load_options,
    predict, prepare_data, save_json,
)


def write_predictions(path, timestamps, observations, predictions, calibrated, levels):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "timestamp", "region", "observed",
            *(f"raw_q{level}" for level in levels),
            *(f"calibrated_q{level}" for level in levels),
        ])
        for i, timestamp in enumerate(timestamps):
            for j, region in enumerate(REGIONS):
                writer.writerow([timestamp, region, observations[i, j], *predictions[i, j], *calibrated[i, j]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opt", type=Path, default=DEFAULT_OPT)
    parser.add_argument("--task", choices=TASKS, default="Int15")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Default is the checkpoint's directory")
    parser.add_argument("--quantiles", type=float, nargs="+", help="Override the configured quantile levels")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    options = load_options(args.opt, args.task)
    checkpoint_path = args.checkpoint or options["logdir"] / options["checkpoint_name"]
    output_dir = args.output_dir or checkpoint_path.parent
    levels = np.asarray(sorted({0.5, *(args.quantiles or options["quantiles"])}), dtype=np.float64)
    if not np.all((0.0 < levels) & (levels < 1.0)):
        parser.error("quantile levels must be strictly between 0 and 1")
    device = configure_runtime(options, args.cpu)
    loaders, data_manifest = prepare_data(options, device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint.get("task", "Int15") != args.task:
        raise ValueError(f"Checkpoint belongs to {checkpoint.get('task', 'Int15')}, expected {args.task}")
    if checkpoint.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("Expected a checkpoint trained with the 18-feature AeroQuant schema")
    if checkpoint["data"] != data_manifest:
        raise ValueError("Evaluation data or split settings differ from the training checkpoint")
    model = AeroQuant(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    crps = SplineCRPSLoss(checkpoint["crps_nodes"]).to(device)

    val_predictions, val_targets, _, _ = predict(model, loaders["validation"], levels, crps, device)
    offsets = calibration_offsets(val_predictions, val_targets, levels)
    predictions, observations, scores, timestamps = predict(model, loaders["test"], levels, crps, device)
    calibrated = np.sort(np.maximum(predictions + offsets, 0.0), axis=-1)
    report = evaluate(predictions, calibrated, observations, scores, levels)

    output_dir.mkdir(parents=True, exist_ok=True)
    target_type, horizon_minutes = TASKS[args.task]
    save_json(output_dir / "test_metrics.json", {
        "task": args.task, "target_type": target_type,
        "horizon_minutes": horizon_minutes, "regions": list(REGIONS), "feature_names": list(FEATURE_NAMES),
        "data": data_manifest,
        "checkpoint_epoch": checkpoint["epoch"], "quantiles": levels.tolist(),
        "validation_offsets": dict(zip(REGIONS, offsets.tolist())), "metrics": report,
    })
    write_predictions(output_dir / "test_predictions.csv", timestamps, observations, predictions, calibrated, levels)
    print(f"{args.task} | evaluated {len(timestamps)} test snapshots from checkpoint epoch {checkpoint['epoch']}")
    for region, stats in report.items():
        print(f"{region} | MAE {stats['raw_median_mae']:.4f} | CRPS {stats['raw_crps']:.4f}")
    print(f"Saved metrics and predictions to {output_dir}")


if __name__ == "__main__":
    main()
