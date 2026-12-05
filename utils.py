"""Shared configuration, evaluation and quantile calibration utilities."""

import json
import random
from pathlib import Path

import numpy as np
import torch

from dataloader import REGIONS, TrafficFlowDataset, build_loaders


ROOT = Path(__file__).resolve().parent
DEFAULT_OPT = ROOT / "optDir" / "opt.json"


def load_options(path, task="Int15"):
    options = json.loads(path.read_text(encoding="utf-8"))
    data_file = options["data_files"][task] if "data_files" in options else options["data_file"]
    options["data_file"] = ROOT / data_file
    options["logdir"] = ROOT / options["logdir"]
    if task != "Int15":
        options["logdir"] = options["logdir"] / task
    options["task"] = task
    return options


def save_json(path, contents):
    path.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def configure_runtime(options, force_cpu):
    seed = options["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(options["num_threads"])
    use_cuda = options["cuda"] and not force_cpu and torch.cuda.is_available()
    return torch.device("cuda" if use_cuda else "cpu")


def prepare_data(options, device):
    dataset = TrafficFlowDataset(options["data_file"], options["task"])
    loaders = build_loaders(
        dataset, options["batch_size"],
        seed=options["seed"], pin_memory=device.type == "cuda",
    )
    manifest = {
        "sha256": dataset.sha256,
        "sample_counts": {name: len(loader.dataset) for name, loader in loaders.items()},
    }
    return loaders, manifest


@torch.inference_mode()
def predict(model, loader, levels, crps, device):
    model.eval()
    predictions, observations, scores, timestamps = [], [], [], []
    for states, targets, mask, times in loader:
        states, mask = states.to(device), mask.to(device)
        parameters = model(states, mask)
        predictions.append(model.quantiles(parameters, levels).cpu().numpy())
        observations.append(targets.numpy())
        scores.append(crps(model, parameters, targets.to(device)).cpu().numpy())
        timestamps.extend(times)
    return np.concatenate(predictions), np.concatenate(observations), np.concatenate(scores), timestamps


def calibration_offsets(predictions, observations, levels):
    residuals = np.sort(observations[..., None] - predictions, axis=0)
    size = len(observations)
    ranks = np.minimum(np.ceil((size + 1) * levels).astype(int), size) - 1
    return residuals[ranks, :, np.arange(len(levels))].T


def evaluate(predictions, calibrated, observations, scores, levels):
    median_index = list(levels).index(0.5)
    report = {}
    for i, region in enumerate(REGIONS):
        truth = observations[:, i]
        errors = predictions[:, i, median_index] - truth
        raw_coverage = (truth[:, None] <= predictions[:, i]).mean(axis=0)
        calibrated_coverage = (truth[:, None] <= calibrated[:, i]).mean(axis=0)
        report[region] = {
            "raw_median_mae": float(np.abs(errors).mean()),
            "raw_median_rmse": float(np.sqrt(np.square(errors).mean())),
            "raw_crps": float(scores[:, i].mean()),
            "raw_mace": float(np.abs(raw_coverage - levels).mean()),
            "calibrated_mace": float(np.abs(calibrated_coverage - levels).mean()),
            "raw_coverage": raw_coverage.tolist(),
            "calibrated_coverage": calibrated_coverage.tolist(),
        }
    return report
