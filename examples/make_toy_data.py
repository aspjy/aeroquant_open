"""Generate synthetic 18-feature snapshots and a matching demo configuration."""

import argparse
import json
import pickle
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPLIT_COUNTS = {"train": 80, "validation": 10, "test": 10}


def make_toy_data(feature_names, horizon, seed, *, target_type="point"):
    rng = np.random.default_rng(seed)
    time = datetime(2000, 1, 1)
    distance_columns = [feature_names.index(name) for name in ("dist2area_AP", "dist2area_AR")]
    membership_columns = [feature_names.index(name) for name in ("is_in_AP", "is_in_AR")]
    approach_columns = [feature_names.index(name) for name in ("approach_factor_AP", "approach_factor_AR")]
    time_columns = [feature_names.index(name) for name in ("hour_sin", "hour_cos", "minute_sin", "minute_cos")]
    regions = np.arange(2)
    location_probabilities = (0.25, 0.35, 0.2, 0.2)  # AP, AC, outside, unobserved
    states, targets, timestamps, splits = [], [], [], []
    for split, count in SPLIT_COUNTS.items():
        locations = rng.choice(4, size=(count + horizon, 36), p=location_probabilities)
        for i in range(1, len(locations)):
            stay = rng.random(locations.shape[1]) < 0.9
            locations[i, stay] = locations[i - 1, stay]
        presence = locations[..., None] == regions
        for i in range(count):
            visible = locations[i] != 3
            size = int(visible.sum())
            snapshot = rng.standard_normal((size, len(feature_names)), dtype=np.float32)
            snapshot[:, distance_columns] = np.abs(snapshot[:, distance_columns])
            snapshot[:, membership_columns] = presence[i, visible]
            snapshot[:, approach_columns] = rng.uniform(-1, 1, size=(size, 2))
            hour_angle = 2 * np.pi * time.hour / 24
            minute_angle = 2 * np.pi * time.minute / 60
            snapshot[:, time_columns] = [np.sin(hour_angle), np.cos(hour_angle),
                                         np.sin(minute_angle), np.cos(minute_angle)]
            if target_type == "cumulative":
                demand = presence[i + 1:i + horizon + 1].any(axis=0).sum(axis=0)
            else:
                demand = presence[i + horizon].sum(axis=0)
            states.append(snapshot)
            targets.append(demand)
            timestamps.append(time.isoformat(timespec="seconds"))
            splits.append(split)
            time += timedelta(minutes=1)
        time += timedelta(minutes=horizon)

    return {
        "X": states, "y": np.asarray(targets, dtype=np.float32), "timestamps": timestamps,
        "feature_names": list(feature_names), "split": splits,
    }


def main():
    sys.path.insert(0, str(ROOT))
    from dataloader import FEATURE_NAMES, TASKS, dataset_metadata

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default="Int15")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "examples" / "toy_data")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / "aeroquant_toy.pkl"
    config_path = output_dir / "opt.json"
    target_type, horizon = TASKS[args.task]
    data = make_toy_data(FEATURE_NAMES, horizon, args.seed, target_type=target_type)
    data["metadata"] = dataset_metadata(args.task, data["split"])
    with data_path.open("wb") as handle:
        pickle.dump(data, handle, protocol=4)
    options = json.loads((ROOT / "optDir" / "opt.json").read_text(encoding="utf-8"))
    options["data_files"][args.task] = str(data_path)
    options["logdir"] = str(output_dir / "checkpoints")
    config_path.write_text(json.dumps(options, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(data['X'])} toy {args.task} snapshots to {data_path}")
    print(f"Saved configuration to {config_path}")


if __name__ == "__main__":
    main()
