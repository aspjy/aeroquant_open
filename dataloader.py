"""Load the 18-feature AeroQuant demo and pad aircraft sets by batch."""

import hashlib
import pickle
from datetime import datetime, timedelta

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset


FEATURE_NAMES = (
    "latitude", "longitude", "height", "speed",
    "climbOrDescendSpeed", "direction", "dialSpeed", "dialHeight",
    "dist2area_AP", "dist2area_AR",
    "hour_sin", "hour_cos", "minute_sin", "minute_cos",
    "is_in_AP", "is_in_AR", "approach_factor_AP", "approach_factor_AR",
)
GROUPS = {
    "location": ("latitude", "longitude", "height"),
    "kinematic": ("speed", "climbOrDescendSpeed", "direction"),
    "control": ("dialSpeed", "dialHeight"),
    "boundary": ("dist2area_AP", "dist2area_AR", "is_in_AP", "is_in_AR", "approach_factor_AP", "approach_factor_AR"),
    "temporal": ("hour_sin", "hour_cos", "minute_sin", "minute_cos"),
}
REGIONS = ("AP", "AC")
SPLITS = ("train", "validation", "test")
TASKS = {
    f"{name}{horizon}": (target_type, horizon)
    for name, target_type in (("Int", "cumulative"), ("Ins", "point"))
    for horizon in (15, 30, 60, 90)
}


def dataset_metadata(task, splits):
    target_type, horizon = TASKS[task]
    return {
        "task": task,
        "target_type": target_type,
        "horizon_minutes": horizon,
        "target_order": list(REGIONS),
        "feature_dim": len(FEATURE_NAMES),
        "num_samples": len(splits),
        "split_counts": {name: splits.count(name) for name in SPLITS},
    }


class TrafficFlowDataset(Dataset):
    def __init__(self, path, task="Int15"):
        with open(path, "rb") as handle:
            self.sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
            handle.seek(0)
            data = pickle.load(handle)
        if tuple(data["feature_names"]) != FEATURE_NAMES:
            raise ValueError("Expected the 18 AeroQuant features in the documented order")
        metadata = data.get("metadata", {})
        if tuple(metadata.get("target_order", ())) not in (REGIONS, ("AP", "AR")):
            raise ValueError("Expected target columns in [AP, AC] order")
        target_type, horizon_minutes = TASKS[task]
        if (metadata.get("task", task), metadata.get("target_type"), metadata.get("horizon_minutes")) != (
            task, target_type, horizon_minutes
        ):
            raise ValueError(f"Expected {task} data ({target_type}, {horizon_minutes} minutes)")

        self.states = [np.asarray(snapshot, dtype=np.float32) for snapshot in data["X"]]
        self.targets = np.asarray(data["y"], dtype=np.float32)
        self.timestamps = [str(timestamp) for timestamp in data["timestamps"]]
        times = [datetime.fromisoformat(timestamp) for timestamp in self.timestamps]
        if self.targets.shape != (len(self.states), len(REGIONS)):
            raise ValueError("Expected y with shape [number of snapshots, 2]")
        if not np.isfinite(self.targets).all() or (self.targets < 0).any():
            raise ValueError("Expected finite nonnegative demand targets")
        if len(times) != len(self.states) or any(a >= b for a, b in zip(times, times[1:])):
            raise ValueError("Expected one strictly increasing timestamp per snapshot")
        for index, states in enumerate(self.states):
            if states.ndim != 2 or states.shape[1] != len(FEATURE_NAMES) or not np.isfinite(states).all():
                raise ValueError(f"X[{index}] must be a finite [number of aircraft, {len(FEATURE_NAMES)}] matrix")

        self.splits = {split: [] for split in SPLITS}
        for i, split in enumerate(data["split"]):
            if split not in self.splits:
                raise ValueError(f"Unknown split {split!r}. Use train, validation, or test.")
            self.splits[split].append(i)
        ordered = [i for indices in self.splits.values() for i in indices]
        if ordered != list(range(len(times))) or not all(self.splits.values()):
            raise ValueError("Expected nonempty sequential train, validation, and test splits")
        horizon = timedelta(minutes=horizon_minutes)
        for earlier, later in zip(SPLITS, SPLITS[1:]):
            if times[self.splits[earlier][-1]] + horizon >= times[self.splits[later][0]]:
                raise ValueError(f"The last {earlier} target window reaches the {later} split")

    def __len__(self):
        return len(self.states)

    def __getitem__(self, index):
        return torch.from_numpy(self.states[index]), torch.from_numpy(self.targets[index]), self.timestamps[index]


def collate_aircraft_sets(batch):
    states, targets, timestamps = zip(*batch)
    max_aircraft = max(1, max(len(snapshot) for snapshot in states))
    padded = torch.zeros(len(batch), max_aircraft, len(FEATURE_NAMES), dtype=torch.float32)
    mask = torch.zeros(len(batch), max_aircraft, dtype=torch.bool)
    for row, snapshot in enumerate(states):
        padded[row, :len(snapshot)] = snapshot
        mask[row, :len(snapshot)] = True
    return padded, torch.stack(targets), mask, timestamps


def build_loaders(dataset, batch_size, *, seed, pin_memory):
    return {
        name: DataLoader(
            Subset(dataset, indices), batch_size=batch_size, shuffle=name == "train",
            collate_fn=collate_aircraft_sets, pin_memory=pin_memory,
            generator=torch.Generator().manual_seed(seed),
        )
        for name, indices in dataset.splits.items()
    }
