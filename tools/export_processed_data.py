"""Convert prepared aircraft snapshots from NPZ to the AeroQuant pickle format."""

import argparse
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def read_snapshots(path):
    with np.load(path, allow_pickle=False) as arrays:
        states = np.asarray(arrays["X_flat"], dtype=np.float32)
        if states.ndim != 2:
            raise ValueError("Expected X_flat with shape [number of aircraft rows, 18]")
        offsets = arrays["offsets"]
        if (
            offsets.ndim != 1 or offsets.size < 2
            or not np.issubdtype(offsets.dtype, np.integer)
            or offsets[0] != 0 or offsets[-1] != len(states)
            or (offsets[1:] < offsets[:-1]).any()
        ):
            raise ValueError("Offsets must start at zero, increase or stay equal, and end at len(X_flat)")
        return {
            "X": [states[start:end].copy() for start, end in zip(offsets[:-1], offsets[1:])],
            "y": np.asarray(arrays["y"], dtype=np.float32),
            "timestamps": arrays["timestamps"].tolist(),
            "feature_names": arrays["feature_names"].tolist(),
            "split": arrays["split"].tolist(),
        }


def main():
    sys.path.insert(0, str(ROOT))
    from dataloader import TASKS, TrafficFlowDataset, dataset_metadata

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Prepared .npz file")
    parser.add_argument("--output", type=Path, required=True, help="Destination .pkl file")
    parser.add_argument("--task", choices=TASKS, required=True)
    args = parser.parse_args()

    data = read_snapshots(args.input)
    data["metadata"] = dataset_metadata(args.task, data["split"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, suffix=".pkl", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("wb") as handle:
            pickle.dump(data, handle, protocol=4)
        dataset = TrafficFlowDataset(temporary, args.task)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved {len(dataset)} {args.task} snapshots to {args.output}")


if __name__ == "__main__":
    main()
