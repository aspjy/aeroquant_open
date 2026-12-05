"""Train AeroQuant and save the checkpoint with the lowest validation loss."""

import argparse
import csv
import math
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F

from dataloader import FEATURE_NAMES, TASKS
from model import AeroQuant
from module import SplineCRPSLoss
from utils import DEFAULT_OPT, configure_runtime, load_options, prepare_data


def run_epoch(model, loader, crps, options, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(3, device=device)
    with torch.set_grad_enabled(training):
        for states, targets, mask, _ in loader:
            states, targets, mask = states.to(device), targets.to(device), mask.to(device)
            parameters = model(states, mask)
            distribution_loss = crps(model, parameters, targets).mean()
            median = model.quantiles(parameters, [0.5]).squeeze(-1)
            median_loss = F.huber_loss(median, targets)
            loss = distribution_loss + options["point_loss_weight"] * median_loss
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), options["grad_clip"])
                optimizer.step()
            totals += torch.stack((loss, distribution_loss, median_loss)).detach() * len(targets)
    averages = (totals / len(loader.dataset)).tolist()
    return dict(zip(("loss", "crps", "median_huber"), averages))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opt", type=Path, default=DEFAULT_OPT)
    parser.add_argument("--task", choices=TASKS, default="Int15")
    parser.add_argument("--epochs", type=int, help="Override the configured epoch limit")
    parser.add_argument("--output-dir", type=Path, help="Override the configured output directory")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    options = load_options(args.opt, args.task)
    epochs = options["epochs"] if args.epochs is None else args.epochs
    if epochs < 1:
        parser.error("epochs must be positive")
    output_dir = args.output_dir or options["logdir"]
    device = configure_runtime(options, args.cpu)
    loaders, data_manifest = prepare_data(options, device)
    print(f"{args.task} | device {device} | samples {data_manifest['sample_counts']}", flush=True)

    model = AeroQuant(**options["model"])
    train_split = loaders["train"].dataset
    train_targets = torch.from_numpy(train_split.dataset.targets[train_split.indices])
    model.spline_head.initialize_medians(train_targets.quantile(0.5, dim=0))
    model.to(device)
    crps = SplineCRPSLoss(options["crps_nodes"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["lr"], weight_decay=options["weight_decay"])
    # ReduceLROnPlateau steps after the number of bad epochs exceeds its patience.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(0, options["lr_patience"] - 1), threshold=0.0,
    )

    best_loss = math.inf
    best_checkpoint = None
    history = []
    for epoch in range(1, epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        train = run_epoch(model, loaders["train"], crps, options, device, optimizer)
        val = run_epoch(model, loaders["validation"], crps, options, device)
        if not math.isfinite(train["loss"]) or not math.isfinite(val["loss"]):
            raise RuntimeError(f"Non-finite loss at epoch {epoch}")
        scheduler.step(val["loss"])
        history.append({
            "epoch": epoch, "lr": lr,
            **{f"train_{key}": value for key, value in train.items()},
            **{f"val_{key}": value for key, value in val.items()},
        })
        if val["loss"] < best_loss:
            best_loss = val["loss"]
            best_checkpoint = {
                "model_state": deepcopy(model.state_dict()),
                "model_config": options["model"],
                "feature_names": list(FEATURE_NAMES),
                "task": args.task,
                "data": data_manifest,
                "crps_nodes": options["crps_nodes"],
                "seed": options["seed"],
                "epoch": epoch,
                "val_loss": best_loss,
            }
        print(f"Epoch {epoch:03d}/{epochs:03d} | train {train['loss']:.5f} | val {val['loss']:.5f}", flush=True)
        if epoch - best_checkpoint["epoch"] >= options["patience"]:
            break

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / options["checkpoint_name"]
    torch.save(best_checkpoint, checkpoint_path)
    with (output_dir / "training_history.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    print(f"Saved epoch {best_checkpoint['epoch']} to {checkpoint_path}")


if __name__ == "__main__":
    main()
