"""Command-line entry point for stage-two Preserve While Learning training."""

import argparse
import json
import math
from pathlib import Path

import torch

from pwl.enhancers.sam_enhancer import SAMEnhancer
from pwl.models.perception import PerceptionModel
from pwl.runtime import (
    add_data_arguments,
    check_data_splits,
    load_weights,
    make_loader,
    seed_everything,
)
from pwl.training.engine import run_training
from pwl.training.losses import PerceptionLoss


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--initial-weights", type=Path)
    source.add_argument("--resume", type=Path)
    parser.add_argument("--sam-weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if (
        args.epochs < 1
        or args.batch_size < 1
        or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
        or args.workers < 0
        or any(s < 64 or s % 32 for s in args.image_size)
    ):
        parser.error(
            "Use positive epochs/batch size, nonnegative workers and image dimensions >=64 divisible by 32"
        )
    try:
        check_data_splits(args)
    except ValueError as error:
        parser.error(str(error))
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory; resume into a fresh directory")
    if not args.sam_weights.is_file() or not (args.resume or args.initial_weights).is_file():
        parser.error("Supply existing initial/resume and MobileSAM weights")
    seed_everything(args.seed)
    device = torch.device(args.device)
    model = PerceptionModel().to(device)
    initial = load_weights(args.resume or args.initial_weights, model)
    enhancer = SAMEnhancer(args.sam_weights, device)
    training = {task: make_loader(args, task, True) for task in ("det", "seg")}
    validation = {task: make_loader(args, task) for task in ("det", "seg")}
    args.output.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(
        switch_threshold=0.02,
        loss_window=3,
        training_samples={k: len(v.dataset) for k, v in training.items()},
        validation_samples={k: len(v.dataset) for k, v in validation.items()},
    )
    (args.output / "runtime.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    run_training(model, training, validation, PerceptionLoss(), enhancer, args, initial)


if __name__ == "__main__":
    main()
