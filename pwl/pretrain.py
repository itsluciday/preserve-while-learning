"""Train the native-label first stage from random initialization through epoch 240."""

import argparse
import json
import math
from pathlib import Path

import torch

from pwl.models.perception import PerceptionModel
from pwl.runtime import (
    add_data_arguments,
    check_data_splits,
    load_weights,
    make_loader,
    seed_everything,
)
from pwl.training.losses import PerceptionLoss
from pwl.training.pretraining import run_pretraining


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.set_defaults(workers=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if (
        not 1 <= args.epochs <= 240
        or args.batch_size < 1
        or args.learning_rate <= 0
        or not math.isfinite(args.learning_rate)
        or args.workers < 0
        or any(s < 64 or s % 32 for s in args.image_size)
    ):
        parser.error(
            "Use 1..240 epochs, positive batch size/LR and image dimensions divisible by 32"
        )
    try:
        check_data_splits(args)
    except ValueError as error:
        parser.error(str(error))
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory; resume into a fresh directory")
    if args.resume and not args.resume.is_file():
        parser.error("Supply an existing first-stage resume state")
    seed_everything(args.seed)
    model = PerceptionModel().to(torch.device(args.device))
    initial = load_weights(args.resume, model) if args.resume else None
    training = {task: make_loader(args, task, True, shuffle=False) for task in ("det", "seg")}
    validation = {task: make_loader(args, task) for task in ("det", "seg")}
    args.output.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(
        stage=1,
        task_interval=2,
        pseudo_labels=False,
        cosine_horizon=360,
        scheduler_restart_after=140,
        shuffle=False,
        training_samples={k: len(v.dataset) for k, v in training.items()},
        validation_samples={k: len(v.dataset) for k, v in validation.items()},
    )
    (args.output / "runtime.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return run_pretraining(model, training, validation, PerceptionLoss(), args, initial)


if __name__ == "__main__":
    main()
