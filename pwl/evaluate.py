"""Evaluate detection and segmentation, optionally with SAMEnhancer."""

import argparse
import json
from pathlib import Path

import torch

from pwl.enhancers.sam_enhancer import SAMEnhancer
from pwl.evaluation import validate
from pwl.models.perception import PerceptionModel
from pwl.runtime import (
    add_data_arguments,
    check_data_splits,
    load_weights,
    make_loader,
    seed_everything,
)
from pwl.training.losses import PerceptionLoss


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--sam-weights", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    args = parser.parse_args(argv)
    try:
        check_data_splits(args)
    except ValueError as error:
        parser.error(str(error))
    seed_everything(0)
    device = torch.device(args.device)
    model = PerceptionModel().to(device)
    load_weights(args.weights, model)
    enhancer = SAMEnhancer(args.sam_weights, device) if args.sam_weights else None
    results = {
        task: validate(
            model,
            make_loader(args, task, partition=args.split),
            PerceptionLoss(),
            device,
            enhancer if task == "seg" else None,
        )
        for task in ("det", "seg")
    }
    suffix = "val" if args.split == "validation" else "test"
    for task, result in results.items():
        result.update(partition=args.split, split=getattr(args, task + "_" + suffix + "_split"))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
