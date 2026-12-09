"""Runtime-only paths, data loading and portable model state handling."""

import random
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from pwl.data.idd import IDDDataset, collate_samples, seed_worker


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_weights(path, model):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload.get("model_state_dict", payload))
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    return payload


def add_data_arguments(parser):
    for name in ("det-images", "det-labels", "seg-images", "seg-masks"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--det-val-split", default="eval")
    parser.add_argument("--seg-val-split", default="eval")
    parser.add_argument("--det-test-split", default="test")
    parser.add_argument("--seg-test-split", default="test")
    parser.add_argument("--train-split", default="train")
    parser.add_argument(
        "--image-size", type=int, nargs=2, default=(640, 640), metavar=("HEIGHT", "WIDTH")
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")


def split_directory(root, split):
    if Path(split).is_absolute() or ".." in Path(split).parts:
        raise ValueError("Split must be a relative subdirectory")
    directory = (root / split).resolve()
    if directory == root.resolve():
        raise ValueError("Split must name a subdirectory, not the data root")
    return directory


def check_data_splits(args):
    """Reject aliased partitions and overlapping IDD image identifiers."""
    for task in ("det", "seg"):
        root = args.det_images if task == "det" else args.seg_images
        names = {
            "train": args.train_split,
            "validation": getattr(args, task + "_val_split"),
            "test": getattr(args, task + "_test_split"),
        }
        directories = {key: split_directory(root, value) for key, value in names.items()}
        for left, right in combinations(directories, 2):
            a, b = directories[left], directories[right]
            if a == b or a in b.parents or b in a.parents:
                raise ValueError(f"{task}: {left} and {right} must use separate directories")
        identifiers = {}
        resolved = {}
        for key, directory in directories.items():
            paths = [
                p
                for p in directory.rglob("*")
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
            ]
            identifiers[key] = {p.relative_to(directory).with_suffix("").as_posix() for p in paths}
            resolved[key] = {p.resolve() for p in paths}
        for left, right in combinations(directories, 2):
            if identifiers[left] & identifiers[right] or resolved[left] & resolved[right]:
                raise ValueError(
                    f"{task}: {left} and {right} contain overlapping image identifiers"
                )


def make_loader(args, task, training=False, *, shuffle=None, partition="validation"):
    if partition not in ("validation", "test"):
        raise ValueError("Evaluation partition must be validation or test")
    suffix = "val" if partition == "validation" else "test"
    split = args.train_split if training else getattr(args, task + "_" + suffix + "_split")
    images = args.det_images if task == "det" else args.seg_images
    labels = args.det_labels if task == "det" else args.seg_masks
    dataset = IDDDataset(
        split_directory(images, split),
        split_directory(labels, split),
        task,
        args.image_size,
        training,
    )
    options = dict(
        num_workers=args.workers,
        pin_memory=str(args.device).startswith("cuda"),
        collate_fn=collate_samples,
    )
    if args.workers:
        options.update(
            multiprocessing_context="spawn", persistent_workers=True, worker_init_fn=seed_worker
        )
    return DataLoader(
        dataset,
        batch_size=args.batch_size if training else 1,
        shuffle=training if shuffle is None else shuffle,
        **options,
    )


def save_state(path, state):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)
