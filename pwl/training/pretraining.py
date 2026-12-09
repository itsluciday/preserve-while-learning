"""Native-label pretraining reconstructed from the epoch-240 run."""

import csv
import json
import math
import random
import time

import numpy as np
import torch

from pwl.evaluation import validate
from pwl.runtime import save_state

from .engine import train_epoch

# Autoanchor output retained from the original IDD training run, in pixels.
IDD_ANCHORS = (
    (3.1899600029, 9.4469738007, 5.5986704826, 17.3523654938, 7.3273515701, 33.0584678650),
    (13.6387424469, 28.9804801941, 13.9048213959, 66.5657653809, 27.6558952332, 58.8638839722),
    (33.3009605408, 122.9135360718, 73.5139694214, 185.9766998291, 154.2345581055, 316.3919067383),
)


def initialize_anchors(model):
    detector = model.model[model.detector_index]
    pixels = detector.anchors.new_tensor(IDD_ANCHORS).reshape(3, 3, 2)
    detector.anchor_grid.copy_(pixels.reshape_as(detector.anchor_grid))
    detector.anchors.copy_(pixels / detector.stride.to(pixels.device).view(-1, 1, 1))


def native_task(epoch):
    return "seg" if ((epoch - 1) // 2) % 2 == 0 else "det"


def freeze_inactive_parameters(model, task):
    # These historical ranges deliberately retain the original layer-25 freeze.
    frozen = range(19, 27) if task == "seg" else range(27, 36)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(int(name.split(".")[1]) not in frozen)


def cosine_multiplier(index):
    return (1 + math.cos(index * math.pi / 360)) / 2 * 0.8 + 0.2


def epoch_learning_rate(epoch, base_lr):
    # The historical restart loaded Adam at 140 but did not restore LambdaLR.
    index = epoch - 1 if epoch <= 141 else epoch - 141
    return base_lr * cosine_multiplier(index)


def warmup_learning_rate(epoch, step, batches, detection_batches, base_lr):
    iteration = step + batches * (epoch - 1)
    warmup_steps = max(round(3.0 * detection_batches), 1000)
    if iteration < warmup_steps:
        return base_lr * cosine_multiplier(epoch) * iteration / warmup_steps
    return None


def run_pretraining(model, training, validation, criterion, args, initial_state=None):
    device = torch.device(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, betas=(0.937, 0.999))
    optimizer.param_groups[0]["initial_lr"] = args.learning_rate
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    completed = 0
    if args.resume:
        if (
            initial_state.get("format") != "pwl-stage1-1"
            or initial_state["total_stage1_epochs"] != args.epochs
        ):
            raise ValueError(
                "Resume requires a first-stage PWL state and its original epoch budget"
            )
        optimizer.load_state_dict(initial_state["optimizer"])
        scaler.load_state_dict(initial_state["scaler"])
        completed = initial_state["epoch"]
        random.setstate(initial_state["random_state"])
        np.random.set_state(initial_state["numpy_state"])
        torch.set_rng_state(initial_state["torch_state"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(initial_state["cuda_state"])
    else:
        initialize_anchors(model)
    base_lr = args.learning_rate
    for group in optimizer.param_groups:
        group["initial_lr"] = base_lr
    start = time.monotonic()
    for epoch in range(completed + 1, args.epochs + 1):
        active = native_task(epoch)
        freeze_inactive_parameters(model, active)
        if epoch == 141:
            scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
        optimizer.param_groups[0]["lr"] = epoch_learning_rate(epoch, base_lr)

        def before_step(step):
            lr = warmup_learning_rate(
                epoch, step, len(training[active]), len(training["det"]), base_lr
            )
            if lr is not None:
                optimizer.param_groups[0]["lr"] = lr

        parts = train_epoch(
            model, training[active], criterion, optimizer, scaler, None, device, before_step
        )
        results = {
            task: validate(model, loader, criterion, device) for task, loader in validation.items()
        }
        row = dict(
            epoch=epoch,
            active_task=active,
            **parts,
            learning_rate=optimizer.param_groups[0]["lr"],
            det_loss=results["det"]["loss"],
            seg_loss=results["seg"]["loss"],
            map50=results["det"]["map50"],
            map5095=results["det"]["map5095"],
            miou=results["seg"]["miou"],
            hours=(time.monotonic() - start) / 3600,
        )
        path = args.output / "metrics.csv"
        exists = path.exists()
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=row.keys())
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        scheduler_index = epoch if epoch <= 140 else epoch - 140
        optimizer.param_groups[0]["lr"] = base_lr * cosine_multiplier(scheduler_index)
        state = dict(
            format="pwl-stage1-1",
            epoch=epoch,
            total_stage1_epochs=args.epochs,
            state_dict=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(),
            metrics=row,
            random_state=random.getstate(),
            numpy_state=np.random.get_state(),
            torch_state=torch.get_rng_state(),
            cuda_state=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        )
        save_state(args.output / "last.pth", state)
        print("EPOCH_DONE", json.dumps(row), flush=True)
    return state if completed < args.epochs else initial_state
