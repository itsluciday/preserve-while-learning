"""Alternating partially supervised training with degradation-aware switching."""

import csv
import json
import math
import random
import time

import numpy as np
import torch

from pwl.evaluation import validate
from pwl.runtime import save_state

from .switching import DegradationSwitch
from .teacher import PseudoLabelTeacher


def train_epoch(model, loader, criterion, optimizer, scaler, teacher, device, before_step=None):
    model.train()
    totals = dict(native=0.0, complementary=0.0)
    seen = 0
    for step, (images, native, rgb, task, _) in enumerate(loader):
        if before_step is not None:
            before_step(step)
        images, native = images.to(device), native.to(device)
        targets = {task: native}
        if teacher is not None:
            targets.update(teacher.predict(images, rgb, task))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            loss, parts = criterion(model(images), targets, task, model)
        if not torch.isfinite(loss).all():
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        seen += len(images)
        for name in totals:
            totals[name] += parts[name] * len(images)
        if step % 20 == 0:
            print(
                json.dumps(
                    dict(task=task, batch=step, batches=len(loader), loss=float(loss.detach()))
                ),
                flush=True,
            )
    return {name: value / seen for name, value in totals.items()}


def run_training(model, training, validation, criterion, enhancer, args, initial_state):
    device = torch.device(args.device)
    model.requires_grad_(True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, betas=(0.937, 0.999))
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    controller = DegradationSwitch()
    teacher = PseudoLabelTeacher(model, enhancer)
    active = "seg"
    completed = 0
    origin = int(initial_state.get("epoch", 0))
    if "optimizer" in initial_state:
        optimizer.load_state_dict(initial_state["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device)
    if args.resume:
        if (
            initial_state.get("format") != "pwl-1"
            or initial_state["total_stage2_epochs"] != args.epochs
        ):
            raise ValueError("Resume requires a PWL state and the original stage-two epoch budget")
        controller.load_state_dict(initial_state["switching"])
        teacher.model.load_state_dict(initial_state["teacher"])
        scaler.load_state_dict(initial_state["scaler"])
        active = initial_state["next_task"]
        completed = initial_state["stage2_epoch"]
        origin = initial_state["origin_epoch"]
        random.setstate(initial_state["random_state"])
        np.random.set_state(initial_state["numpy_state"])
        torch.set_rng_state(initial_state["torch_state"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(initial_state["cuda_state"])
    base_lr = args.learning_rate
    for group in optimizer.param_groups:
        group["initial_lr"] = base_lr
    end_epoch = origin + args.epochs
    start = time.monotonic()
    for stage_epoch in range(completed + 1, args.epochs + 1):
        epoch = origin + stage_epoch
        multiplier = (1 + math.cos((epoch - 1) * math.pi / end_epoch)) / 2 * 0.8 + 0.2
        for group in optimizer.param_groups:
            group["lr"] = base_lr * multiplier
        parts = train_epoch(model, training[active], criterion, optimizer, scaler, teacher, device)
        results = {
            task: validate(model, loader, criterion, device, enhancer if task == "seg" else None)
            for task, loader in validation.items()
        }
        switch, decision = controller.update(
            active, {task: r["loss"] for task, r in results.items()}
        )
        row = dict(
            epoch=epoch,
            stage2_epoch=stage_epoch,
            active_task=active,
            learning_rate=optimizer.param_groups[0]["lr"],
            **parts,
            det_loss=results["det"]["loss"],
            seg_loss=results["seg"]["loss"],
            map50=results["det"]["map50"],
            map5095=results["det"]["map5095"],
            miou=results["seg"]["miou"],
            sam_miou=results["seg"]["sam_miou"],
            switch_next=int(switch),
            hours=(time.monotonic() - start) / 3600,
        )
        path = args.output / "metrics.csv"
        exists = path.exists()
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=row.keys())
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        with (args.output / "switches.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(epoch=epoch, **decision)) + "\n")
        if switch:
            active = "seg" if active == "det" else "det"
            teacher.refresh(model)
        state = dict(
            format="pwl-1",
            epoch=epoch,
            origin_epoch=origin,
            stage2_epoch=stage_epoch,
            total_stage2_epochs=args.epochs,
            state_dict=model.state_dict(),
            optimizer=optimizer.state_dict(),
            teacher=teacher.model.state_dict(),
            switching=controller.state_dict(),
            scaler=scaler.state_dict(),
            next_task=active,
            metrics=row,
            random_state=random.getstate(),
            numpy_state=np.random.get_state(),
            torch_state=torch.get_rng_state(),
            cuda_state=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        )
        save_state(args.output / "last.pth", state)
        print("EPOCH_DONE", json.dumps(row), flush=True)
    return state if completed < args.epochs else initial_state
