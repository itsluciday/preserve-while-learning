"""Native-task validation losses, detection AP and per-image/global segmentation IoU."""

import numpy as np
import torch

from pwl.detection import suppress
from pwl.geometry import box_iou, xywh2xyxy


def average_precision(recall, precision):
    recall = np.concatenate(([0.0], recall, [recall[-1] + 0.001]))
    precision = np.concatenate(([1.0], precision, [0.0]))
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    points = np.linspace(0, 1, 101)
    return float(np.trapz(np.interp(points, recall, precision), points))


def detection_metrics(records, target_classes):
    classes = np.unique(target_classes)
    if not len(classes) or not records:
        return dict(map50=0.0, map5095=0.0)
    correct = np.concatenate([r[0] for r in records])
    confidence = np.concatenate([r[1] for r in records])
    predicted = np.concatenate([r[2] for r in records])
    order = np.argsort(-confidence)
    correct, predicted = correct[order], predicted[order]
    values = np.zeros((len(classes), 10))
    for index, category in enumerate(classes):
        matched = correct[predicted == category]
        if not len(matched):
            continue
        tp = matched.cumsum(0)
        fp = (1 - matched).cumsum(0)
        recall = tp / np.count_nonzero(np.asarray(target_classes) == category)
        precision = tp / (tp + fp)
        for threshold in range(10):
            values[index, threshold] = average_precision(
                recall[:, threshold], precision[:, threshold]
            )
    return dict(map50=float(values[:, 0].mean()), map5095=float(values.mean()))


class SegmentationMeter:
    def __init__(self):
        self.matrix = np.zeros((2, 2), dtype=np.float64)
        self.image_ious = []

    def update(self, predicted, target):
        matrix = np.bincount((target * 2 + predicted).reshape(-1), minlength=4).reshape(2, 2)
        self.matrix += matrix
        self.image_ious.append(self.iou(matrix))

    @staticmethod
    def iou(matrix):
        union = matrix.sum(0) + matrix.sum(1) - matrix.diagonal()
        valid = union > 0
        return float((matrix.diagonal()[valid] / union[valid]).mean()) if valid.any() else 0.0

    def results(self):
        return dict(miou=float(np.mean(self.image_ious)), miou_global=self.iou(self.matrix))


@torch.no_grad()
def validate(model, loader, criterion, device, enhancer=None):
    model.eval()
    losses, samples, records, target_classes = 0.0, 0, [], []
    raw_meter, sam_meter = SegmentationMeter(), SegmentationMeter()
    for images, targets, rgb, task, crops in loader:
        images, targets = images.to(device), targets.to(device)
        detection, segmentation = model(images)
        loss, _ = criterion((detection[1], segmentation), {task: targets}, task, model)
        losses += float(loss) * len(images)
        samples += len(images)
        if task == "seg":
            predicted = segmentation.argmax(1).cpu().numpy()
            truth = targets.argmax(1).cpu().numpy()
            refined = (
                enhancer.refine(rgb, segmentation).argmax(1).cpu().numpy() if enhancer else None
            )
            for i, (top, left, bottom, right) in enumerate(crops):
                h, w = predicted[i].shape
                region = np.s_[top : h - bottom, left : w - right]
                raw_meter.update(predicted[i][region], truth[i][region])
                if refined is not None:
                    sam_meter.update(refined[i][region], truth[i][region])
        else:
            height, width = images.shape[-2:]
            for i, predicted in enumerate(suppress(detection[0])):
                truth = targets[targets[:, 0] == i, 1:]
                target_classes.extend(truth[:, 0].cpu().tolist())
                boxes = xywh2xyxy(truth[:, 1:]) * images.new_tensor([width, height, width, height])
                correct = torch.zeros((len(predicted), 10), dtype=torch.bool, device=device)
                if len(predicted) and len(boxes):
                    overlap = box_iou(predicted[:, :4], boxes)
                    for j, threshold in enumerate(torch.linspace(0.5, 0.95, 10, device=device)):
                        used = set()
                        for k, row in enumerate(predicted):
                            candidates = torch.where(
                                (truth[:, 0] == row[5]) & (overlap[k] >= threshold)
                            )[0].tolist()
                            candidates = [v for v in candidates if v not in used]
                            if candidates:
                                match = max(candidates, key=lambda v: float(overlap[k, v]))
                                correct[k, j] = True
                                used.add(match)
                records.append(
                    (
                        correct.cpu().numpy(),
                        predicted[:, 4].cpu().numpy(),
                        predicted[:, 5].cpu().numpy(),
                    )
                )
    if not samples:
        raise ValueError("Validation dataset is empty")
    result = dict(loss=losses / samples, samples=samples)
    if loader.dataset.task == "det":
        result.update(detection_metrics(records, target_classes))
    else:
        result.update(raw_meter.results())
        if enhancer:
            result.update({f"sam_{k}": v for k, v in sam_meter.results().items()})
    return result
