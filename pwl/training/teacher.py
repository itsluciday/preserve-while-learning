"""Frozen switch-time teacher and complementary pseudo-label generation."""

import copy

import torch

from pwl.detection import suppress
from pwl.geometry import xyxy2xywh


class PseudoLabelTeacher:
    def __init__(self, student, enhancer):
        self.enhancer = enhancer
        self.refresh(student)

    def refresh(self, student):
        self.model = copy.deepcopy(student).eval().requires_grad_(False)

    @torch.no_grad()
    def predict(self, images, rgb_images, active_task):
        detections, segmentation = self.model(images)
        if active_task == "det":
            return {"seg": self.enhancer.refine(rgb_images, segmentation, pseudo_labels=True)}
        targets = []
        height, width = images.shape[-2:]
        for index, boxes in enumerate(suppress(detections[0], confidence=0.25, iou=0.45)):
            target = images.new_zeros((len(boxes), 6))
            target[:, 0] = index
            target[:, 1] = boxes[:, 5]
            target[:, 2:] = xyxy2xywh(boxes[:, :4]) / images.new_tensor(
                [width, height, width, height]
            )
            targets.append(target)
        return {"det": torch.cat(targets, 0)}
