"""Research-compatible native and complementary detection/segmentation losses."""

import torch
from torch import nn

from pwl.geometry import bbox_iou

from .targets import build_targets


class PerceptionLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, predictions, targets, active_task, model):
        detection, segmentation = predictions
        device = segmentation.device
        box = torch.zeros(1, device=device)
        classification = torch.zeros(1, device=device)
        objectness = torch.zeros(1, device=device)
        segmentation_loss = torch.zeros(1, device=device)
        if "det" in targets:
            classes, boxes, indices, anchors = build_targets(detection, targets["det"], model)
            balance = [4.0, 1.0, 0.4]
            for level, prediction in enumerate(detection):
                batch, anchor, row, col = indices[level]
                objects = torch.zeros_like(prediction[..., 0])
                if len(batch):
                    selected = prediction[batch, anchor, row, col]
                    xy = selected[:, :2].sigmoid() * 2 - 0.5
                    wh = (selected[:, 2:4].sigmoid() * 2).square() * anchors[level]
                    overlap = bbox_iou(
                        torch.cat((xy, wh), 1).T, boxes[level], x1y1x2y2=False, CIoU=True
                    )
                    box += (1 - overlap).mean()
                    objects[batch, anchor, row, col] = overlap.detach().clamp(0).to(objects.dtype)
                    labels = torch.zeros_like(selected[:, 5:])
                    labels[torch.arange(len(batch), device=device), classes[level]] = 1
                    classification += self.bce(selected[:, 5:], labels)
                objectness += self.bce(prediction[..., 4], objects) * balance[level]
                # Preserve the original per-level scaling for numerical compatibility.
                classification *= 0.5
                box *= 0.05
                if active_task == "seg":
                    classification *= 0.1
                    objectness *= 0.01
        if "seg" in targets:
            # The released model retains the original sigmoid output/BCEWithLogits pairing.
            segmentation_loss = self.bce(segmentation.reshape(-1), targets["seg"].reshape(-1)) * 0.2
            if active_task == "det":
                segmentation_loss *= 0.1
        det_loss = box + classification + objectness
        total = det_loss + segmentation_loss
        native, complementary = (
            (det_loss, segmentation_loss) if active_task == "det" else (segmentation_loss, det_loss)
        )
        return total, dict(
            native=float(native.detach()), complementary=float(complementary.detach())
        )
