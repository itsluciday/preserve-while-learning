"""Class-aware nonmaximum suppression for the shared detection head."""

import torch
from torchvision.ops import nms

from .geometry import xywh2xyxy


def suppress(predictions, confidence=0.001, iou=0.6, max_detections=300):
    results = []
    for prediction in predictions:
        candidates = prediction[prediction[:, 4] > confidence].clone()
        candidates[:, 5:] *= candidates[:, 4:5]
        image, category = (candidates[:, 5:] > confidence).nonzero(as_tuple=True)
        boxes = xywh2xyxy(candidates[image, :4])
        scores = candidates[image, category + 5]
        order = scores.argsort(descending=True)[:30000]
        boxes, scores, category = boxes[order], scores[order], category[order]
        offsets = category.to(boxes.dtype).unsqueeze(1) * 4096
        keep = nms(boxes + offsets, scores, iou)[:max_detections]
        results.append(
            torch.cat((boxes[keep], scores[keep, None], category[keep, None].to(boxes.dtype)), 1)
        )
    return results
