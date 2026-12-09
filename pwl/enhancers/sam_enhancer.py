"""SAMEnhancer: refine drivable-area pseudo labels and segmentation predictions."""

import cv2
import numpy as np
import torch


class SAMEnhancer:
    def __init__(self, weights, device="cuda", predictor=None):
        self.device = torch.device(device)
        if predictor is None:
            if not weights:
                raise ValueError("Supply MobileSAM weights at runtime to enable SAMEnhancer")
            from mobile_sam import SamPredictor, sam_model_registry

            devices = [self.device.index or 0] if self.device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                model = sam_model_registry["vit_t"](checkpoint=str(weights)).to(self.device).eval()
                model.requires_grad_(False)
            predictor = SamPredictor(model)
        self.predictor = predictor

    @torch.no_grad()
    def refine(self, images, scores, *, pseudo_labels=False):
        """Images are RGB uint8 arrays aligned with the segmentation score maps."""
        confidence, labels = scores.max(1)
        labels = labels.cpu().numpy().astype(np.uint8)
        confident = (confidence > 0.9).cpu().numpy()
        refined = []
        for image, label, trusted in zip(images, labels, confident):
            opened = cv2.morphologyEx(label, cv2.MORPH_OPEN, np.ones((35, 35), np.uint8))
            closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            points = []
            for contour in contours:
                moments = cv2.moments(cv2.convexHull(contour))
                if moments["m00"] == 0:
                    continue
                x, y = int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])
                if pseudo_labels:
                    if y >= label.shape[0] / 2:
                        points.append((x, y))
                else:
                    xmin, xmax = contour[:, :, 0].min(), contour[:, :, 0].max()
                    for point in [(x, y), (int((x + xmin) / 2), y), (int((x + xmax) / 2), y)]:
                        if cv2.pointPolygonTest(contour, point, False) > 0:
                            points.append(point)
            preserved = label.astype(bool) & trusted
            if points:
                image = cv2.resize(image, (label.shape[1], label.shape[0]))
                self.predictor.set_image(image)
                masks, quality, _ = self.predictor.predict(
                    point_coords=np.asarray(points),
                    point_labels=np.ones(len(points)),
                    mask_input=None,
                    multimask_output=True,
                )
                mask = masks[int(np.argmax(quality))].astype(bool)
                if pseudo_labels:
                    mask[trusted] = preserved[trusted]
                else:
                    mask |= preserved
            else:
                mask = preserved if pseudo_labels else label.astype(bool)
            refined.append(mask)
        foreground = torch.as_tensor(np.stack(refined), device=scores.device, dtype=torch.bool)
        return torch.stack((~foreground, foreground), 1).to(scores.dtype)
