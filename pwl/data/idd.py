"""Native IDD detection and drivable-area annotations supplied at runtime."""

import random
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from pwl.geometry import xywh2xyxy, xyxy2xywh

from .augmentation import augment_hsv, letterbox_for_img, random_perspective

CLASS_IDS = {
    "bicycle": 0,
    "motorcycle": 0,
    "bus": 1,
    "train": 1,
    "car": 1,
    "vehicle fallback": 1,
    "truck": 1,
    "autorickshaw": 1,
    "traffic sign": 2,
    "traffic light": 2,
    "person": 3,
    "rider": 3,
    "animal": 4,
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class IDDDataset(Dataset):
    def __init__(self, images, annotations, task, image_size=(640, 640), training=False):
        if task not in ("det", "seg"):
            raise ValueError(task)
        self.task, self.training = task, training
        self.image_size = tuple(image_size)
        images, annotations = Path(images), Path(annotations)
        if not images.is_dir() or not annotations.is_dir():
            raise ValueError("Supply existing image and annotation directories")
        self.records = []
        for image in sorted(images.rglob("*")):
            if image.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            relative = image.relative_to(images)
            if task == "det":
                label = annotations / relative.with_suffix(".xml")
                if not label.is_file():
                    continue
                root = ET.parse(label).getroot()
                width, height = (
                    float(root.findtext("size/width")),
                    float(root.findtext("size/height")),
                )
                targets = []
                for item in root.findall("object"):
                    category = item.findtext("name")
                    if category not in CLASS_IDS:
                        continue
                    box = [
                        float(item.findtext("bndbox/" + key))
                        for key in ("xmin", "ymin", "xmax", "ymax")
                    ]
                    box = np.asarray(box, dtype=np.float32)
                    box[[0, 2]] = box[[0, 2]].clip(0, width)
                    box[[1, 3]] = box[[1, 3]].clip(0, height)
                    if box[2] <= box[0] or box[3] <= box[1]:
                        continue
                    normalized = xyxy2xywh(box[None])[0] / [width, height, width, height]
                    targets.append([CLASS_IDS[category], *normalized])
                self.records.append((image, np.asarray(targets, dtype=np.float32).reshape(-1, 5)))
            else:
                mask = annotations / relative.with_name(
                    relative.name.replace("_leftImg8bit", "")
                ).with_suffix(".png")
                if not mask.is_file():
                    raise FileNotFoundError(f"Missing segmentation annotation for {relative}")
                self.records.append((image, mask))
        if not self.records:
            raise ValueError(f"No {task} samples found; check the selected split")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, annotation = self.records[index]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise OSError(f"Cannot decode image {path.name}")
        height, width = image.shape[:2]
        image, ratio, padding = letterbox_for_img(
            image, self.image_size, auto=False, scaleup=self.training
        )
        pad_x, pad_y = padding
        if self.task == "det":
            targets = annotation.copy()
            if len(targets):
                boxes = xywh2xyxy(targets[:, 1:]) * [width, height, width, height]
                boxes = boxes * [ratio[0], ratio[1], ratio[0], ratio[1]] + [
                    pad_x,
                    pad_y,
                    pad_x,
                    pad_y,
                ]
                targets[:, 1:] = xyxy2xywh(boxes) / [
                    image.shape[1],
                    image.shape[0],
                    image.shape[1],
                    image.shape[0],
                ]
            if self.training:
                augment_hsv(image, 0.015, 0.7, 0.4)
            target = torch.zeros((len(targets), 6))
            if len(targets):
                target[:, 1:] = torch.from_numpy(targets)
        else:
            raw = cv2.imread(str(annotation), cv2.IMREAD_GRAYSCALE)
            if raw is None or raw.shape != (height, width):
                raise ValueError(f"Mask dimensions must match image {path.name}")
            mask = (raw > 1).astype(np.uint8)
            mask = cv2.resize(
                mask,
                (round(width * ratio[0]), round(height * ratio[1])),
                interpolation=cv2.INTER_NEAREST,
            )
            mask = cv2.copyMakeBorder(
                mask,
                round(pad_y - 0.1),
                round(pad_y + 0.1),
                round(pad_x - 0.1),
                round(pad_x + 0.1),
                cv2.BORDER_CONSTANT,
                value=0,
            )
            if self.training:
                (image, mask, _), _ = random_perspective(
                    (image, mask, mask), degrees=10, translate=0.1, scale=0.25, shear=0
                )
                augment_hsv(image, 0.015, 0.7, 0.4)
                if random.random() < 0.5:
                    image, mask = np.fliplr(image), np.fliplr(mask)
            foreground = torch.from_numpy(np.ascontiguousarray(mask > 0))
            target = torch.stack((~foreground, foreground)).float()
        rgb = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255
        crop = (round(pad_y - 0.1), round(pad_x - 0.1), round(pad_y + 0.1), round(pad_x + 0.1))
        return (tensor - MEAN) / STD, target, rgb, self.task, crop


def collate_samples(samples):
    images, targets, rgb, tasks, crops = zip(*samples)
    if len(set(tasks)) != 1:
        raise ValueError("Each batch must contain one native task")
    if tasks[0] == "det":
        for index, target in enumerate(targets):
            target[:, 0] = index
        targets = torch.cat(targets)
    else:
        targets = torch.stack(targets)
    return torch.stack(images), targets, list(rgb), tasks[0], crops


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
    cv2.setNumThreads(0)
