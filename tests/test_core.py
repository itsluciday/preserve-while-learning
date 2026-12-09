import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from pwl.data.idd import IDDDataset, collate_samples
from pwl.enhancers.sam_enhancer import SAMEnhancer
from pwl.evaluation import SegmentationMeter, detection_metrics, validate
from pwl.models.perception import PerceptionModel
from pwl.runtime import save_state, seed_everything
from pwl.training.engine import run_training, train_epoch
from pwl.training.losses import PerceptionLoss
from pwl.training.switching import DegradationSwitch
from pwl.training.teacher import PseudoLabelTeacher

torch.set_num_threads(2)


class FakePredictor:
    def set_image(self, image):
        self.shape = image.shape[:2]

    def predict(self, **kwargs):
        self.points = kwargs["point_coords"]
        masks = np.stack([np.zeros(self.shape, dtype=bool), np.ones(self.shape, dtype=bool)])
        return masks, np.array([0.1, 0.9]), None


def make_fixture(root):
    for name in ("images", "xml", "masks"):
        (root / name).mkdir()
    for index in range(2):
        image = np.full((64, 64, 3), 100 + index, np.uint8)
        cv2.imwrite(str(root / "images" / f"{index}.png"), image)
        mask = np.zeros((64, 64), np.uint8)
        mask[32:] = 255
        cv2.imwrite(str(root / "masks" / f"{index}.png"), mask)
        xml = "<annotation><size><width>64</width><height>64</height></size>"
        for category in ("car", "unknown"):
            xml += f"<object><name>{category}</name><bndbox><xmin>12</xmin><ymin>16</ymin><xmax>36</xmax><ymax>48</ymax></bndbox></object>"
        (root / "xml" / f"{index}.xml").write_text(xml + "</annotation>", encoding="utf-8")


class SwitchingTests(unittest.TestCase):
    def test_inactive_task_threshold_and_persistent_history(self):
        controller = DegradationSwitch()
        for _ in range(3):
            self.assertFalse(controller.update("seg", {"det": 1.0, "seg": 1.0})[0])
        switch, _ = controller.update("seg", {"det": 1.09, "seg": 0.5})
        self.assertTrue(switch)
        previous_best = controller.best.copy()
        clone = DegradationSwitch()
        clone.load_state_dict(controller.state_dict())
        self.assertEqual(clone.best, previous_best)
        self.assertEqual(
            clone.update("det", {"det": 0.5, "seg": 1.1}),
            controller.update("det", {"det": 0.5, "seg": 1.1}),
        )

    def test_active_loss_does_not_trigger_switch(self):
        controller = DegradationSwitch()
        for value in (1.0, 1.0, 1.0, 10.0):
            self.assertFalse(controller.update("det", {"det": value, "seg": 1.0})[0])
        old = controller.state_dict()
        with self.assertRaises(ValueError):
            controller.update("det", {"det": 1.0, "seg": float("nan")})
        self.assertEqual(old, controller.state_dict())


class PipelineTests(unittest.TestCase):
    def setUp(self):
        seed_everything(0)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        make_fixture(self.root)
        self.loaders = {
            task: DataLoader(
                IDDDataset(self.root / "images", self.root / label, task, image_size=(64, 64)),
                batch_size=2,
                collate_fn=collate_samples,
            )
            for task, label in [("det", "xml"), ("seg", "masks")]
        }
        self.model = PerceptionModel()
        self.enhancer = SAMEnhancer(None, "cpu", predictor=FakePredictor())
        self.loss = PerceptionLoss()

    def tearDown(self):
        self.temp.cleanup()

    def test_annotations_and_geometry(self):
        image, targets, rgb, _, _ = self.loaders["det"].dataset[0]
        self.assertEqual(tuple(image.shape), (3, 64, 64))
        self.assertEqual(tuple(targets.shape), (1, 6))
        np.testing.assert_allclose(targets[0, 2:].numpy(), [24 / 64, 32 / 64, 24 / 64, 32 / 64])
        self.assertEqual(rgb.dtype, np.uint8)
        target = self.loaders["seg"].dataset[0][1]
        self.assertTrue(torch.all(target.sum(0) == 1))
        self.assertEqual(int(target[1].sum()), 32 * 64)

    def test_sam_fallback_and_prompts(self):
        scores = torch.zeros(1, 2, 64, 64)
        scores[:, 0] = 0.8
        scores[:, 1, 10, 10] = 0.85
        image = np.zeros((64, 64, 3), np.uint8)
        native = self.enhancer.refine([image], scores)
        pseudo = self.enhancer.refine([image], scores, pseudo_labels=True)
        self.assertEqual(float(native[0, 1, 10, 10]), 1.0)
        self.assertEqual(float(pseudo[0, 1, 10, 10]), 0.0)
        scores[:, 1, 24:] = 0.95
        refined = self.enhancer.refine([image], scores, pseudo_labels=True)
        self.assertGreater(len(self.enhancer.predictor.points), 0)
        self.assertTrue(torch.all(refined.sum(1) == 1))

    def test_both_tasks_update_student_and_keep_teacher_frozen(self):
        teacher = PseudoLabelTeacher(self.model, self.enhancer)
        before = copy.deepcopy(teacher.model.state_dict())
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        for task in ("det", "seg"):
            parts = train_epoch(
                self.model,
                self.loaders[task],
                self.loss,
                optimizer,
                scaler,
                teacher,
                torch.device("cpu"),
            )
            self.assertTrue(all(np.isfinite(v) for v in parts.values()))
            self.assertGreater(parts["native"], 0.0)
            self.assertGreater(parts["complementary"], 0.0)
        for key, value in teacher.model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        self.assertFalse(
            torch.equal(
                self.model.model[0].conv.conv.weight, teacher.model.model[0].conv.conv.weight
            )
        )
        for task, loader in self.loaders.items():
            result = validate(
                self.model,
                loader,
                self.loss,
                torch.device("cpu"),
                self.enhancer if task == "seg" else None,
            )
            self.assertTrue(all(np.isfinite(v) for v in result.values()))
            self.assertEqual(result["samples"], 2)

    def test_epoch_boundary_resume_restores_run(self):
        output = self.root / "first"
        output.mkdir()
        args = SimpleNamespace(
            device="cpu", learning_rate=1e-4, resume=None, epochs=2, output=output
        )

        def interrupt_after_save(path, state):
            save_state(path, state)
            raise InterruptedError("Simulated stop after a complete epoch")

        with patch("pwl.training.engine.save_state", side_effect=interrupt_after_save):
            with self.assertRaises(InterruptedError):
                run_training(
                    self.model,
                    self.loaders,
                    self.loaders,
                    self.loss,
                    self.enhancer,
                    args,
                    {"epoch": 240},
                )
        state = torch.load(output / "last.pth", map_location="cpu", weights_only=False)
        state["optimizer"]["param_groups"][0]["initial_lr"] = 0.001
        state["optimizer"]["param_groups"][0]["lr"] = 0.001
        args.resume = output / "last.pth"
        args.output = self.root / "resumed"
        args.output.mkdir()
        self.model.load_state_dict(state["state_dict"])
        final = run_training(
            self.model, self.loaders, self.loaders, self.loss, self.enhancer, args, state
        )
        self.assertEqual(final["epoch"], 242)
        self.assertEqual(final["stage2_epoch"], 2)
        self.assertEqual(final["optimizer"]["param_groups"][0]["initial_lr"], 1e-4)
        self.assertLessEqual(final["metrics"]["learning_rate"], 1e-4)
        self.assertEqual(len(final["switching"]["history"]["seg"]), 2)


class MetricTests(unittest.TestCase):
    def test_perfect_and_empty_detections(self):
        perfect = detection_metrics(
            [(np.ones((1, 10), dtype=bool), np.array([0.9]), np.array([1]))], [1]
        )
        self.assertGreater(perfect["map50"], 0.99)
        empty = detection_metrics(
            [(np.zeros((0, 10), dtype=bool), np.array([]), np.array([]))], [1]
        )
        self.assertEqual(empty["map50"], 0.0)

    def test_absent_segmentation_class(self):
        meter = SegmentationMeter()
        background = np.zeros((3, 3), np.int64)
        meter.update(background, background)
        self.assertEqual(meter.results()["miou"], 1.0)


if __name__ == "__main__":
    unittest.main()
