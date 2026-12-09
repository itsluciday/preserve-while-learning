import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from test_core import FakePredictor, make_fixture
from torch.utils.data import DataLoader

from pwl.data.idd import IDDDataset, collate_samples
from pwl.enhancers.sam_enhancer import SAMEnhancer
from pwl.models.perception import PerceptionModel
from pwl.runtime import load_weights, save_state, seed_everything
from pwl.training.engine import run_training, train_epoch
from pwl.training.losses import PerceptionLoss
from pwl.training.pretraining import (
    epoch_learning_rate,
    freeze_inactive_parameters,
    initialize_anchors,
    native_task,
    run_pretraining,
    warmup_learning_rate,
)

torch.set_num_threads(2)


class PretrainingTests(unittest.TestCase):
    def setUp(self):
        seed_everything(0)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        make_fixture(self.root)
        self.model = PerceptionModel()
        self.loss = PerceptionLoss()
        self.loaders = {
            task: DataLoader(
                IDDDataset(self.root / "images", self.root / label, task, image_size=(64, 64)),
                batch_size=2,
                collate_fn=collate_samples,
            )
            for task, label in [("det", "xml"), ("seg", "masks")]
        }

    def tearDown(self):
        self.temp.cleanup()

    def test_historical_task_order_and_learning_rate(self):
        self.assertEqual([native_task(i) for i in range(1, 9)], ["seg", "seg", "det", "det"] * 2)
        self.assertEqual(sum(native_task(i) == "det" for i in range(1, 241)), 120)
        self.assertAlmostEqual(epoch_learning_rate(141, 0.001), 0.0007368080573302675)
        self.assertAlmostEqual(epoch_learning_rate(241, 0.001), 0.0008571150438746158)
        self.assertGreater(epoch_learning_rate(142, 0.001), epoch_learning_rate(141, 0.001))
        self.assertEqual(warmup_learning_rate(1, 0, 234, 492, 0.001), 0)
        self.assertIsNotNone(warmup_learning_rate(6, 0, 234, 492, 0.001))
        self.assertIsNone(warmup_learning_rate(7, 0, 492, 492, 0.001))

    def test_native_training_updates_only_expected_parameters(self):
        initialize_anchors(self.model)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        for task, frozen_layer, active_layer in [("seg", 24, 33), ("det", 33, 24)]:
            freeze_inactive_parameters(self.model, task)
            before = {name: value.detach().clone() for name, value in self.model.named_parameters()}
            parts = train_epoch(
                self.model,
                self.loaders[task],
                self.loss,
                optimizer,
                scaler,
                None,
                torch.device("cpu"),
            )
            self.assertEqual(parts["complementary"], 0)
            self.assertGreater(parts["native"], 0)
            changed = set()
            for name, value in self.model.named_parameters():
                if not torch.equal(before[name], value):
                    changed.add(int(name.split(".")[1]))
            self.assertIn(active_layer, changed)
            self.assertIn(0, changed)
            self.assertNotIn(frozen_layer, changed)
            self.assertNotIn(25, changed)

    def test_resume_and_second_stage_handoff(self):
        args = SimpleNamespace(device="cpu", learning_rate=1e-4, resume=None, epochs=4)
        initial_weights = copy.deepcopy(self.model.state_dict())
        args.output = self.root / "interrupted"
        args.output.mkdir()

        def stop_after_two(path, state):
            save_state(path, state)
            if state["epoch"] == 2:
                raise InterruptedError("Simulate a first-stage interruption")

        with patch("pwl.training.pretraining.save_state", side_effect=stop_after_two):
            with self.assertRaises(InterruptedError):
                run_pretraining(self.model, self.loaders, self.loaders, self.loss, args)
        args.resume = args.output / "last.pth"
        model = PerceptionModel()
        initial = load_weights(args.resume, model)
        initial["optimizer"]["param_groups"][0]["initial_lr"] = 0.001
        initial["optimizer"]["param_groups"][0]["lr"] = 0.001
        args.output = self.root / "resumed"
        args.output.mkdir()
        resumed = run_pretraining(model, self.loaders, self.loaders, self.loss, args, initial)
        resumed_weights = copy.deepcopy(model.state_dict())
        seed_everything(0)
        continuous_model = PerceptionModel()
        continuous_model.load_state_dict(initial_weights)
        args.resume = None
        args.output = self.root / "continuous"
        args.output.mkdir()
        continuous = run_pretraining(continuous_model, self.loaders, self.loaders, self.loss, args)
        for key, value in continuous["state_dict"].items():
            torch.testing.assert_close(value, resumed_weights[key], rtol=0, atol=0)
        self.assertEqual(resumed["epoch"], 4)
        self.assertEqual(resumed["optimizer"]["param_groups"][0]["initial_lr"], 1e-4)
        self.assertEqual(resumed["metrics"]["complementary"], 0)
        self.assertNotIn("teacher", resumed)

        first_stage = args.output / "last.pth"
        second_model = PerceptionModel()
        handoff = load_weights(first_stage, second_model)
        handoff["optimizer"]["param_groups"][0]["initial_lr"] = 0.001
        handoff["optimizer"]["param_groups"][0]["lr"] = 0.001
        for key, value in handoff["state_dict"].items():
            torch.testing.assert_close(second_model.state_dict()[key], value, rtol=0, atol=0)
        previous_steps = max(float(s["step"]) for s in handoff["optimizer"]["state"].values())
        args.output = self.root / "stage2"
        args.output.mkdir()
        args.epochs = 1
        # Also cover the in-process transition from frozen pretraining parameters.
        freeze_inactive_parameters(second_model, "seg")
        enhancer = SAMEnhancer(None, "cpu", predictor=FakePredictor())
        final = run_training(
            second_model, self.loaders, self.loaders, self.loss, enhancer, args, handoff
        )
        self.assertEqual(final["origin_epoch"], 4)
        self.assertEqual(final["epoch"], 5)
        self.assertEqual(final["optimizer"]["param_groups"][0]["initial_lr"], 1e-4)
        self.assertLessEqual(final["metrics"]["learning_rate"], 1e-4)
        self.assertTrue(all(p.requires_grad for p in second_model.parameters()))
        self.assertGreater(final["metrics"]["complementary"], 0)
        self.assertTrue(np.isfinite(final["metrics"]["native"]))
        self.assertGreater(
            max(float(s["step"]) for s in final["optimizer"]["state"].values()), previous_steps
        )


if __name__ == "__main__":
    unittest.main()
