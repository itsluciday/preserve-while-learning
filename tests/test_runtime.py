import argparse
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from test_core import make_fixture

from pwl.evaluate import main as evaluate
from pwl.models.perception import PerceptionModel
from pwl.pretrain import main as pretrain
from pwl.runtime import add_data_arguments, check_data_splits, make_loader
from pwl.train import main as train


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for split in ("train", "eval", "test"):
            fixture = self.root / split
            fixture.mkdir()
            make_fixture(fixture)
            for folder in ("images", "xml", "masks"):
                destination = self.root / folder / split
                destination.parent.mkdir(exist_ok=True)
                shutil.move(str(fixture / folder), destination)
                for path in destination.iterdir():
                    path.rename(path.with_name(split + "_" + path.name))
        self.cli = [
            "--det-images",
            str(self.root / "images"),
            "--det-labels",
            str(self.root / "xml"),
            "--seg-images",
            str(self.root / "images"),
            "--seg-masks",
            str(self.root / "masks"),
            "--image-size",
            "64",
            "64",
            "--device",
            "cpu",
            "--workers",
            "0",
        ]
        parser = argparse.ArgumentParser()
        add_data_arguments(parser)
        self.args = parser.parse_args(self.cli)
        self.weights = self.root / "initial.pth"
        torch.save({"epoch": 240, "state_dict": PerceptionModel().state_dict()}, self.weights)

    def tearDown(self):
        self.temp.cleanup()

    def test_distinct_partitions_and_missing_test_does_not_fall_back(self):
        check_data_splits(self.args)
        for task in ("det", "seg"):
            validation = make_loader(self.args, task)
            test = make_loader(self.args, task, partition="test")
            self.assertTrue(all(p.parent.name == "eval" for p, _ in validation.dataset.records))
            self.assertTrue(all(p.parent.name == "test" for p, _ in test.dataset.records))
        (self.root / "images/test").rename(self.root / "images/unavailable")
        with self.assertRaises(ValueError):
            make_loader(self.args, "det", partition="test")

    def test_aliases_and_duplicate_image_identifiers_are_rejected(self):
        self.args.det_test_split = "./eval"
        with self.assertRaisesRegex(ValueError, "separate directories"):
            check_data_splits(self.args)
        self.args.det_test_split = "test"
        source = next((self.root / "images/eval").glob("*.png"))
        shutil.copyfile(source, self.root / "images/test" / source.name)
        with self.assertRaisesRegex(ValueError, "overlapping image identifiers"):
            check_data_splits(self.args)

    def test_evaluation_defaults_to_test_and_labels_results(self):
        for extra, expected in (([], "test"), (["--split", "validation"], "eval")):
            output = io.StringIO()
            with patch("pwl.evaluate.validate", return_value={"samples": 2}) as validation:
                with contextlib.redirect_stdout(output):
                    evaluate(self.cli + ["--weights", str(self.weights)] + extra)
            result = json.loads(output.getvalue())
            for task in ("det", "seg"):
                self.assertEqual(result[task]["split"], expected)
                self.assertEqual(result[task]["partition"], "test" if not extra else "validation")
            for call in validation.call_args_list:
                self.assertTrue(
                    all(p.parent.name == expected for p, _ in call.args[1].dataset.records)
                )

    def test_training_cli_defaults_and_validation_routing(self):
        with patch("pwl.pretrain.run_pretraining") as first:
            pretrain(self.cli + ["--output", str(self.root / "stage1")])
        self.assertEqual(first.call_args.args[4].learning_rate, 1e-4)
        sam = self.root / "sam.pth"
        sam.touch()
        with patch("pwl.train.SAMEnhancer"), patch("pwl.train.run_training") as second:
            train(
                self.cli
                + [
                    "--output",
                    str(self.root / "stage2"),
                    "--initial-weights",
                    str(self.weights),
                    "--sam-weights",
                    str(sam),
                ]
            )
        self.assertEqual(second.call_args.args[5].learning_rate, 1e-4)
        for call in (first.call_args, second.call_args):
            for loader in call.args[1].values():
                self.assertTrue(all(p.parent.name == "train" for p, _ in loader.dataset.records))
            for loader in call.args[2].values():
                self.assertTrue(all(p.parent.name == "eval" for p, _ in loader.dataset.records))


if __name__ == "__main__":
    unittest.main()
