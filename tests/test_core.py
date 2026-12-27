import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_NAMES = (
    "metrics.json",
    "confusion_matrices.png",
    "example_errors.png",
    "model.npz",
    "test_scores.npz",
    "diagnostics.png",
)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def run_training(work_dir, output_dir, *options):
    return subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "train.py"),
            "--offline",
            "--output-dir",
            str(output_dir),
            *options,
        ],
        cwd=work_dir,
        env={**os.environ, "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=240,
    )


def read_outputs(output_dir):
    for name in OUTPUT_NAMES:
        path = output_dir / name
        if not path.is_file():
            raise AssertionError(f"Missing output artifact: {path}")
        if path.suffix == ".png":
            with path.open("rb") as handle:
                if handle.read(len(PNG_SIGNATURE)) != PNG_SIGNATURE:
                    raise AssertionError(f"Invalid PNG signature: {path}")

    with ZipFile(output_dir / "model.npz") as archive:
        if not archive.namelist() or archive.testzip() is not None:
            raise AssertionError("The saved model NPZ is empty or corrupt.")

    with (output_dir / "metrics.json").open(encoding="utf-8") as handle:
        metrics = json.load(handle)
    if not isinstance(metrics, dict):
        raise AssertionError("The metrics file must contain a JSON object.")
    with np.load(output_dir / "test_scores.npz", allow_pickle=False) as scores:
        if scores["labels"].shape != (624,) or set(scores["labels"]) != {0, 1}:
            raise AssertionError("Expected 624 valid official test labels.")
        for key in ("logistic", "cnn"):
            values = scores[key]
            if values.shape != (624,) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
                raise AssertionError(f"Invalid test scores for {key}.")
    return metrics


class TrainingCLITests(unittest.TestCase):
    def test_offline_smoke_writes_complete_outputs_from_another_directory(self):
        with tempfile.TemporaryDirectory(prefix="pneumoniamnist-smoke-") as temporary:
            work_dir = Path(temporary)
            output_dir = work_dir / "smoke results"
            completed = run_training(work_dir, output_dir, "--smoke")
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            metrics = read_outputs(output_dir)
            self.assertTrue(metrics["smoke"])
            self.assertEqual(metrics["model_revision"], "smoke-seed-42-v1")
            self.assertTrue(metrics["native_threadpools"])
            self.assertTrue(all(0 < pool["num_threads"] <= 2 for pool in metrics["native_threadpools"]))
            self.assertIn("Smoke run with 128 training images", completed.stdout)
            previous_outputs = {
                name: (output_dir / name).read_bytes() for name in OUTPUT_NAMES
            }
            previous_runs = set(output_dir.rglob("metrics.json"))

            completed = run_training(work_dir, output_dir, "--smoke")
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            new_runs = set(output_dir.rglob("metrics.json")) - previous_runs
            self.assertEqual(len(new_runs), 1)
            read_outputs(new_runs.pop().parent)
            for name, original in previous_outputs.items():
                self.assertEqual((output_dir / name).read_bytes(), original)

    def test_offline_missing_dataset_fails_without_publishing(self):
        self.assert_dataset_error(None, r"missing|not found|does not exist|no such file")

    def test_offline_corrupt_dataset_fails_without_publishing(self):
        self.assert_dataset_error(b"this is not an NPZ", r"checksum|hash|invalid|corrupt|integrity|does not match")

    def assert_dataset_error(self, content, expected_message):
        with tempfile.TemporaryDirectory(prefix="pneumoniamnist-data-") as temporary:
            work_dir = Path(temporary)
            dataset = work_dir / "input" / "external file.npz"
            dataset.parent.mkdir()
            if content is not None:
                dataset.write_bytes(content)
            output_dir = work_dir / "failed run"
            completed = run_training(work_dir, output_dir, "--smoke", "--data", str(dataset))
            transcript = completed.stdout + completed.stderr
            self.assertNotEqual(completed.returncode, 0, transcript)
            self.assertRegex(transcript, re.compile(expected_message, re.IGNORECASE))
            for name in OUTPUT_NAMES:
                self.assertFalse((output_dir / name).exists())
            if content is None:
                self.assertFalse(dataset.exists())
            else:
                self.assertEqual(dataset.read_bytes(), content)


if __name__ == "__main__":
    unittest.main()
