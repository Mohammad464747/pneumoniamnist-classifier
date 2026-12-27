import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data import load_dataset
from models import load_artifact, score_models


class BrowserReferenceTests(unittest.TestCase):
    def test_browser_scores_match_frozen_reference(self):
        torch.set_num_threads(2)
        images, _, _ = load_dataset(ROOT / "data/pneumoniamnist.npz", offline=True, splits=("test",))
        test_images = images["test"]
        model, _ = load_artifact(ROOT / "docs/evidence/model.npz")
        expected = score_models(model, test_images)
        raw = np.rint(test_images * 255).astype(np.uint8)
        script = """
const fs = require('node:fs');
require('./docs/demo/inference.js');
require('./docs/demo/weights.js');
const bytes = fs.readFileSync(0);
const rows = [];
for (let i = 0; i < bytes.length; i += 784) {
  const pixels = Float32Array.from(bytes.subarray(i, i + 784), pixel => pixel / 255);
  rows.push(XRAY_INFERENCE.predict(pixels, XRAY_WEIGHTS));
}
console.log(JSON.stringify(rows));
"""
        output = subprocess.run(["node", "-e", script], cwd=ROOT, input=raw.tobytes(),
                                capture_output=True, check=True, timeout=90)
        rows = json.loads(output.stdout)
        self.assertEqual(len(rows), 624)
        for key, target in zip(("logistic", "cnn"), expected.values()):
            actual = np.asarray([row[key] for row in rows])
            np.testing.assert_allclose(actual, target, atol=1e-6, rtol=0)
            np.testing.assert_array_equal(actual >= 0.5, target >= 0.5)
        self.assertTrue(all(row["threshold"] == 0.5 for row in rows))

    def test_transfer_checksum_with_optimized_python(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            bad_model = root / "model.npz"
            bad_model.write_bytes(b"unexpected artifact")
            result = subprocess.run(
                [sys.executable, "-O", "transfer_study.py", "develop", "--data",
                 "data/pneumoniamnist.npz", "--model", str(bad_model), "--out", str(root / "result")],
                cwd=ROOT, capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 1)
            self.assertIn("Reference model checksum", result.stderr)
            self.assertFalse((root / "result").exists())


def prepare_browser_images(destination):
    images, _, _ = load_dataset(ROOT / "data/pneumoniamnist.npz", offline=True, splits=("test",))
    image = Image.fromarray(np.rint(images["test"][239] * 255).astype(np.uint8))
    image.save(destination / "sample.png")
    medium = image.resize((1400, 1400), Image.Resampling.BICUBIC).convert("RGB")
    medium.save(destination / "sample.jpg", quality=94)
    medium.save(destination / "sample.webp", lossless=True)
    rotation = medium.crop((0, 0, 900, 1400))
    exif = rotation.getexif()
    exif[274] = 6
    rotation.save(destination / "rotated.jpg", exif=exif)
    image.save(destination / "animated.webp", save_all=True, append_images=[Image.new("L", image.size)],
               duration=30, loop=0, lossless=True)
    Image.new("L", (10, 10)).save(destination / "tiny.png")
    Image.new("L", (4600, 4600)).save(destination / "huge.png")
    (destination / "broken.png").write_bytes((destination / "sample.png").read_bytes()[:33])
    (destination / "empty.png").write_bytes(b"")
    Image.new("L", (96, 96), 128).save(destination / "blank-gray.png")
    Image.new("L", (96, 96), 255).save(destination / "blank-white.jpg")
    Image.new("RGBA", (96, 96), (255, 255, 255, 0)).save(destination / "blank-transparent.png")
    almost_blank = np.full((64, 64), 128, dtype=np.uint8)
    almost_blank[4, 4] = 0
    almost_blank[40, 40] = 255
    Image.fromarray(almost_blank).save(destination / "blank-specks.png")


if __name__ == "__main__":
    if sys.argv[1:] == ["--browser"]:
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder)
            prepare_browser_images(destination)
            subprocess.run(["node", "tests/browser_flow.cjs", folder], cwd=ROOT, check=True,
                           env={**os.environ, "PYTHONUTF8": "1"}, timeout=150)
    else:
        unittest.main()
