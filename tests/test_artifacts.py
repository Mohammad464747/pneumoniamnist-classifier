import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from export_demo import verify_reference_run, write_browser_weights
from models import CNN, LOGISTIC, load_artifact, model_thresholds, score_models


class ArtifactContractTests(unittest.TestCase):
    def test_reject_invalid_cnn_threshold(self):
        for threshold in (True, "0.5", float("nan"), 1.5):
            with self.subTest(threshold=threshold), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "model.npz"
                with np.load(ROOT / "docs/evidence/model.npz", allow_pickle=False) as artifact:
                    contents = {key: artifact[key] for key in artifact.files}
                metadata = json.loads(contents["metadata"].item())
                metadata["cnn_threshold"] = threshold
                contents["metadata"] = np.array(json.dumps(metadata))
                np.savez(path, **contents)
                with self.assertRaisesRegex(ValueError, "threshold"):
                    load_artifact(path)

    def test_valid_distinct_thresholds(self):
        self.assertEqual(model_thresholds({"threshold": 0.5, "cnn_threshold": 0.6}), {LOGISTIC: 0.5, CNN: 0.6})

    def test_wrong_artifact_format(self):
        with tempfile.TemporaryDirectory() as folder:
            location = Path(folder) / "bad.npy"
            np.save(location, np.zeros(3))
            with self.assertRaisesRegex(ValueError, "NPZ"):
                load_artifact(location)

    def test_browser_export_reproduces_weights_and_rejects_different_threshold(self):
        source = ROOT / "docs/evidence/model.npz"
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            write_browser_weights(output, source)
            generated = output / "weights.js"
            self.assertEqual(generated.read_bytes(), (ROOT / "docs/demo/weights.js").read_bytes())
            with np.load(source, allow_pickle=False) as artifact:
                contents = {key: artifact[key] for key in artifact.files}
            metadata = json.loads(contents["metadata"].item())
            contents["metadata"] = np.array(json.dumps({**metadata, "threshold": 0.6}))
            altered = output / "altered.npz"
            np.savez(altered, **contents)
            with self.assertRaisesRegex(ValueError, "canonical"):
                write_browser_weights(output, altered)
            self.assertEqual(generated.read_bytes(), (ROOT / "docs/demo/weights.js").read_bytes())

    def test_export_rejects_altered_scores(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            source = ROOT / "docs/evidence"
            (run / "metrics.json").write_bytes((source / "metrics.json").read_bytes())
            (run / "model.npz").write_bytes((source / "model.npz").read_bytes())
            with np.load(ROOT / "data/pneumoniamnist.npz", allow_pickle=False) as dataset:
                labels = dataset["test_labels"].ravel()
                inputs = dataset["test_images"].astype(np.float32) / 255
            models, _ = load_artifact(run / "model.npz")
            scores = score_models(models, inputs)
            np.savez(run / "test_scores.npz", labels=labels, logistic=scores[LOGISTIC], cnn=scores[CNN])
            verify_reference_run(run, ROOT / "data/pneumoniamnist.npz")
            path = run / "metrics.json"
            good_report = path.read_bytes()
            malformed_report = json.loads(good_report)
            malformed_report["test_metrics"][CNN]["Sensitivity"] = float("nan")
            path.write_text(json.dumps(malformed_report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Reported metrics"):
                verify_reference_run(run, ROOT / "data/pneumoniamnist.npz")
            path.write_bytes(good_report)
            scores[CNN][0] = 1.0 - scores[CNN][0]
            np.savez(run / "test_scores.npz", labels=labels, logistic=scores[LOGISTIC], cnn=scores[CNN])
            with self.assertRaisesRegex(ValueError, "frozen model"):
                verify_reference_run(run, ROOT / "data/pneumoniamnist.npz")


if __name__ == "__main__":
    unittest.main()
