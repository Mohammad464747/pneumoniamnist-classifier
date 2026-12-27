import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/evidence"
sys.path.insert(0, str(ROOT))

from cnn_threshold_study import choose_cutoff
from guarded_tta_study import as_logits, blend
from models import CNN, LOGISTIC


class TransferSelectionTests(unittest.TestCase):
    def test_blending_uses_logits_and_preserves_boundary(self):
        scores = np.array([0.2, 0.5, 0.8])
        auxiliary = as_logits(np.array([0.8, 0.5, 0.2]))
        np.testing.assert_allclose(blend(scores, auxiliary, 0), scores)
        np.testing.assert_allclose(blend(scores, auxiliary, 0.5), [0.5, 0.5, 0.5])
        self.assertTrue(np.all(blend(scores, auxiliary, 0.5) >= 0.5))

    def test_cutoff_can_gain_sensitivity_without_sacrificing_a_normal_case(self):
        labels = np.array([0, 0, 0, 1, 1, 1])
        reference = np.array([0.12, 0.22, 0.65, 0.53, 0.60, 0.42])
        averaged = np.array([0.12, 0.45, 0.60, 0.48, 0.61, 0.44])
        before, fixed, chosen, _ = choose_cutoff(labels, reference, averaged)
        self.assertEqual(chosen["threshold"], 0.451)
        self.assertEqual(chosen["true_negative"], before["true_negative"])
        self.assertEqual(chosen["true_negative"], fixed["true_negative"])
        self.assertEqual(chosen["true_positive"], fixed["true_positive"] + 1)

    def test_development_commands_reproduce_published_validation_selections(self):
        for study in ("guarded_tta", "cnn_threshold"):
            with self.subTest(study=study), tempfile.TemporaryDirectory() as folder:
                freeze = Path(folder) / "freeze.json"
                process = subprocess.run(
                    [sys.executable, str(ROOT / f"{study}_study.py"), "develop", "--freeze", str(freeze)],
                    cwd=folder, env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True, text=True,
                    encoding="utf-8", timeout=120,
                )
                self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
                reproduced = json.loads(freeze.read_text(encoding="utf-8"))
                published = json.loads((EVIDENCE / f"{study}_freeze.json").read_text(encoding="utf-8"))
                self.assertEqual(reproduced["reference_sha256"], published["reference_sha256"])
                self.assertEqual(reproduced["code_sha256"], published["code_sha256"])
                if study == "guarded_tta":
                    self.assertEqual(reproduced["validation_n"], published["validation_n"])
                    for name in (LOGISTIC, CNN):
                        actual = reproduced["models"][name]["candidate"]
                        expected = published["models"][name]["candidate"]
                        for field in ("views", "group", "weight", "passed_source_guard"):
                            self.assertEqual(actual[field], expected[field], (name, field))
                        self.assertEqual(actual["validation"]["clean"]["confusion_matrix"],
                                         expected["validation"]["clean"]["confusion_matrix"])
                else:
                    self.assertEqual(reproduced["configuration"], published["configuration"])
                    self.assertEqual(reproduced["validation"], published["validation"])
                    self.assertEqual(reproduced["admissible_cutoffs"], published["admissible_cutoffs"])


if __name__ == "__main__":
    unittest.main()
