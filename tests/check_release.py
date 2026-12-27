from pathlib import Path
import tempfile
import unittest

from test_core import read_outputs, run_training

EXPECTED = {
    "Logistic regression": [[144, 90], [7, 383]],
    "Small CNN": [[155, 79], [10, 380]],
}


class OfficialReferenceTests(unittest.TestCase):
    def test_full_offline_run_matches_official_reference(self):
        with tempfile.TemporaryDirectory(prefix="pneumoniamnist-reference-") as temporary:
            work_dir = Path(temporary)
            output_dir = work_dir / "reference results"
            completed = run_training(work_dir, output_dir)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            metrics = read_outputs(output_dir)
            self.assertEqual(metrics["test_confusion_matrices"], EXPECTED)
            for model, matrix in EXPECTED.items():
                with self.subTest(model=model):
                    (tn, fp), (fn, tp) = matrix
                    sensitivity = tp / (tp + fn)
                    specificity = tn / (tn + fp)
                    reported = metrics["test_metrics"][model]
                    self.assertAlmostEqual(reported["Sensitivity"], sensitivity, places=12)
                    self.assertAlmostEqual(reported["Specificity"], specificity, places=12)
                    self.assertAlmostEqual(
                        reported["Balanced accuracy"], (sensitivity + specificity) / 2, places=12
                    )


if __name__ == "__main__":
    unittest.main()
