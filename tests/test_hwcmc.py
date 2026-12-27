from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from external_hwcmc import compare_cohorts, load_hwcmc, prepare_png
from models import CNN, LOGISTIC


class HwcmcProtocolTests(unittest.TestCase):
    def test_deduplication_and_comparison_overlap_checks(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            normal = root / "normal"
            bacteria = root / "bacteria"
            normal.mkdir()
            bacteria.mkdir()

            def image(parent, filename, intensity):
                path = parent / filename
                Image.fromarray(np.full((32, 40), intensity, dtype=np.uint8)).save(path)
                return prepare_png(path).tobytes()

            image(normal, "n1.png", 30)
            image(normal, "n2.png", 30)
            image(normal, "conflict.png", 31)
            image(bacteria, "conflict.png", 31)
            internal = image(normal, "internal.png", 32)
            external = image(normal, "bdcxr.png", 33)
            npa = image(normal, "npa.png", 34)
            image(bacteria, "positive.png", 60)

            with patch("external_hwcmc.EXPECTED_COUNTS", {"Normal": 6, "Bacterial": 2}):
                cohort, labels, subtypes, counts, excluded = load_hwcmc(root, {internal}, {external}, {npa})
            self.assertEqual(cohort.shape, (2, 28, 28))
            self.assertEqual(set(labels), {0, 1})
            self.assertEqual(set(subtypes), {"Normal", "Bacterial"})
            self.assertEqual(sum(counts.values()), len(labels) + sum(excluded.values()))
            self.assertEqual(excluded["binary_label_conflict"], 2)
            self.assertEqual(excluded["same_binary_label_exact_duplicate_copy"], 1)
            self.assertEqual(excluded["exact_internal_input_overlap"], 1)
            self.assertEqual(excluded["exact_bdcxr_input_overlap"], 1)
            self.assertEqual(excluded["exact_npa_input_overlap"], 1)

    def test_reference_comparison_uses_normal_denominators(self):
        hw = {name: {"confusion_matrix": [[40, 60], [15, 85]], "sensitivity": .85,
                     "balanced_accuracy": .625} for name in (LOGISTIC, CNN)}
        bd = {name: {"confusion_matrix": [[60, 40], [12, 88]], "sensitivity": .88,
                     "balanced_accuracy": .74} for name in (LOGISTIC, CNN)}
        npa = {name: {"specificity": .2, "correct_normal": 25, "false_positive": 100}
               for name in (LOGISTIC, CNN)}
        for row in compare_cohorts(hw, bd, npa).values():
            self.assertAlmostEqual(row["specificity_difference"], -.2)
            self.assertAlmostEqual(row["sensitivity_difference_vs_bdcxr"], -.03)
            self.assertAlmostEqual(row["specificity_difference_vs_npa"], .2)


if __name__ == "__main__":
    unittest.main()
