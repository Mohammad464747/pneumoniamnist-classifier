from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from external_bdcxr import load_cohort, prepare_jpeg


def jpeg(value):
    out = BytesIO()
    Image.new("L", (42, 30), value).save(out, format="JPEG")
    return out.getvalue()


class BdcxrCohortTests(unittest.TestCase):
    def test_grayscale_square_input(self):
        image = prepare_jpeg(jpeg(72))
        self.assertEqual(image.shape, (28, 28))
        self.assertEqual(image.dtype, np.uint8)
        self.assertTrue(np.all(image == 72))

    def test_release_metadata_matches_by_class_and_numeric_index(self):
        for actual_class in ("Pneumonia Viral", "Pneumonia Bacterial"):
            with self.subTest(actual_class=actual_class), TemporaryDirectory() as folder:
                path = Path(folder) / "cohort.zip"
                with ZipFile(path, "w") as archive:
                    archive.writestr("BDCXR-3257/Normal/Normal (1).jpg", jpeg(36))
                    archive.writestr("BDCXR-3257/Pneumonia Viral/Pneumonia_Viral (1).jpg", jpeg(92))
                    archive.writestr("BDCXR-3257/metadata.csv",
                                     f"Filename,Class\nNormal (1).jpg,Normal\nPneumonia-Viral (1).jpg,{actual_class}\n")
                if actual_class == "Pneumonia Viral":
                    _, targets, _, _, _ = load_cohort(path, set(), require_metadata=True)
                    self.assertEqual(targets.tolist(), [0, 1])
                else:
                    with self.assertRaisesRegex(ValueError, "do not match"):
                        load_cohort(path, set(), require_metadata=True)

    def test_exclusion_and_subtype_counts(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "cohort.zip"
            with ZipFile(path, "w") as archive:
                for folder_name, index, value in [
                    ("Normal", 1, 10), ("Normal", 2, 10), ("Normal", 3, 20),
                    ("Pneumonia Bacterial", 1, 20), ("Pneumonia Bacterial", 2, 30),
                    ("Pneumonia Viral", 1, 30), ("Pneumonia Viral", 2, 40),
                    ("Pneumonia Viral", 3, 50),
                ]:
                    archive.writestr(f"BDCXR-3257/{folder_name}/{index}.jpg", jpeg(value))
                archive.writestr("BDCXR-3257/Normal/unreadable.jpg", b"incomplete")
            images, targets, subtypes, counts, exclusions = load_cohort(path, {prepare_jpeg(jpeg(50)).tobytes()})
        self.assertEqual(len(images), 3)
        self.assertEqual(targets.tolist(), [0, 1, 1])
        self.assertEqual(subtypes.tolist(), ["Normal", "Mixed pneumonia subtype", "Viral"])
        self.assertEqual(sum(counts.values()), 9)
        self.assertEqual(exclusions, {"same_binary_label_exact_duplicate_copy": 2, "binary_label_conflict": 2,
                                      "exact_internal_input_overlap": 1, "unreadable_or_unsupported_jpeg": 1})


if __name__ == "__main__":
    unittest.main()
