import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from pydicom import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from external_eval import atomic_json, fingerprint, load_cohort, load_dicom, main, read_labels, summarize


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)


def make_dicom(path, photometric, instance_uid=None):
    values = np.tile(np.arange(30, dtype=np.uint16), (30, 1))
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    meta.MediaStorageSOPInstanceUID = instance_uid or generate_uid()
    ds = FileDataset(path, Dataset(), file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Rows, ds.Columns = values.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = values.tobytes()
    ds.save_as(path)


class ExternalEvaluationTest(unittest.TestCase):
    def test_excludes_uncertain_conflicting_duplicates_and_co_pathologies(self):
        with TemporaryDirectory() as directory:
            labels_csv = Path(directory) / "official.csv"
            write_csv(labels_csv, [
                ["image_id", "Pneumonia", "No finding", "Brocho-pneumonia", "Consolidation"],
                ["p1", 1, 0, 0, 1],
                ["p1", 1, 0, 0, 1],
                ["n1", 0, 1, 0, 0],
                ["negative_conflict", 0, 1, 0, 1],
                ["mixed", 1, 0, 1, 1],
                ["other", 0, 0, 1, 1],
                ["missing", "", 0, 0, 0],
                ["duplicate_conflict", 1, 0, 0, 0],
                ["duplicate_conflict", 0, 1, 0, 0],
                ["..", 1, 0, 0, 0],
            ])
            eligible, audit, fmt = read_labels(labels_csv)
        self.assertEqual(eligible, {"p1": 1, "n1": 0})
        self.assertEqual(fmt, "official_wide_csv")
        self.assertEqual(audit["additional_rows_for_same_id"], 2)
        self.assertEqual(audit["conflicting_duplicate_ids"], 1)
        self.assertEqual(audit["contradictory_normal_label"], 1)
        self.assertEqual(audit["pneumonia_with_other_global_diagnosis"], 1)
        self.assertEqual(audit["outside_endpoint"], 1)
        self.assertEqual(audit["invalid_image_id_rows"], 1)
        self.assertEqual(audit["invalid_or_uncertain_label"], 1)

    def test_curated_manifest_keeps_only_explicit_binary_labels(self):
        with TemporaryDirectory() as directory:
            labels_csv = Path(directory) / "manifest.csv"
            write_csv(labels_csv, [
                ["image_id", "label"], ["a", "-1"], ["b", "Normal"],
                ["c", "No finding"], ["d", "Pneumonia"], ["e", "0"], ["f", "1"],
            ])
            eligible, audit, fmt = read_labels(labels_csv)
        self.assertEqual(eligible, {"c": 0, "d": 1, "e": 0, "f": 1})
        self.assertEqual(fmt, "curated_manifest")
        self.assertEqual(audit["invalid_or_uncertain_label"], 2)

    def test_dicom_monitor_polarity_and_missing_files(self):
        from collections import Counter

        with TemporaryDirectory() as directory:
            images = Path(directory).resolve()
            make_dicom(images / "a.dicom", "MONOCHROME2")
            make_dicom(images / "b.dcm", "MONOCHROME1")
            (images / "bad.dicom").write_bytes(b"this is not DICOM")
            self.assertLess(load_dicom(images / "a.dicom")[:, 0].mean(), 0.05)
            self.assertGreater(load_dicom(images / "b.dcm")[:, 0].mean(), 0.95)
            audit = Counter()
            pixels, y = load_cohort(images, {"a": 0, "b": 1, "missing": 1, "bad": 1}, audit)
        self.assertEqual(pixels.shape, (2, 28, 28))
        self.assertEqual(pixels.dtype, np.float32)
        self.assertEqual(y.tolist(), [0, 1])
        self.assertEqual(audit["missing_dicom"], 1)
        self.assertEqual(audit["unreadable_or_unsupported_dicom"], 1)

    def test_identical_instances_under_multiple_filenames_count_once(self):
        from collections import Counter

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            uid = generate_uid()
            make_dicom(root / "normal_a.dicom", "MONOCHROME2", uid)
            make_dicom(root / "normal_b.dicom", "MONOCHROME2", uid)
            make_dicom(root / "positive.dicom", "MONOCHROME1")
            audit = Counter()
            images, labels = load_cohort(root, {"normal_a": 0, "normal_b": 0, "positive": 1}, audit)
        self.assertEqual(images.shape, (2, 28, 28))
        self.assertEqual(labels.tolist(), [0, 1])
        self.assertEqual(audit["duplicate_sop_uid_files"], 1)

    def test_conflicting_instances_are_all_excluded(self):
        from collections import Counter

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            label_uid = generate_uid()
            image_uid = generate_uid()
            make_dicom(root / "label_a.dicom", "MONOCHROME2", label_uid)
            make_dicom(root / "label_b.dicom", "MONOCHROME2", label_uid)
            make_dicom(root / "image_a.dicom", "MONOCHROME2", image_uid)
            make_dicom(root / "image_b.dicom", "MONOCHROME1", image_uid)
            make_dicom(root / "positive.dicom", "MONOCHROME1")
            audit = Counter()
            with self.assertRaisesRegex(ValueError, "needs both classes"):
                load_cohort(root, {"label_a": 0, "label_b": 1, "image_a": 0,
                                   "image_b": 0, "positive": 1}, audit)
        self.assertEqual(audit["conflicting_sop_uid_files"], 4)

    def test_paired_comparison_honors_per_model_cutoffs(self):
        labels = np.array([0, 0, 1, 1])
        inputs = {"Logistic regression": [0.1, 0.6, 0.7, 0.3], "Small CNN": [0.1, 0.5, 0.6, 0.7]}
        cutoffs = {"Logistic regression": 0.5, "Small CNN": 0.6}
        report, delta = summarize(labels, inputs, cutoffs, replicates=40)
        self.assertEqual(report["Logistic regression"]["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(report["Small CNN"]["confusion_matrix"], [[2, 0], [0, 2]])
        self.assertEqual(report["Small CNN"]["balanced_accuracy"], 1)
        self.assertEqual(delta["balanced_accuracy_difference"], 0.5)
        self.assertEqual(summarize(labels, inputs, cutoffs, replicates=40), (report, delta))

    def test_cli_passes_synthetic_files_through_real_frozen_models(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO

        import torch
        from data import DATA_MD5
        from models import build_cnn, fit_reference, save_artifact

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            labels_csv = root / "image_labels_test.csv"
            write_csv(labels_csv, [
                ["image_id", "Pneumonia", "No finding"], ["normal", 0, 1], ["positive", 1, 0],
            ])
            make_dicom(root / "normal.dicom", "MONOCHROME2")
            make_dicom(root / "positive.dicom", "MONOCHROME1")
            artifact = root / "synthetic.npz"
            output = root / "aggregate.json"
            images = np.stack([load_dicom(root / "normal.dicom"), load_dicom(root / "positive.dicom")])
            logistic = fit_reference(images, np.array([0, 1]))
            arguments = ["--labels", str(labels_csv), "--images", str(root),
                         "--artifact", str(artifact), "--output", str(output)]
            previous_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                cnn = build_cnn()
                save_artifact(artifact, logistic, cnn, {"threshold": 0.5, "smoke": True})
                with redirect_stderr(StringIO()) as error:
                    self.assertEqual(main(arguments), 2)
                self.assertIn("Smoke-test", error.getvalue())
                self.assertFalse(output.exists())
                save_artifact(artifact, logistic, cnn, {"threshold": 0.5, "cnn_threshold": 0.6})
                with redirect_stderr(StringIO()) as error:
                    self.assertEqual(main(arguments), 2)
                self.assertIn("PneumoniaMNIST", error.getvalue())
                self.assertFalse(output.exists())
                known = {"threshold": 0.5, "dataset_md5": DATA_MD5, "smoke": False,
                         "model_revision": "development-validation_threshold-v1"}
                save_artifact(artifact, logistic, cnn, {**known, "cnn_threshold": "0.6"})
                with redirect_stderr(StringIO()) as error:
                    self.assertEqual(main(arguments), 2)
                self.assertIn("threshold", error.getvalue())
                self.assertFalse(output.exists())
                save_artifact(artifact, logistic, cnn, {**known, "cnn_threshold": 0.6})
                with redirect_stderr(StringIO()) as error:
                    self.assertEqual(main(arguments + ["--expected-artifact-sha256", "0" * 64]), 2)
                self.assertIn("fingerprint", error.getvalue())
                self.assertFalse(output.exists())
                with redirect_stdout(StringIO()):
                    self.assertEqual(main(arguments + ["--expected-artifact-sha256", fingerprint(artifact)]), 0)
            finally:
                torch.set_num_threads(previous_threads)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["evaluated_images"], 2)
            self.assertEqual(report["thresholds"], {"Logistic regression": 0.5, "Small CNN": 0.6})
            self.assertEqual(report["artifact_sha256"], fingerprint(artifact))
            self.assertNotIn("dicom", output.read_text().lower().replace("missing_dicom", ""))
            self.assertNotIn(str(root), output.read_text())

    def test_report_is_atomic_does_not_overwrite_and_has_a_content_hash(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            atomic_json(output, {"counts": [1, 2]})
            sha = fingerprint(output)
            with self.assertRaises(FileExistsError):
                atomic_json(output, {"counts": [9, 9]})
            self.assertEqual(sha, fingerprint(output))
            self.assertEqual(json.loads(output.read_text()), {"counts": [1, 2]})
            self.assertEqual(list(Path(directory).iterdir()), [output])


if __name__ == "__main__":
    unittest.main()
