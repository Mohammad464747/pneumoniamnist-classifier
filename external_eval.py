import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

SOURCE = "VinDr-PCXR 1.0.0 / official test split"
PROTOCOL = "pedicxr-strict-v2"
REFERENCE_REVISION = "official-reference-v1"
DEVELOPMENT_REVISIONS = {"development-validation_threshold-v1", "development-class_weighted-v1"}
POSITIVE = "pneumonia"
NEGATIVE = "nofinding"
METADATA_FIELDS = {"imageid", "radid", "radiologistid", "patientid", "studyid", "split"}
OTHER_DISEASES = {
    "bronchitis", "brochopneumonia", "bronchopneumonia", "otherdiseases", "bronchiolitis",
    "situsinversus", "pleuropneumonia", "diagphramatichernia", "diaphragmatichernia",
    "tuberculosis", "congenitalemphysema", "cpam", "hyalinemembranedisease",
    "mediastinaltumor", "lungtumor",
}
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 42
POSITIVE_LABELS = {"1", "pneumonia"}
NEGATIVE_LABELS = {"0", "nofinding"}


def normalize_name(value):
    return re.sub(r"[^a-z0-9]", "", value.strip().lower())


def classify_row(row, label_columns, curated):
    if curated:
        label = row["label"].strip().lower()
        if label == "no finding":
            label = NEGATIVE
        if label in POSITIVE_LABELS:
            return 1, None
        if label in NEGATIVE_LABELS:
            return 0, None
        return None, "invalid_or_uncertain_label"

    if any(row[name].strip() not in {"0", "1", "0.0", "1.0"} for name in label_columns):
        return None, "invalid_or_uncertain_label"
    active = {name for name in label_columns if float(row[name]) == 1}
    if NEGATIVE in active:
        if active == {NEGATIVE}:
            return 0, None
        return None, "contradictory_normal_label"
    if POSITIVE in active:
        if active & OTHER_DISEASES:
            return None, "pneumonia_with_other_global_diagnosis"
        return 1, None
    return None, "outside_endpoint"


def read_labels(path):
    records = {}
    conflicts = set()
    audit = Counter()
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        headers = [normalize_name(value) for value in next(reader, [])]
        if len(headers) != len(set(headers)) or not all(headers) or "imageid" not in headers:
            raise ValueError("The CSV needs unique column names and an image_id column.")
        curated = set(headers) == {"imageid", "label"}
        label_columns = set(headers) - METADATA_FIELDS
        if not curated and not {POSITIVE, NEGATIVE} <= label_columns:
            raise ValueError("Use the official Pneumonia / No finding columns or an image_id,label manifest.")
        comparison_columns = sorted(label_columns)
        for values in reader:
            audit["input_rows"] += 1
            if len(values) != len(headers):
                audit["malformed_csv_rows"] += 1
                continue
            row = dict(zip(headers, values))
            image_id = row["imageid"].strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", image_id):
                audit["invalid_image_id_rows"] += 1
                continue
            signature = tuple(row[name].strip().lower() for name in comparison_columns)
            signature += (normalize_name(row.get("split", "test")),)
            previous = records.get(image_id)
            if previous is not None:
                audit["additional_rows_for_same_id"] += 1
                if previous[0] != signature:
                    conflicts.add(image_id)
                continue
            if "split" in row and normalize_name(row["split"]) != "test":
                outcome = None, "non_test_split"
            else:
                outcome = classify_row(row, label_columns, curated)
            records[image_id] = signature, outcome

    audit["unique_ids_in_valid_rows"] = len(records)
    candidates = {}
    for image_id, (_, (label, reason)) in records.items():
        if image_id in conflicts:
            audit["conflicting_duplicate_ids"] += 1
        elif reason:
            audit[reason] += 1
        else:
            candidates[image_id] = label
    audit["eligible_labels"] = len(candidates)
    audit["eligible_normal"] = sum(label == 0 for label in candidates.values())
    audit["eligible_pneumonia"] = sum(label == 1 for label in candidates.values())
    return candidates, audit, "curated_manifest" if curated else "official_wide_csv"


def normalize_pixels(stored, values, photometric, padding_low=None, padding_high=None):
    if photometric not in {"MONOCHROME1", "MONOCHROME2"}:
        raise ValueError("Unsupported DICOM photometric interpretation.")
    if values.ndim != 2 or stored.shape != values.shape or min(values.shape) < 2:
        raise ValueError("Expected a single grayscale DICOM image.")
    values = values.astype(np.float64, copy=False)
    keep = np.isfinite(values)
    if padding_low is not None:
        low, high = sorted((padding_low, padding_high if padding_high is not None else padding_low))
        keep &= (stored < low) | (stored > high)
    if not np.any(keep):
        raise ValueError("DICOM image has no valid pixels.")
    minimum, maximum = values[keep].min(), values[keep].max()
    if minimum >= maximum:
        raise ValueError("DICOM image has no valid contrast.")
    pixels = np.zeros(values.shape, dtype=np.float64)
    normalized = (values[keep] - minimum) / (maximum - minimum)
    pixels[keep] = 1.0 - normalized if photometric == "MONOCHROME1" else normalized
    size = min(pixels.shape)
    top = (pixels.shape[0] - size) // 2
    left = (pixels.shape[1] - size) // 2
    crop = pixels[top:top + size, left:left + size]
    if np.ptp(crop) == 0:
        raise ValueError("The central crop has no valid contrast.")
    encoded = np.rint(crop * 255.0).astype(np.uint8)
    resized = Image.fromarray(encoded).resize((28, 28), Image.Resampling.BICUBIC)
    return np.asarray(resized, dtype=np.float32) / np.float32(255.0)


def read_dicom_image(path):
    from pydicom import dcmread
    from pydicom.pixels import apply_modality_lut
    from pydicom.uid import UID

    dataset = dcmread(path)
    instance_uid = str(dataset.get("SOPInstanceUID", ""))
    media_uid = str(dataset.file_meta.get("MediaStorageSOPInstanceUID", ""))
    if not instance_uid or not UID(instance_uid).is_valid or (media_uid and media_uid != instance_uid):
        raise ValueError("The DICOM instance UID is missing, invalid or inconsistent.")
    stored = dataset.pixel_array
    values = apply_modality_lut(stored, dataset)
    pixels = normalize_pixels(
        stored,
        values,
        str(dataset.get("PhotometricInterpretation", "")).upper(),
        dataset.get("PixelPaddingValue"),
        dataset.get("PixelPaddingRangeLimit"),
    )
    return instance_uid, pixels


def load_dicom(path):
    return read_dicom_image(path)[1]


def load_cohort(images_directory, candidates, audit):
    from pydicom.errors import InvalidDicomError

    instances = {}
    conflicting_uids = set()
    uid_file_counts = Counter()
    for image_id, label in sorted(candidates.items()):
        alternatives = [
            images_directory / f"{image_id}{suffix}" for suffix in (".dicom", ".dcm", ".DICOM", ".DCM")
        ]
        paths = {candidate.resolve() for candidate in alternatives if candidate.is_file()}
        paths = {path for path in paths if path.parent == images_directory}
        if not paths:
            audit["missing_dicom"] += 1
            continue
        if len(paths) > 1:
            audit["multiple_files_for_id"] += 1
            continue
        try:
            instance_uid, image = read_dicom_image(next(iter(paths)))
        except (InvalidDicomError, OSError, RuntimeError, ValueError, AttributeError, NotImplementedError):
            audit["unreadable_or_unsupported_dicom"] += 1
            continue
        uid_file_counts[instance_uid] += 1
        original = instances.get(instance_uid)
        if original is None:
            instances[instance_uid] = (label, image)
        elif label != original[0] or not np.array_equal(image, original[1]):
            conflicting_uids.add(instance_uid)

    audit["conflicting_sop_uid_files"] = sum(uid_file_counts[uid] for uid in conflicting_uids)
    audit["duplicate_sop_uid_files"] = sum(
        count - 1 for uid, count in uid_file_counts.items() if uid not in conflicting_uids
    )
    retained = [sample for uid, sample in instances.items() if uid not in conflicting_uids]
    images = [image for _, image in retained]
    labels = [label for label, _ in retained]
    labels = np.asarray(labels, dtype=np.int64)
    audit["evaluated_normal"] = int(np.count_nonzero(labels == 0))
    audit["evaluated_pneumonia"] = int(np.count_nonzero(labels == 1))
    if not audit["evaluated_normal"] or not audit["evaluated_pneumonia"]:
        counts = json.dumps(dict(audit), sort_keys=True)
        raise ValueError(f"External evaluation needs both classes after exclusions. Cohort audit: {counts}")
    return np.stack(images), labels


def interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def summarize(labels, scores_by_model, thresholds, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    positive = labels == 1
    negative = labels == 0
    if not np.any(positive) or not np.any(negative) or not np.all(positive | negative):
        raise ValueError("Both binary reference classes are required.")
    counts = int(negative.sum()), int(positive.sum())
    expected = {"Small CNN", "Logistic regression"}
    if set(scores_by_model) != expected or set(thresholds) != expected:
        raise ValueError("Expected the frozen Small CNN and Logistic regression models.")
    if replicates < 1 or any(not np.isfinite(value) or not 0 <= value <= 1 for value in thresholds.values()):
        raise ValueError("Invalid bootstrap settings or score threshold.")
    rng = np.random.default_rng(seed)
    negative_draws, positive_draws = [
        rng.integers(count, size=(replicates, count)) for count in counts
    ]
    reports = {}
    bootstrap = {}
    for name, values in scores_by_model.items():
        scores = np.asarray(values, dtype=np.float64)
        if scores.shape != labels.shape or not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
            raise ValueError("Model scores do not match the cohort shape or valid range [0,1].")
        predictions = scores >= thresholds[name]
        positives_found = predictions[positive]
        negatives_found = ~predictions[negative]
        sensitivity = float(positives_found.mean())
        specificity = float(negatives_found.mean())
        true_positive = int(positives_found.sum())
        true_negative = int(negatives_found.sum())
        boot_sensitivity = positives_found[positive_draws].mean(axis=1)
        boot_specificity = negatives_found[negative_draws].mean(axis=1)
        boot_balanced_accuracy = (boot_sensitivity + boot_specificity) / 2
        bootstrap[name] = boot_balanced_accuracy
        reports[name] = {
            "threshold": thresholds[name],
            "confusion_matrix": [
                [true_negative, counts[0] - true_negative],
                [counts[1] - true_positive, true_positive],
            ],
            "sensitivity": sensitivity,
            "specificity": specificity,
            "balanced_accuracy": (sensitivity + specificity) / 2,
            "roc_auc": float(roc_auc_score(labels, scores)),
            "average_precision": float(average_precision_score(labels, scores)),
            "interval_95": {
                "sensitivity": interval(boot_sensitivity),
                "specificity": interval(boot_specificity),
                "balanced_accuracy": interval(boot_balanced_accuracy),
            },
        }
    left, right = "Small CNN", "Logistic regression"
    difference = reports[left]["balanced_accuracy"] - reports[right]["balanced_accuracy"]
    return reports, {
        "contrast": f"{left} minus {right}",
        "balanced_accuracy_difference": difference,
        "paired_interval_95": interval(bootstrap[left] - bootstrap[right]),
    }


def fingerprint(path):
    files = sorted(candidate for candidate in path.rglob("*") if candidate.is_file()) if path.is_dir() else [path]
    if not files:
        raise ValueError("The model artifact is empty.")
    digest = hashlib.sha256()
    for file in files:
        if path.is_dir():
            digest.update(file.relative_to(path).as_posix().encode("utf-8"))
            digest.update(b"\0")
            digest.update(bytes.fromhex(fingerprint(file)))
        else:
            with file.open("rb") as source:
                for chunk in iter(lambda: source.read(1048576), b""):
                    digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        temporary_path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        path.hardlink_to(temporary_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def validate_artifact(metadata):
    from data import DATA_MD5
    from models import CNN, LOGISTIC, REFERENCE_THRESHOLD

    if metadata.get("smoke") is True or metadata.get("smoke_test") is True:
        raise ValueError("Smoke-test artifacts cannot be evaluated as frozen benchmark models.")
    if metadata.get("dataset_md5") != DATA_MD5 or metadata.get("smoke") is not False:
        raise ValueError("The artifact must record frozen PneumoniaMNIST provenance and a full training run.")
    revision = metadata.get("model_revision")
    if revision not in {REFERENCE_REVISION, *DEVELOPMENT_REVISIONS}:
        raise ValueError("The artifact model revision is not supported by this protocol.")
    logistic = metadata["threshold"]
    cnn = metadata.get("cnn_threshold", logistic)
    for cutoff in (logistic, cnn):
        if type(cutoff) not in (int, float) or not np.isfinite(cutoff) or not 0 <= cutoff <= 1:
            raise ValueError("Model thresholds must be finite numbers between 0 and 1.")
    if logistic != REFERENCE_THRESHOLD or (revision == REFERENCE_REVISION and cnn != REFERENCE_THRESHOLD):
        raise ValueError("The artifact changed a frozen reference threshold.")
    if revision in DEVELOPMENT_REVISIONS and "cnn_threshold" not in metadata:
        raise ValueError("A development artifact must record its frozen CNN threshold.")
    return {LOGISTIC: float(logistic), CNN: float(cnn)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate the frozen models on a locally authorized PediCXR test cohort.")
    parser.add_argument("--labels", type=Path, required=True, help="Official image_labels_test.csv or a curated image_id,label manifest")
    parser.add_argument("--images", type=Path, required=True, help="Directory containing the test DICOMs")
    parser.add_argument("--artifact", type=Path, required=True, help="Frozen training artifact emitted by train.py")
    parser.add_argument("--expected-artifact-sha256", help="Optional model fingerprint recorded before evaluation")
    parser.add_argument("--output", type=Path, required=True, help="New aggregate JSON report path")
    args = parser.parse_args(argv)

    try:
        if not args.labels.is_file():
            raise ValueError("The labels CSV is missing.")
        if args.labels.name.casefold() == "image_labels_train.csv" or args.images.name.casefold() == "train":
            raise ValueError("Use the official test labels and test images, or a documented held-out manifest.")
        if not args.images.is_dir():
            raise ValueError("The DICOM directory is missing.")
        if not args.artifact.is_file():
            raise ValueError("The frozen training artifact is missing.")
        if args.output.exists() or args.output.suffix.lower() != ".json":
            raise ValueError("The aggregate output must be a new .json file.")
        if find_spec("pydicom") is None:
            raise ImportError("pydicom is required")
        from models import load_artifact, score_models

        artifact_sha = fingerprint(args.artifact)
        if args.expected_artifact_sha256 is not None:
            expected_sha = args.expected_artifact_sha256.lower()
            if not re.fullmatch(r"[0-9a-f]{64}", expected_sha) or expected_sha != artifact_sha:
                raise ValueError("The artifact fingerprint does not match the recorded SHA-256.")
        labels_sha = fingerprint(args.labels)
        models, metadata = load_artifact(args.artifact)
        thresholds = validate_artifact(metadata)
        candidates, audit, label_format = read_labels(args.labels)
        images, labels = load_cohort(args.images.resolve(), candidates, audit)
        predictions = score_models(models, images)
        reports, difference = summarize(labels, predictions, thresholds)
        if fingerprint(args.artifact) != artifact_sha or fingerprint(args.labels) != labels_sha:
            raise ValueError("An input was modified during evaluation. Run again on frozen files.")
        record = {
            "protocol": PROTOCOL,
            "status": "completed",
            "source": SOURCE,
            "label_format": label_format,
            "held_out_partition": "caller_confirmed",
            "artifact_sha256": artifact_sha,
            "artifact_matched_supplied_fingerprint": args.expected_artifact_sha256 is not None,
            "model_revision": metadata["model_revision"],
            "labels_sha256": labels_sha,
            "ordered_preprocessed_cohort_sha256": hashlib.sha256(images.tobytes() + labels.tobytes()).hexdigest(),
            "thresholds": thresholds,
            "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED},
            "evaluated_images": len(labels),
            "cohort_audit": dict(audit),
            "models": reports,
            "paired_comparison": difference,
        }
        atomic_json(args.output, record)
    except ImportError as exc:
        print(f"External evaluation dependencies unavailable: {exc}. Install requirements-external.txt.", file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, csv.Error) as exc:
        print(f"External evaluation failed: {exc}", file=sys.stderr)
        return 2

    print(f"Saved aggregate results for {record['evaluated_images']} images to {args.output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
