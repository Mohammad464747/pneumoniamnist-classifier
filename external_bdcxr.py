import argparse
import csv
from collections import Counter, defaultdict
from hashlib import md5, sha256
from io import BytesIO, StringIO
import json
import re
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image, UnidentifiedImageError
from threadpoolctl import threadpool_limits
import torch

from data import DATA_MD5, load_dataset
from external_eval import atomic_json, summarize, validate_artifact
from models import CNN, LOGISTIC, REFERENCE_REVISION, load_artifact, score_models

DATASET = "BDCXR-3257 v1"
DOI = "10.6084/m9.figshare.32086362.v1"
SOURCE = "https://ndownloader.figshare.com/files/64149946"
ZIP_SIZE = 922_993_307
ZIP_MD5 = "da8ec0833a2495c14a2114d7089c6259"
MODEL_SHA = "06816b96a8151ef1d29474711d4ef78e49071ea82060d8148cdb0f2ac1107d34"
FOLDERS = {"Normal": (0, "Normal"), "Pneumonia Bacterial": (1, "Bacterial"), "Pneumonia Viral": (1, "Viral")}
REPLICATES = 2000
SEED = 42


def archive_digests(path):
    if path.stat().st_size != ZIP_SIZE:
        raise ValueError("Unexpected archive size for the pinned Figshare release.")
    checksum, fingerprint = md5(usedforsecurity=False), sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            checksum.update(block)
            fingerprint.update(block)
    if checksum.hexdigest() != ZIP_MD5:
        raise ValueError("Figshare archive MD5 does not match the pinned release.")
    return fingerprint.hexdigest()


def prepare_jpeg(data):
    with Image.open(BytesIO(data)) as source:
        if source.format != "JPEG" or getattr(source, "n_frames", 1) != 1:
            raise ValueError("Expected one JPEG image.")
        image = source.convert("L")
        width, height = image.size
        side = min(width, height)
        left, top = (width - side) // 2, (height - side) // 2
        square = image.crop((left, top, left + side, top + side))
        return np.asarray(square.resize((28, 28), Image.Resampling.BICUBIC), dtype=np.uint8)


def case_key(filename, subtype):
    stem = PurePosixPath(filename).stem
    match = re.fullmatch(r"(.+?)\s*\((\d+)\)", stem)
    if not match:
        raise ValueError("Invalid BDCXR image filename pattern.")
    return subtype, int(match.group(2))


def verify_metadata(archive, image_names):
    raw = archive.read("BDCXR-3257/metadata.csv")
    table = csv.DictReader(StringIO(raw.decode("utf-8-sig")))
    matches = Counter()
    for entry in table:
        folder = entry["Class"].strip()
        if folder not in FOLDERS:
            raise ValueError("Unexpected BDCXR metadata label.")
        _, subtype = FOLDERS[folder]
        matches[case_key(entry["Filename"], subtype)] += 1
    if matches != image_names or any(count != 1 for count in matches.values()):
        raise ValueError("BDCXR archive labels do not match the metadata by class and numeric index.")
    return sum(matches.values())


def load_cohort(path, internal_keys, require_metadata=False):
    archive_counts = Counter()
    excluded = Counter()
    groups = defaultdict(list)
    image_names = Counter()
    with ZipFile(path) as archive:
        for item in sorted(archive.infolist(), key=lambda entry: entry.filename):
            parts = PurePosixPath(item.filename).parts
            if len(parts) != 3 or parts[0] != DATASET.split()[0] or not parts[2].lower().endswith((".jpg", ".jpeg")):
                continue
            if parts[1] not in FOLDERS:
                raise ValueError(f"Unexpected labelled image folder: {parts[1]}")
            label, subtype = FOLDERS[parts[1]]
            archive_counts[subtype] += 1
            if require_metadata:
                image_names[case_key(parts[2], subtype)] += 1
            try:
                image = prepare_jpeg(archive.read(item))
            except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
                excluded["unreadable_or_unsupported_jpeg"] += 1
                continue
            groups[image.tobytes()].append((label, subtype))
        if require_metadata:
            verify_metadata(archive, image_names)

    images, targets, subtypes = [], [], []
    for key, group in groups.items():
        labels_in_group = {label for label, _ in group}
        if len(labels_in_group) != 1:
            excluded["binary_label_conflict"] += len(group)
            continue
        if key in internal_keys:
            excluded["exact_internal_input_overlap"] += len(group)
            continue
        excluded["same_binary_label_exact_duplicate_copy"] += len(group) - 1
        types = {subtype for _, subtype in group}
        images.append(np.frombuffer(key, dtype=np.uint8).reshape(28, 28))
        targets.append(group[0][0])
        subtypes.append(types.pop() if len(types) == 1 else "Mixed pneumonia subtype")

    if set(targets) != {0, 1}:
        raise ValueError("The eligible external cohort must contain both classes.")
    if sum(archive_counts.values()) != len(targets) + sum(excluded.values()):
        raise RuntimeError("The audit counts do not reconcile.")
    return np.stack(images), np.array(targets, dtype=np.uint8), np.array(subtypes), archive_counts, excluded


def run(args):
    if args.output.exists():
        raise ValueError(f"Output already exists: {args.output}")
    sha_zip = archive_digests(args.archive)
    model_bytes = args.artifact.read_bytes()
    if sha256(model_bytes).hexdigest() != MODEL_SHA:
        raise ValueError("Model differs from the frozen pre-evaluation reference.")
    models, metadata = load_artifact(BytesIO(model_bytes))
    thresholds = validate_artifact(metadata)
    if metadata.get("model_revision") != REFERENCE_REVISION or metadata.get("seed") != SEED:
        raise ValueError("Expected the canonical reference revision and seed.")
    if thresholds != {LOGISTIC: 0.5, CNN: 0.5}:
        raise ValueError("The external protocol requires both frozen 0.50 thresholds.")
    del model_bytes
    _, _, reference_keys = load_dataset(args.reference_data, offline=True)
    all_reference_keys = {key for split in reference_keys.values() for key in split}
    images, targets, subtypes, archive_counts, excluded = load_cohort(args.archive, all_reference_keys, require_metadata=True)
    print(f"Scoring {len(targets)} eligible external images after count and duplicate checks.", flush=True)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        scores = score_models(models, images.astype(np.float32) / 255.0)
        findings, paired = summarize(targets, scores, thresholds, replicates=REPLICATES, seed=SEED)
    subgroup_counts = Counter(subtypes.tolist())
    for name, values in scores.items():
        detected = values >= thresholds[name]
        findings[name]["subtype_detection"] = {
            subtype: {"detected": int(detected[subtypes == subtype].sum()), "total": int(subgroup_counts[subtype])}
            for subtype in ("Bacterial", "Viral") if subgroup_counts[subtype]
        }
    report = {
        "dataset": DATASET,
        "doi": DOI,
        "source_file": SOURCE,
        "provider": "Dr. M R Khan Shishu Hospital & Institute of Child Health, Dhaka, Bangladesh",
        "source_ethics_clearance": "REC-FSIT-2025/No: 11928",
        "archive_size_bytes": ZIP_SIZE,
        "archive_publisher_md5": ZIP_MD5,
        "archive_sha256": sha_zip,
        "reference_training_md5": DATA_MD5,
        "frozen_model_sha256": MODEL_SHA,
        "model_revision": metadata["model_revision"],
        "model_seed": metadata["seed"],
        "bootstrap": {"replicates": REPLICATES, "seed": SEED, "unit": "distinct model input image within binary class"},
        "preprocessing": "Stored JPEG pixels, grayscale, center square crop, bicubic resize to 28x28, divide by 255.",
        "archive_label_counts": dict(archive_counts),
        "metadata_label_records_matched": sum(archive_counts.values()),
        "exclusions": {key: int(excluded[key]) for key in ("unreadable_or_unsupported_jpeg", "binary_label_conflict",
                                                          "exact_internal_input_overlap", "same_binary_label_exact_duplicate_copy")},
        "eligible_subtype_counts": dict(subgroup_counts),
        "eligible_counts": {"normal": int((targets == 0).sum()), "pneumonia": int((targets == 1).sum())},
        "ordered_cohort_sha256": sha256(images.tobytes() + targets.tobytes()).hexdigest(),
        "results": findings,
        "paired_comparison": paired,
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2, allow_nan=False))


def main():
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Evaluate both frozen reference models on BDCXR-3257 v1.")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, default=project / "docs/evidence/model.npz")
    parser.add_argument("--reference-data", type=Path, default=project / "data/pneumoniamnist.npz")
    parser.add_argument("--output", type=Path, required=True)
    try:
        run(parser.parse_args())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
