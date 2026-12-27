import argparse
from collections import Counter
from hashlib import sha1, sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits
import torch

from data import load_dataset
from external_bdcxr import archive_digests, load_cohort
from external_eval import atomic_json
from models import CNN, LOGISTIC, REFERENCE_SHA256, REFERENCE_THRESHOLD, load_artifact, model_thresholds, score_models

REPOSITORY = "https://github.com/wu-jia-huan/Neonatal-Pulmonary-Ailment-Dataset1"
COMMIT = "555d1abce21ca5eaefd6205cecbac979b2b44970"
ARCHIVE_BLOB = "6a2b2682755ae0bf49e9f55ce7357491789108af"
ARCHIVE_BYTES = 50_756_369
DOI = "10.1038/s41598-026-40740-y"
SEED = 42
REPLICATES = 2000


def verify_archive(path):
    if path.stat().st_size != ARCHIVE_BYTES:
        raise ValueError("The archive size differs from the pinned GitHub file.")
    git_hash = sha1(f"blob {ARCHIVE_BYTES}\0".encode(), usedforsecurity=False)
    fingerprint = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            git_hash.update(block)
            fingerprint.update(block)
    if git_hash.hexdigest() != ARCHIVE_BLOB:
        raise ValueError("The archive checksum differs from the pinned GitHub file.")
    return fingerprint.hexdigest()


def preprocess(path):
    with Image.open(path) as source:
        if source.format not in {"PNG", "JPEG", "BMP"} or getattr(source, "n_frames", 1) != 1:
            raise ValueError("Expected a single PNG, JPEG or BMP image.")
        if source.mode not in {"RGB", "L", "P"}:
            raise ValueError("Expected an 8-bit radiograph.")
        image = source.convert("L")
        width, height = image.size
        side = min(width, height)
        left, top = (width - side) // 2, (height - side) // 2
        cropped = image.crop((left, top, left + side, top + side))
        return np.asarray(cropped.resize((28, 28), Image.Resampling.BICUBIC), dtype=np.uint8)


def load_normals(root, internal_keys, external_keys):
    counts = Counter()
    excluded = Counter({reason: 0 for reason in (
        "unreadable_or_unsupported", "exact_internal_input_overlap",
        "exact_bdcxr_input_overlap", "exact_duplicate_input"
    )})
    distinct = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".png", ".jpeg", ".jpg", ".bmp"}:
            continue
        counts[path.suffix.lower()] += 1
        try:
            image = preprocess(path)
        except (OSError, ValueError, Image.DecompressionBombError):
            excluded["unreadable_or_unsupported"] += 1
            continue
        key = image.tobytes()
        if key in internal_keys:
            excluded["exact_internal_input_overlap"] += 1
        elif key in external_keys:
            excluded["exact_bdcxr_input_overlap"] += 1
        elif key in distinct:
            excluded["exact_duplicate_input"] += 1
        else:
            distinct[key] = image
    if not distinct or sum(counts.values()) != len(distinct) + sum(excluded.values()):
        raise ValueError("Eligible normal image counts could not be reconciled.")
    return np.stack(list(distinct.values())), counts, excluded


def interval(draws):
    return np.quantile(draws, [0.025, 0.975]).tolist()


def wilson(rate, total):
    z = 1.959963984540054
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    radius = z * np.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, float(center - radius)), min(1.0, float(center + radius))]


def analyze(scores, baseline):
    rng = np.random.default_rng(SEED)
    total = len(scores[LOGISTIC])
    results = {}
    accepted = {}
    for name in (LOGISTIC, CNN):
        correct = scores[name] < REFERENCE_THRESHOLD
        accepted[name] = correct
        specific = float(correct.mean())
        bdcxr_tn, bdcxr_fp = baseline[name]["confusion_matrix"][0]
        bdcxr_total = bdcxr_tn + bdcxr_fp
        bdcxr_specific = bdcxr_tn / bdcxr_total
        new_draws = rng.binomial(total, specific, REPLICATES) / total
        baseline_draws = rng.binomial(bdcxr_total, bdcxr_specific, REPLICATES) / bdcxr_total
        results[name] = {
            "threshold": REFERENCE_THRESHOLD,
            "correct_normal": int(correct.sum()), "false_positive": int((~correct).sum()),
            "specificity": specific, "specificity_wilson_interval_95": wilson(specific, total),
            "false_positive_rate": 1 - specific,
            "normal_score_quartiles": np.quantile(scores[name], [.25, .5, .75]).tolist(),
            "bdcxr_correct_normal": bdcxr_tn, "bdcxr_false_positive": bdcxr_fp,
            "bdcxr_specificity": bdcxr_specific, "specificity_difference_vs_bdcxr": specific - bdcxr_specific,
            "specificity_difference_interval_95": interval(new_draws - baseline_draws),
        }
    difference = accepted[CNN].astype(int) - accepted[LOGISTIC]
    delta = rng.choice(difference, size=(REPLICATES, total), replace=True).mean(axis=1)
    return results, {"cnn_minus_logistic_specificity": float(difference.mean()), "interval_95": interval(delta)}


def run(args):
    if args.output.exists():
        raise ValueError(f"Output already exists: {args.output}")
    archive_sha = verify_archive(args.archive)
    payload = args.artifact.read_bytes()
    if sha256(payload).hexdigest() != REFERENCE_SHA256:
        raise ValueError("Expected the frozen reference model artifact.")
    models, metadata = load_artifact(BytesIO(payload))
    cutoffs = model_thresholds(metadata)
    baseline = json.loads(args.bdcxr_report.read_text(encoding="utf-8"))
    if (baseline["archive_sha256"] != archive_digests(args.bdcxr_archive)
            or baseline["frozen_model_sha256"] != REFERENCE_SHA256
            or any(value != REFERENCE_THRESHOLD or baseline["results"][name]["threshold"] != value
                   for name, value in cutoffs.items())):
        raise ValueError("Expected the same models, thresholds and published BDCXR archive.")

    _, _, internal = load_dataset(args.reference_data, offline=True)
    internal_keys = {key for part in internal.values() for key in part}
    bdcxr_images, labels, _, _, _ = load_cohort(args.bdcxr_archive, internal_keys, require_metadata=True)
    bdcxr_cohort_sha = sha256(bdcxr_images.tobytes() + labels.tobytes()).hexdigest()
    if bdcxr_cohort_sha != baseline["ordered_cohort_sha256"]:
        raise ValueError("BDCXR cohort differs from the published run.")
    external_keys = {image.tobytes() for image in bdcxr_images}

    with TemporaryDirectory(prefix="npa-normal-") as directory:
        subprocess.run([args.tar, "-xf", str(args.archive.resolve()), "-C", directory], check=True)
        images, counts, excluded = load_normals(Path(directory), internal_keys, external_keys)

    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        scores = score_models(models, images.astype(np.float32) / 255.0)
        results, paired = analyze(scores, baseline["results"])
    atomic_json(args.output, {
        "dataset": "Neonatal Pulmonary Ailment (NPA), public Normal archive",
        "provider": "Women and Children's Medical Center of Hainan Province, China",
        "study_doi": DOI, "source_repository": REPOSITORY, "source_commit": COMMIT,
        "archive_git_blob": ARCHIVE_BLOB, "archive_sha256": archive_sha,
        "population": "Bedside chest radiographs acquired in the first 28 days after birth",
        "scope": "Normal controls only; positive labels in NPA are different clinical endpoints.",
        "frozen_model_sha256": REFERENCE_SHA256, "model_revision": metadata["model_revision"],
        "preprocessing": "Stored image pixels, grayscale, center square crop, bicubic resize to 28x28, divide by 255.",
        "bootstrap": {"replicates": REPLICATES, "seed": SEED, "unit": "distinct image input"},
        "archive_image_counts_by_extension": dict(counts), "exclusions": dict(excluded),
        "eligible_normal": len(images), "ordered_normal_inputs_sha256": sha256(images.tobytes()).hexdigest(),
        "bdcxr_cohort_sha256": bdcxr_cohort_sha, "results": results, "paired_comparison": paired,
    })
    print(f"Scored {len(images)} normal images. Saved aggregate results to {args.output}.", flush=True)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Evaluate both frozen models on the NPA normal cohort.")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--bdcxr-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, default=root / "docs/evidence/model.npz")
    parser.add_argument("--reference-data", type=Path, default=root / "data/pneumoniamnist.npz")
    parser.add_argument("--bdcxr-report", type=Path, default=root / "docs/evidence/bdcxr_external_metrics.json")
    parser.add_argument("--tar", default="tar", help="Path to a libarchive-compatible tar executable.")
    try:
        run(parser.parse_args())
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

