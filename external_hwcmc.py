import argparse
from collections import Counter, defaultdict
from hashlib import md5, sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits
import torch

from data import DATA_MD5, load_dataset
from external_bdcxr import archive_digests, load_cohort
from external_eval import atomic_json, summarize
from external_npa import load_normals as load_npa_normals, verify_archive as verify_npa_archive
from models import CNN, LOGISTIC, REFERENCE_SHA256, REFERENCE_THRESHOLD, load_artifact, model_thresholds, score_models

DOI = "10.5281/zenodo.13744272"
SOURCE = "https://zenodo.org/records/13744272"
SIZE = 3_776_687_764
PUBLISHER_MD5 = "1662b0061221966ab07824ef7a365476"
EXPECTED_COUNTS = {"Normal": 2291, "Bacterial": 1108, "Mixed": 1330, "Mycoplasma": 603, "Viral": 300}
SUBTYPES = {
    "normal": "Normal", "bacteria": "Bacterial", "mixed": "Mixed",
    "mycoplasma": "Mycoplasma", "virus": "Viral", "viral": "Viral",
}
SEED = 42
REPLICATES = 2000


def verify_archive(path):
    if path.stat().st_size != SIZE:
        raise ValueError("Archive size differs from Zenodo record 13744272.")
    publisher = md5(usedforsecurity=False)
    fingerprint = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            publisher.update(block)
            fingerprint.update(block)
    if publisher.hexdigest() != PUBLISHER_MD5:
        raise ValueError("Archive checksum differs from Zenodo record 13744272.")
    return fingerprint.hexdigest()


def prepare_png(path):
    with Image.open(path) as source:
        if source.format != "PNG" or source.mode not in {"RGB", "L", "P"} or getattr(source, "n_frames", 1) != 1:
            raise ValueError("Expected an 8-bit, single-frame PNG.")
        image = source.convert("L")
        width, height = image.size
        side = min(width, height)
        left, top = (width - side) // 2, (height - side) // 2
        return np.asarray(image.crop((left, top, left + side, top + side)).resize(
            (28, 28), Image.Resampling.BICUBIC), dtype=np.uint8)


def load_hwcmc(root, internal_keys, bdcxr_keys, npa_keys):
    groups = defaultdict(list)
    counts = Counter()
    excluded = Counter({key: 0 for key in (
        "unreadable_or_unsupported_png", "binary_label_conflict", "exact_internal_input_overlap",
        "exact_bdcxr_input_overlap", "exact_npa_input_overlap", "same_binary_label_exact_duplicate_copy"
    )})
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() != ".png":
            continue
        parts = path.relative_to(root).parts
        if len(parts) != 2 or parts[0].lower() not in SUBTYPES:
            raise ValueError(f"Unexpected labelled image location: {path.parent.name}")
        subtype = SUBTYPES[parts[0].lower()]
        counts[subtype] += 1
        try:
            pixels = prepare_png(path)
        except (OSError, ValueError, Image.DecompressionBombError):
            excluded["unreadable_or_unsupported_png"] += 1
            continue
        groups[pixels.tobytes()].append(subtype)
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Archive label counts differ from the deposit: {dict(counts)}.")

    inputs, labels, subtypes = [], [], []
    for key, group in groups.items():
        group_labels = {int(name != "Normal") for name in group}
        if len(group_labels) != 1:
            excluded["binary_label_conflict"] += len(group)
            continue
        if key in internal_keys:
            excluded["exact_internal_input_overlap"] += len(group)
            continue
        if key in bdcxr_keys:
            excluded["exact_bdcxr_input_overlap"] += len(group)
            continue
        if key in npa_keys:
            excluded["exact_npa_input_overlap"] += len(group)
            continue
        excluded["same_binary_label_exact_duplicate_copy"] += len(group) - 1
        inputs.append(np.frombuffer(key, dtype=np.uint8).reshape(28, 28))
        labels.append(group_labels.pop())
        names = set(group)
        subtypes.append(names.pop() if len(names) == 1 else "Conflicting pneumonia subtype")

    if set(labels) != {0, 1} or sum(counts.values()) != len(labels) + sum(excluded.values()):
        raise ValueError("Eligible label and exclusion counts did not reconcile.")
    return np.stack(inputs), np.asarray(labels, dtype=np.uint8), np.asarray(subtypes), counts, excluded


def compare_cohorts(new, bdcxr, npa):
    rng = np.random.default_rng(SEED)
    rows = {}
    for name in (LOGISTIC, CNN):
        current_tn, current_fp = new[name]["confusion_matrix"][0]
        baseline_tn, baseline_fp = bdcxr[name]["confusion_matrix"][0]
        current_n = current_tn + current_fp
        baseline_n = baseline_tn + baseline_fp
        current_rate = current_tn / current_n
        baseline_rate = baseline_tn / baseline_n
        draws = rng.binomial(current_n, current_rate, REPLICATES) / current_n
        draws -= rng.binomial(baseline_n, baseline_rate, REPLICATES) / baseline_n
        rows[name] = {
            "hwcmc_correct_normal": current_tn, "hwcmc_false_positive": current_fp,
            "bdcxr_correct_normal": baseline_tn, "bdcxr_false_positive": baseline_fp,
            "specificity_difference": current_rate - baseline_rate,
            "specificity_difference_image_bootstrap_95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "sensitivity_difference_vs_bdcxr": new[name]["sensitivity"] - bdcxr[name]["sensitivity"],
            "balanced_accuracy_difference_vs_bdcxr": new[name]["balanced_accuracy"] - bdcxr[name]["balanced_accuracy"],
            "npa_specificity": npa[name]["specificity"],
            "npa_correct_normal": npa[name]["correct_normal"],
            "npa_false_positive": npa[name]["false_positive"],
            "specificity_difference_vs_npa": current_rate - npa[name]["specificity"],
        }
    return rows


def run(args):
    if args.output.exists():
        raise ValueError(f"Output already exists: {args.output}")
    model_bytes = args.artifact.read_bytes()
    if sha256(model_bytes).hexdigest() != REFERENCE_SHA256:
        raise ValueError("Expected the unchanged published reference model.")
    models, metadata = load_artifact(BytesIO(model_bytes))
    thresholds = model_thresholds(metadata)
    if thresholds != {LOGISTIC: REFERENCE_THRESHOLD, CNN: REFERENCE_THRESHOLD}:
        raise ValueError("Both reference decision thresholds must be 0.50.")
    baseline = json.loads(args.bdcxr_report.read_text(encoding="utf-8"))
    npa_baseline = json.loads(args.npa_report.read_text(encoding="utf-8"))
    bdcxr_fingerprint = archive_digests(args.bdcxr_archive)
    if (baseline["archive_sha256"] != bdcxr_fingerprint or baseline["frozen_model_sha256"] != REFERENCE_SHA256
            or any(baseline["results"][name]["threshold"] != REFERENCE_THRESHOLD for name in thresholds)):
        raise ValueError("The comparison requires BDCXR results for the same archive, reference models and thresholds.")

    if (npa_baseline["archive_sha256"] != verify_npa_archive(args.npa_archive)
            or npa_baseline["frozen_model_sha256"] != REFERENCE_SHA256
            or npa_baseline["bdcxr_cohort_sha256"] != baseline["ordered_cohort_sha256"]
            or any(npa_baseline["results"][name]["threshold"] != REFERENCE_THRESHOLD for name in thresholds)):
        raise ValueError("The comparison requires the verified NPA normal subset and its frozen reference results.")

    fingerprint = verify_archive(args.archive)
    _, _, internal = load_dataset(args.reference_data, offline=True)
    internal_keys = {key for part in internal.values() for key in part}
    bdcxr, bdcxr_labels, _, _, _ = load_cohort(args.bdcxr_archive, internal_keys, require_metadata=True)
    if sha256(bdcxr.tobytes() + bdcxr_labels.tobytes()).hexdigest() != baseline["ordered_cohort_sha256"]:
        raise ValueError("The BDCXR image overlap check must use the published comparison cohort.")
    bdcxr_keys = {image.tobytes() for image in bdcxr}
    with TemporaryDirectory(prefix="npa-overlap-") as folder:
        subprocess.run([args.tar, "-xf", str(args.npa_archive.resolve()), "-C", folder], check=True)
        npa, _, _ = load_npa_normals(Path(folder), internal_keys, bdcxr_keys)
        npa_cohort_sha = sha256(npa.tobytes()).hexdigest()
        if npa_cohort_sha != npa_baseline["ordered_normal_inputs_sha256"]:
            raise ValueError("The NPA image overlap check must use the published comparison cohort.")
    npa_keys = {image.tobytes() for image in npa}
    print("Comparison cohorts verified. Extracting the checked HWCMC archive.", flush=True)
    with TemporaryDirectory(prefix="hwcmc-verified-") as folder:
        subprocess.run([args.tar, "-xf", str(args.archive.resolve()), "-C", folder], check=True)
        images, labels, subtypes, counts, excluded = load_hwcmc(
            Path(folder) / "Pediatric Pneumonia", internal_keys, bdcxr_keys, npa_keys
        )

    print(f"Scoring {len(labels)} eligible HWCMC images.", flush=True)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        scores = score_models(models, images.astype(np.float32) / 255.0)
        results, paired = summarize(labels, scores, thresholds, replicates=REPLICATES, seed=SEED)
    for name, values in scores.items():
        results[name]["positive_subgroups"] = {
            subtype: {"total": int(mask.sum()), "detected": int((values[mask] >= thresholds[name]).sum())}
            for subtype in sorted(set(subtypes) - {"Normal"})
            if (mask := subtypes == subtype).any()
        }
        results[name]["normal_score_quartiles"] = np.quantile(values[labels == 0], [.25, .5, .75]).tolist()

    atomic_json(args.output, {
        "dataset": "HWCMC, Zenodo record 13744272", "doi": DOI, "source": SOURCE, "license": "CC BY 4.0",
        "provider": "Hainan Women and Children's Medical Center, China",
        "collection": "July 2016 to February 2023, children aged 0–14",
        "archive_size_bytes": SIZE, "archive_publisher_md5": PUBLISHER_MD5, "archive_sha256": fingerprint,
        "reference_training_md5": DATA_MD5, "frozen_model_sha256": REFERENCE_SHA256,
        "model_revision": metadata["model_revision"], "model_seed": metadata["seed"],
        "preprocessing": "Stored PNG pixels, grayscale, center square crop, bicubic resize to 28x28, divide by 255.",
        "bootstrap": {"replicates": REPLICATES, "seed": SEED, "unit": "distinct model input within binary class"},
        "archive_label_counts": dict(counts), "exclusions": dict(excluded),
        "eligible_counts": {"normal": int((labels == 0).sum()), "pneumonia": int((labels == 1).sum())},
        "ordered_cohort_sha256": sha256(images.tobytes() + labels.tobytes()).hexdigest(),
        "bdcxr_cohort_sha256": baseline["ordered_cohort_sha256"],
        "npa_normal_inputs_sha256": npa_cohort_sha,
        "results": results, "paired_comparison": paired,
        "comparison": compare_cohorts(results, baseline["results"], npa_baseline["results"]),
    })
    print(f"Aggregate results saved to {args.output}", flush=True)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Evaluate both frozen reference models on HWCMC.")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--bdcxr-archive", type=Path, required=True)
    parser.add_argument("--npa-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, default=root / "docs/evidence/model.npz")
    parser.add_argument("--reference-data", type=Path, default=root / "data/pneumoniamnist.npz")
    parser.add_argument("--bdcxr-report", type=Path, default=root / "docs/evidence/bdcxr_external_metrics.json")
    parser.add_argument("--npa-report", type=Path, default=root / "docs/evidence/npa_normal_metrics.json")
    parser.add_argument("--tar", default="tar", help="Path to a libarchive-compatible tar executable.")
    try:
        run(parser.parse_args())
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
