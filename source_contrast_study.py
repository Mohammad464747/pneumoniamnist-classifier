import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from data import DATA_MD5, eligible_validation, load_dataset
from external_bdcxr import archive_digests, load_cohort
from external_eval import atomic_json
from external_hwcmc import load_hwcmc, verify_archive as verify_hwcmc
from external_npa import load_normals, verify_archive as verify_npa
from models import (CNN, LOGISTIC, REFERENCE_SHA256, REFERENCE_THRESHOLD, fit_cnn, fit_reference,
                    load_artifact, model_thresholds, save_artifact, score_models, set_seed)
from transfer_study import distort, rates, sha

SEED = 42
REVISION = "source-local-contrast-v1"
SITES = ("HWCMC", "BDCXR", "NPA")
TRAIN = ((.75, .85, .04, 1, -1, 0), (1.4, 1.05, -.04, 2, 1, 0))
VALID = ((.85, .8, .09, 0, 0, 0), (1.2, 1.08, -.07, 1, 0, 1))
EPOCHS = 12
REPLICATES = 2000


def local_contrast(inputs):
    smooth = gaussian_filter(inputs, sigma=(0, 3, 3), mode="reflect")
    centered = inputs - .75 * smooth - .25 * inputs.mean(axis=(1, 2), keepdims=True)
    scale = np.maximum(centered.std(axis=(1, 2), keepdims=True), .05)
    return np.ascontiguousarray(np.clip(.5 + .17 * centered / scale, 0, 1), dtype=np.float32)


def frozen_artifact(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path.name}.")
    model, metadata = load_artifact(BytesIO(raw))
    if model_thresholds(metadata) != {LOGISTIC: REFERENCE_THRESHOLD, CNN: REFERENCE_THRESHOLD}:
        raise ValueError("Both decision thresholds must be 0.50.")
    return model, metadata


def develop(args):
    reference, _ = frozen_artifact(args.reference, REFERENCE_SHA256)
    args.out.mkdir(parents=True, exist_ok=False)
    images, labels, keys = load_dataset(args.data, offline=True, splits=("train", "val"))
    mask = eligible_validation(keys, labels)
    train, y_train = images["train"], labels["train"]
    val, y_val = images["val"][mask], labels["val"][mask]
    train_views = np.concatenate([local_contrast(view) for view in (train, *(distort(train, p) for p in TRAIN))])
    raw_val = [val, *(distort(val, p) for p in VALID)]
    candidate_val = [local_contrast(view) for view in raw_val]
    logistic = fit_reference(train_views, np.tile(y_train, 3))
    print("Source-only logistic candidate trained.", flush=True)
    set_seed(SEED, 2)
    cnn, checkpoint, _, _ = fit_cnn(train_views, np.tile(y_train, 3), np.concatenate(candidate_val),
                                     np.tile(y_val, 3), SEED, EPOCHS)
    artifact = args.out / "candidate.npz"
    save_artifact(artifact, logistic, cnn, {"threshold": REFERENCE_THRESHOLD, "dataset_md5": DATA_MD5,
                  "seed": SEED, "model_revision": REVISION, "smoke": False})
    candidate, _ = load_artifact(artifact)
    validation = {}
    for label, estimator, views in (("reference", reference, raw_val), ("candidate", candidate, candidate_val)):
        score_sets = [score_models(estimator, view) for view in views]
        validation[label] = {model: [rates(y_val, block[model], REFERENCE_THRESHOLD) for block in score_sets]
                             for model in (LOGISTIC, CNN)}
    atomic_json(args.out / "freeze.json", {"revision": REVISION, "dataset_md5": DATA_MD5, "seed": SEED,
                "train_count": len(train), "validation_count": len(val), "reference_sha256": REFERENCE_SHA256,
                "candidate_sha256": sha(artifact), "code_sha256": sha(Path(__file__)),
                "max_epochs": EPOCHS, "checkpoint": checkpoint, "threshold": REFERENCE_THRESHOLD,
                "train_perturbations": TRAIN, "validation_perturbations": VALID, "source_validation": validation})
    print(f"Candidate weights and source-only validation frozen in {args.out}.", flush=True)


def cohorts(args, reports):
    _, _, source = load_dataset(args.data, offline=True)
    internal_keys = {key for split in source.values() for key in split}
    if archive_digests(args.bdcxr) != reports["BDCXR"]["archive_sha256"]:
        raise ValueError("BDCXR archive checksum mismatch.")
    if verify_npa(args.npa) != reports["NPA"]["archive_sha256"]:
        raise ValueError("NPA archive checksum mismatch.")
    if verify_hwcmc(args.hwcmc) != reports["HWCMC"]["archive_sha256"]:
        raise ValueError("HWCMC archive checksum mismatch.")
    bdcxr, b_labels, b_types, _, _ = load_cohort(args.bdcxr, internal_keys, require_metadata=True)
    if sha256(bdcxr.tobytes() + b_labels.tobytes()).hexdigest() != reports["BDCXR"]["ordered_cohort_sha256"]:
        raise ValueError("BDCXR pixels and labels differ from the published cohort.")
    b_keys = {image.tobytes() for image in bdcxr}
    with TemporaryDirectory(prefix="source-contrast-npa-") as folder:
        subprocess.run([args.tar, "-xf", str(args.npa.resolve()), "-C", folder], check=True)
        npa, _, _ = load_normals(Path(folder), internal_keys, b_keys)
    if sha256(npa.tobytes()).hexdigest() != reports["NPA"]["ordered_normal_inputs_sha256"]:
        raise ValueError("NPA pixels differ from the published cohort.")
    print("BDCXR and NPA inputs verified. Extracting HWCMC.", flush=True)
    with TemporaryDirectory(prefix="source-contrast-hwcmc-") as folder:
        subprocess.run([args.tar, "-xf", str(args.hwcmc.resolve()), "-C", folder], check=True)
        hwcmc, h_labels, h_types, _, _ = load_hwcmc(Path(folder) / "Pediatric Pneumonia", internal_keys,
                                                    b_keys, {image.tobytes() for image in npa})
    if sha256(hwcmc.tobytes() + h_labels.tobytes()).hexdigest() != reports["HWCMC"]["ordered_cohort_sha256"]:
        raise ValueError("HWCMC pixels and labels differ from the published cohort.")
    return {"HWCMC": (hwcmc, h_labels, h_types), "BDCXR": (bdcxr, b_labels, b_types),
            "NPA": (npa, np.zeros(len(npa), dtype=np.uint8), np.full(len(npa), "Normal"))}


def summarize_scores(y, scores, subtypes):
    cutoff = REFERENCE_THRESHOLD
    alert = scores >= cutoff
    row = {"specificity": float((~alert[y == 0]).mean()),
           "false_positives": int(alert[y == 0].sum()),
           "normal_score_quartiles": np.quantile(scores[y == 0], [.25, .5, .75]).tolist()}
    if y.any():
        row.update(rates(y, scores, cutoff))
        row.update({"pneumonia_score_quartiles": np.quantile(scores[y == 1], [.25, .5, .75]).tolist(),
                    "subtype_sensitivity": {str(name): float(alert[subtypes == name].mean())
                                            for name in sorted(set(subtypes[y == 1]))}})
    return row


def paired_delta(y, before, after):
    rng = np.random.default_rng(SEED)
    gain = ((after >= REFERENCE_THRESHOLD) == y).astype(int) - ((before >= REFERENCE_THRESHOLD) == y).astype(int)
    rows, draws = {}, {}
    for target, name in ((0, "specificity"), (1, "sensitivity")):
        values = gain[y == target]
        if len(values):
            draws[name] = rng.choice(values, size=(REPLICATES, len(values)), replace=True).mean(axis=1)
            rows[name] = {"change": float(values.mean()),
                          "interval_95": np.quantile(draws[name], [.025, .975]).tolist()}
    if "sensitivity" in draws:
        rows["balanced_accuracy"] = {
            "change": (rows["specificity"]["change"] + rows["sensitivity"]["change"]) / 2,
            "interval_95": np.quantile((draws["specificity"] + draws["sensitivity"]) / 2, [.025, .975]).tolist()}
    return rows


def describe_inputs(images, y):
    return {str(label): {"median_mean_pixel": float(np.median(images[y == label].mean(axis=(1, 2)))),
                         "median_pixel_sd": float(np.median(images[y == label].std(axis=(1, 2))))}
            for label in sorted(set(y))}


def evaluate(args):
    if args.output.exists():
        raise ValueError("Evaluation output already exists.")
    freeze = json.loads((args.out / "freeze.json").read_text(encoding="utf-8"))
    if (freeze["revision"] != REVISION or freeze["reference_sha256"] != REFERENCE_SHA256
            or freeze["code_sha256"] != sha(Path(__file__))):
        raise ValueError("Frozen candidate protocol or source code differs.")
    reference, _ = frozen_artifact(args.reference, REFERENCE_SHA256)
    candidate, metadata = frozen_artifact(args.out / "candidate.npz", freeze["candidate_sha256"])
    if metadata["model_revision"] != REVISION:
        raise ValueError("Unexpected candidate revision.")
    directory = Path(__file__).resolve().parent / "docs/evidence"
    reports = {site: json.loads((directory / filename).read_text(encoding="utf-8")) for site, filename in
               zip(SITES, ("hwcmc_external_metrics.json", "bdcxr_external_metrics.json", "npa_normal_metrics.json"))}
    results = {}
    for site, (raw, y, types) in cohorts(args, reports).items():
        print(f"Scoring {site}: {len(y)} verified input images.", flush=True)
        inputs = raw.astype(np.float32) / 255
        before = score_models(reference, inputs)
        after = score_models(candidate, local_contrast(inputs))
        models = {}
        for name in (LOGISTIC, CNN):
            baseline = summarize_scores(y, before[name], types)
            prior = reports[site]["results"][name]
            if (reports[site]["frozen_model_sha256"] != REFERENCE_SHA256 or prior["threshold"] != REFERENCE_THRESHOLD
                    or baseline["specificity"] != prior["specificity"]
                    or (y.any() and baseline["confusion_matrix"] != prior["confusion_matrix"])):
                raise ValueError(f"{site} reference results do not match the published baseline for {name}.")
            models[name] = {"before": baseline, "after": summarize_scores(y, after[name], types),
                            "paired_change": paired_delta(y, before[name], after[name])}
        results[site] = {"normal": int((y == 0).sum()), "pneumonia": int(y.sum()),
                         "input_description": describe_inputs(inputs, y), "models": models}
    atomic_json(args.output, {"threshold": REFERENCE_THRESHOLD, "bootstrap_replicates": REPLICATES,
                "freeze": freeze, "sites": results})
    print(f"Frozen comparison saved to {args.output}.", flush=True)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("develop", "evaluate"):
        sub = commands.add_parser(command)
        sub.add_argument("--data", type=Path, default=root / "data/pneumoniamnist.npz")
        sub.add_argument("--reference", type=Path, default=root / "docs/evidence/model.npz")
        sub.add_argument("--out", type=Path, required=True)
        if command == "evaluate":
            for name in ("hwcmc", "bdcxr", "npa", "output"):
                sub.add_argument(f"--{name}", type=Path, required=True)
            sub.add_argument("--tar", default="tar", help="Path to a libarchive-compatible tar executable.")
    args = parser.parse_args()
    set_seed(SEED, 2)
    try:
        with threadpool_limits(limits=2):
            (develop if args.command == "develop" else evaluate)(args)
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

