import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from data import DATA_MD5, eligible_validation, load_dataset
from models import CNN, LOGISTIC, REFERENCE_SHA256, cnn_scores, fit_cnn, fit_reference, load_artifact, save_artifact, score_models, set_seed

ARCHIVE_SHA = "90811e5a1ef2a66287ab38b0044dec9340bcc6d567c9f885bba683976cfe413c"
SEED = 42
MODELS = (LOGISTIC, CNN)
METHODS = ("reference", "cutoff_only", "normalized_augmented")
GRID = tuple(i / 20 for i in range(2, 19))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def normalize(images):
    lo, hi = np.percentile(images, [5, 95], axis=(1, 2), keepdims=True).astype(np.float32)
    return np.clip((images - lo) / np.maximum(hi - lo, 0.05), 0, 1).astype(np.float32)


def distort(images, profile):
    gamma, scale, bias, crop, dx, dy = profile
    result = images
    if crop:
        result = np.stack([
            np.asarray(Image.fromarray(image).resize((28, 28), Image.Resampling.BICUBIC,
                       box=(crop + dx, crop + dy, 28 - crop + dx, 28 - crop + dy)))
            for image in result
        ])
    return np.clip(np.power(np.clip(result, 0, 1), gamma) * scale + bias, 0, 1).astype(np.float32)


TRAIN = ((0.70, 0.84, 0.05, 2, -1, 1), (1.45, 1.06, -0.04, 3, 1, -1))
STRESS = ((0.82, 0.80, 0.08, 1, 0, 0), (1.24, 1.12, -0.06, 2, 1, 0),
          (1.0, 1.0, 0.0, 3, -2, 1))


def rates(y, s, cutoff):
    y = y.astype(bool)
    pred = s >= cutoff
    tn, fp, fn, tp = int((~y & ~pred).sum()), int((~y & pred).sum()), int((y & ~pred).sum()), int((y & pred).sum())
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    return {"balanced_accuracy": (sens + spec) / 2, "sensitivity": sens, "specificity": spec,
            "roc_auc": float(roc_auc_score(y, s)), "threshold": cutoff, "confusion_matrix": [[tn, fp], [fn, tp]]}


def facts(y, score_sets, cutoff):
    rows = [rates(y, s, cutoff) for s in score_sets]
    return {"clean": rows[0], "stress_mean": {key: float(np.mean([row[key] for row in rows[1:]]))
            for key in ("balanced_accuracy", "sensitivity", "specificity", "roc_auc")}, "stress_conditions": rows[1:]}


def select(y, score_sets, baseline):
    trials = [facts(y, score_sets, cutoff) for cutoff in GRID]
    feasible = [row for row in trials if row["clean"]["sensitivity"] >= baseline["clean"]["sensitivity"] - .02
                and row["clean"]["balanced_accuracy"] >= baseline["clean"]["balanced_accuracy"] - .02]
    order = lambda row: (row["stress_mean"]["balanced_accuracy"], row["clean"]["balanced_accuracy"],
                         -abs(row["clean"]["threshold"] - .5))
    best = max(feasible or trials, key=order)
    return {**best, "passes_clean_guard": bool(feasible)}


def develop(args):
    if sha(args.model) != REFERENCE_SHA256:
        raise ValueError("Reference model checksum does not match the published artifact.")
    args.out.mkdir(parents=True, exist_ok=False)
    set_seed(SEED, 2)
    baseline_models, _ = load_artifact(args.model)
    images, labels, keys = load_dataset(args.data, offline=True, splits=("train", "val"))
    mask = eligible_validation(keys, labels)
    train, y_train = images["train"], labels["train"]
    clean, y = images["val"][mask], labels["val"][mask]
    evaluation = [clean] + [distort(clean, option) for option in STRESS]
    views = [normalize(view) for view in evaluation]
    base = [score_models(baseline_models, view) for view in evaluation]
    aug_train = np.concatenate([normalize(x) for x in [train] + [distort(train, p) for p in TRAIN]])
    tiled_y = np.tile(y_train, 3)
    logistic = fit_reference(aug_train, tiled_y)
    print("Logistic fitted on source-only augmented views", flush=True)
    set_seed(SEED, 2)
    cnn, checkpoint, _, fit_seconds = fit_cnn(aug_train, tiled_y, np.concatenate(views),
                                               np.tile(y, len(views)), SEED, 12)
    alternative = [{LOGISTIC: logistic.predict_proba(view.reshape(len(view), -1))[:, 1],
                    CNN: cnn_scores(cnn, view)} for view in views]
    decision, results, thresholds = {}, {}, {}
    for name in MODELS:
        baseline_scores = [view[name] for view in base]
        reference = facts(y, baseline_scores, .5)
        rows = {"reference": reference, "cutoff_only": select(y, baseline_scores, reference),
                "normalized_augmented": select(y, [view[name] for view in alternative], reference)}
        eligible = [m for m in METHODS[1:] if rows[m]["passes_clean_guard"] and
                    rows[m]["stress_mean"]["balanced_accuracy"] >= reference["stress_mean"]["balanced_accuracy"] + .005]
        decision[name] = max(eligible, key=lambda m: rows[m]["stress_mean"]["balanced_accuracy"], default="reference")
        thresholds[name] = {m: rows[m]["clean"]["threshold"] for m in METHODS}
        results[name] = rows
    model = args.out / "augmented_models.npz"
    save_artifact(model, logistic, cnn, {"threshold": thresholds[LOGISTIC]["normalized_augmented"],
                  "cnn_threshold": thresholds[CNN]["normalized_augmented"], "seed": SEED, "dataset_md5": DATA_MD5,
                  "model_revision": "source-augmentation-v1", "smoke": False})
    write(args.out / "freeze.json", {"seed": SEED, "checkpoint": checkpoint, "cnn_fit_seconds": fit_seconds,
          "validation_images": len(y), "training_profiles": TRAIN, "validation_stress_profiles": STRESS,
          "reference_sha256": REFERENCE_SHA256, "candidate_sha256": sha(model), "selection": decision, "thresholds": thresholds,
          "internal_validation": results})
    print(json.dumps({"selection": decision, "thresholds": thresholds}, indent=2), flush=True)


def describe(images, labels, score_map):
    per_image = {"mean_intensity": images.mean(axis=(1,2)), "pixel_sd": images.std(axis=(1,2)),
                 "outer_minus_center": (images.sum(axis=(1,2)) - images[:,4:-4,4:-4].sum(axis=(1,2))) / 384
                 - images[:,4:-4,4:-4].mean(axis=(1,2))}
    per_image.update({name + " score": score for name, score in score_map.items()})
    return {str(label): {name: np.quantile(np.array(vals)[labels == label], [.25,.5,.75]).tolist()
                        for name, vals in per_image.items()} for label in (0, 1)}


def paired(y, baseline, b_cut, candidate, c_cut):
    rng = np.random.default_rng(SEED)
    delta = ((candidate >= c_cut) == y).astype(float) - ((baseline >= b_cut) == y).astype(float)
    estimates = [rng.choice(delta[y == label], (2000, int((y == label).sum())), replace=True).mean(axis=1)
                 for label in (0,1)]
    return {key: np.quantile(values, [.025,.975]).tolist()
            for key, values in (("balanced_accuracy", (estimates[0]+estimates[1])/2),
                                ("specificity", estimates[0]), ("sensitivity", estimates[1]))}


def assess_corpus(images, labels, reference, candidate, freeze):
    base = score_models(reference, images)
    aug = score_models(candidate, normalize(images))
    results = {}
    for name in MODELS:
        chunks = {}
        for method in METHODS:
            scores = aug[name] if method == "normalized_augmented" else base[name]
            cutoff = freeze["thresholds"][name][method]
            row = rates(labels, scores, cutoff)
            if method != "reference":
                row["paired_change_95"] = paired(labels, base[name], .5, scores, cutoff)
            chunks[method] = row
        results[name] = chunks
    return {"counts": np.bincount(labels, minlength=2).tolist(), "results": results,
            "descriptive_quartiles": describe(images, labels, base)}


def evaluate(args):
    from external_bdcxr import archive_digests, load_cohort
    frozen_file = args.out / "freeze.json"
    frozen_digest = sha(frozen_file)
    freeze = json.loads(frozen_file.read_text(encoding="utf-8"))
    if sha(args.model) != REFERENCE_SHA256 or freeze["reference_sha256"] != REFERENCE_SHA256:
        raise ValueError("Reference model checksum does not match the freeze record and published artifact.")
    artifact = args.out / "augmented_models.npz"
    if sha(artifact) != freeze["candidate_sha256"]:
        raise ValueError("Candidate model checksum does not match the freeze record.")
    if archive_digests(args.archive) != ARCHIVE_SHA:
        raise ValueError("External archive checksum does not match the published cohort.")
    reference, _ = load_artifact(args.model)
    candidate, _ = load_artifact(artifact)
    images, labels, keys = load_dataset(args.data, offline=True)
    all_keys = {key for part in keys.values() for key in part}
    external, y, _, counts, excluded = load_cohort(args.archive, all_keys, require_metadata=True)
    if counts != {"Normal": 880, "Bacterial": 1477, "Viral": 900} or sum(excluded.values()):
        raise ValueError("External counts or exclusions differ from the published cohort.")
    cohort_sha = hashlib.sha256(external.tobytes() + y.tobytes()).hexdigest()
    if cohort_sha != "a4f40f890ac53f71aa8a5770da51e0aadc3af39593febc30dd63ad23863f526c":
        raise ValueError("External preprocessed pixels or labels differ from the published cohort.")
    final = {"archive_sha256": ARCHIVE_SHA, "freeze_sha256": frozen_digest, "development": freeze,
             "official": assess_corpus(images["test"], labels["test"], reference, candidate, freeze),
             "external": assess_corpus(external.astype(np.float32)/255, y, reference, candidate, freeze)}
    old = json.loads(args.previous.read_text(encoding="utf-8"))
    for name in MODELS:
        matrix = final["external"]["results"][name]["reference"]["confusion_matrix"]
        if matrix != old["results"][name]["confusion_matrix"]:
            raise ValueError(f"Published external confusion matrix was not reproduced for {name}.")
    write(args.out / "comparison.json", final)
    print("Comparison saved; prior external baseline reproduced for both models.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("develop", "evaluate"):
        cmd = subs.add_parser(name)
        for field in ("data", "model", "out"):
            cmd.add_argument("--"+field, type=Path, required=True)
        if name == "evaluate":
            for field in ("archive", "previous"):
                cmd.add_argument("--"+field, type=Path, required=True)
    args = parser.parse_args()
    set_seed(SEED, 2)
    try:
        with threadpool_limits(limits=2):
            (develop if args.command == "develop" else evaluate)(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
