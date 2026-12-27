import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from threadpoolctl import threadpool_limits

from data import DATA_MD5, eligible_validation, load_dataset
from external_eval import atomic_json
from guarded_tta_study import blend, view_logits
from models import CNN, REFERENCE_SHA256, REFERENCE_THRESHOLD, score_models, set_seed
from source_contrast_study import SITES, cohorts, frozen_artifact
from transfer_study import sha

SEED = 42
REPLICATES = 2000
VERSION = "cnn-threshold-source-specificity-v1"
GRID = tuple(i / 1000 for i in range(1001))


def load_tta(root):
    path = root / "docs/evidence/guarded_tta_freeze.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record["reference_sha256"] != REFERENCE_SHA256 or record["threshold"] != REFERENCE_THRESHOLD
            or record["code_sha256"] != sha(root / "guarded_tta_study.py")):
        raise ValueError("Previous CNN configuration differs from its frozen record.")
    choice = record["models"][CNN]["candidate"]
    return {"views": choice["views"], "weight": choice["weight"]}, sha(path)


def predict(reference, images, choice):
    baseline = score_models(reference, images)[CNN]
    variants = view_logits(reference, images, choice["views"])
    averaged = np.mean([variants[key][CNN] for key in choice["views"]], axis=0)
    return baseline, blend(baseline, averaged, choice["weight"])


def decision_row(labels, scores, cutoff):
    alert = scores >= cutoff
    tn, fp = int((~alert[labels == 0]).sum()), int(alert[labels == 0].sum())
    row = {"threshold": cutoff, "true_negative": tn, "false_positive": fp,
           "specificity": tn / (tn + fp)}
    if labels.any():
        fn, tp = int((~alert[labels == 1]).sum()), int(alert[labels == 1].sum())
        row.update({"false_negative": fn, "true_positive": tp, "sensitivity": tp / (tp + fn),
                    "balanced_accuracy": (row["specificity"] + tp / (tp + fn)) / 2})
    return row


def choose_cutoff(labels, baseline, averaged):
    reference_row = decision_row(labels, baseline, REFERENCE_THRESHOLD)
    average_row = decision_row(labels, averaged, REFERENCE_THRESHOLD)
    minimum_tn = max(reference_row["true_negative"], average_row["true_negative"])
    admissible = []
    for cutoff in GRID:
        row = decision_row(labels, averaged, cutoff)
        if row["true_negative"] >= minimum_tn:
            admissible.append(row)
    selected = max(admissible, key=lambda row: (row["true_positive"], -row["threshold"]))
    return reference_row, average_row, selected, len(admissible)


def develop(args, root):
    if args.freeze.exists():
        raise ValueError("Freeze record already exists.")
    choice, prior_sha = load_tta(root)
    reference, _ = frozen_artifact(args.reference, REFERENCE_SHA256)
    pixels, labels, keys = load_dataset(args.data, offline=True, splits=("train", "val"))
    mask = eligible_validation(keys, labels)
    x, y = pixels["val"][mask], labels["val"][mask]
    raw, combined = predict(reference, x, choice)
    ref, prior, selected, count = choose_cutoff(y, raw, combined)
    atomic_json(args.freeze, {
        "revision": VERSION, "code_sha256": sha(Path(__file__)), "reference_sha256": REFERENCE_SHA256,
        "tta_freeze_sha256": prior_sha, "dataset_md5": DATA_MD5, "seed": SEED, "configuration": choice,
        "grid": {"minimum": 0, "maximum": 1, "step": .001},
        "rule": "Maximize validation true positives subject to at least as many true negatives as both original and averaged CNNs at 0.50. Break ties with the smallest threshold.",
        "admissible_cutoffs": count, "validation": {"normal": int((y == 0).sum()), "pneumonia": int(y.sum()),
                                                   "reference": ref, "averaged_050": prior, "selected": selected},
    })
    print(f"Frozen source-only cutoff {selected['threshold']:.3f} with "
          f"{selected['true_negative']}/{int((y == 0).sum())} validation normal images correct.", flush=True)


def paired(labels, first, second, first_cutoff, second_cutoff):
    rng = np.random.default_rng(SEED)
    start = ((first >= first_cutoff) == labels).astype(np.int8)
    end = ((second >= second_cutoff) == labels).astype(np.int8)
    change = end - start
    results = {}
    for id_, key in ((0, "specificity"), (1, "sensitivity")):
        group = change[labels == id_]
        if len(group):
            estimates = rng.choice(group, size=(REPLICATES, len(group)), replace=True).mean(axis=1)
            results[key] = {"delta": float(group.mean()), "net_correct": int(group.sum()),
                            "interval_95": np.quantile(estimates, [.025, .975]).tolist()}
    return results


def evaluate(args, root):
    if args.output.exists():
        raise ValueError("Evaluation output already exists.")
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    choice, prior_sha = load_tta(root)
    if (freeze["revision"] != VERSION or freeze["code_sha256"] != sha(Path(__file__))
            or freeze["reference_sha256"] != REFERENCE_SHA256 or freeze["tta_freeze_sha256"] != prior_sha
            or freeze["configuration"] != choice):
        raise ValueError("Frozen threshold configuration or code has changed.")
    original = freeze["validation"]["reference"]
    fixed = freeze["validation"]["averaged_050"]
    selected = freeze["validation"]["selected"]
    cutoff = selected["threshold"]
    if cutoff not in GRID or selected["true_negative"] < max(original["true_negative"], fixed["true_negative"]):
        raise ValueError("Frozen threshold fails its source-validation specificity condition.")
    reference, _ = frozen_artifact(args.reference, REFERENCE_SHA256)
    directory = root / "docs/evidence"
    reports = {site: json.loads((directory / filename).read_text(encoding="utf-8")) for site, filename in
               zip(SITES, ("hwcmc_external_metrics.json", "bdcxr_external_metrics.json", "npa_normal_metrics.json"))}
    prior = json.loads((directory / "guarded_tta_results.json").read_text(encoding="utf-8"))
    if prior["freeze"]["models"][CNN]["candidate"]["views"] != choice["views"]:
        raise ValueError("Published averaged baseline does not use the frozen CNN configuration.")
    rows = {}
    for site, (raw, y, _) in cohorts(args, reports).items():
        print(f"Evaluating {site}: {len(y)} verified images.", flush=True)
        scores, combined = predict(reference, raw.astype(np.float32) / 255, choice)
        first = decision_row(y, scores, REFERENCE_THRESHOLD)
        base = decision_row(y, combined, REFERENCE_THRESHOLD)
        earlier = prior["sites"][site]["models"][CNN]
        for observed, recorded in ((first, earlier["before"]), (base, earlier["after"])):
            if (observed["specificity"] != recorded["specificity"]
                    or observed.get("sensitivity") != recorded.get("sensitivity")):
                raise ValueError(f"{site} does not reproduce the published baseline.")
        rows[site] = {"normal": int((y == 0).sum()), "pneumonia": int(y.sum()),
                      "reference": first, "averaged_050": base, "selected": decision_row(y, combined, cutoff),
                      "delta_vs_reference": paired(y, scores, combined, REFERENCE_THRESHOLD, cutoff),
                      "delta_vs_averaged_050": paired(y, combined, combined, REFERENCE_THRESHOLD, cutoff)}
    targets = {}
    for key, delta in (("reference", "delta_vs_reference"), ("averaged_050", "delta_vs_averaged_050")):
        targets[key] = {"better_hwcmc_sensitivity": rows["HWCMC"][delta]["sensitivity"]["delta"] > 0,
                        "preserved_bdcxr_sensitivity": rows["BDCXR"][delta]["sensitivity"]["delta"] >= 0,
                        "preserved_specificity_everywhere": all(rows[site][delta]["specificity"]["delta"] >= 0 for site in SITES)}
    atomic_json(args.output, {"freeze": freeze, "sites": rows, "targets": targets, "bootstrap": {"replicates": REPLICATES,
                                                                                               "seed": SEED}})
    print(f"Frozen evaluation saved to {args.output}.", flush=True)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("develop", "evaluate"):
        sub = commands.add_parser(command)
        sub.add_argument("--freeze", type=Path, required=True)
        sub.add_argument("--data", type=Path, default=root / "data/pneumoniamnist.npz")
        sub.add_argument("--reference", type=Path, default=root / "docs/evidence/model.npz")
        if command == "evaluate":
            for name in ("hwcmc", "bdcxr", "npa", "output"):
                sub.add_argument(f"--{name}", type=Path, required=True)
            sub.add_argument("--tar", default="tar")
    args = parser.parse_args()
    set_seed(SEED, 2)
    try:
        with threadpool_limits(limits=2):
            (develop if args.command == "develop" else evaluate)(args, root)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()


