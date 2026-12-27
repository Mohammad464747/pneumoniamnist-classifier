import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from data import DATA_MD5, eligible_validation, load_dataset
from external_eval import atomic_json
from models import CNN, LOGISTIC, REFERENCE_SHA256, REFERENCE_THRESHOLD, score_models, set_seed
from source_contrast_study import SITES, cohorts, frozen_artifact, paired_delta, summarize_scores
from transfer_study import distort, rates, sha

REVISION = "source-guarded-tta-v1"
MODELS = (LOGISTIC, CNN)
BLENDS = (.15, .30, .50, .70)
GUARD = .01
SEED = 42
VIEWS = {
    "brighten": (.78, 1, 0, 0, 0, 0),
    "darken": (1.28, 1, 0, 0, 0, 0),
    "soft_contrast": (1, .82, .09, 0, 0, 0),
    "center_crop": (1, 1, 0, 1, 0, 0),
    "mirror": None,
}
VIEW_GROUPS = {
    "mirror": ("mirror",),
    "brighten": ("brighten",),
    "exposure_pair": ("brighten", "darken"),
    "exposure_and_mirror": ("brighten", "darken", "mirror"),
    "contrast_and_crop": ("soft_contrast", "center_crop"),
    "all_views": tuple(VIEWS),
}
STRESS = {
    "lower_exposure": (1.28, .85, .01, 0, 0, 0),
    "higher_exposure": (.79, 1.08, .02, 0, 0, 0),
    "lower_contrast": (1, .72, .14, 0, 0, 0),
    "crop_and_offset": (1.06, 1, 0, 2, 1, -1),
}


def as_logits(scores):
    return logit(np.clip(np.asarray(scores, dtype=np.float64), 1e-7, 1 - 1e-7))


def view_logits(reference, images, views):
    transformed = {}
    for name in views:
        profile = VIEWS[name]
        view = np.ascontiguousarray(images[:, :, ::-1]) if profile is None else distort(images, profile)
        transformed[name] = {model: as_logits(p) for model, p in score_models(reference, view).items()}
    return transformed


def blend(raw, auxiliary, weight):
    return expit((1 - weight) * as_logits(raw) + weight * auxiliary)


def candidate_data(labels, scores):
    measurements = {name: rates(labels, values, REFERENCE_THRESHOLD) for name, values in scores.items()}
    stress_rows = [measurements[key] for key in STRESS]
    return {
        "clean": measurements["clean"], "stress": {key: measurements[key] for key in STRESS},
        "stress_min_sensitivity": min(row["sensitivity"] for row in stress_rows),
        "stress_mean_sensitivity": float(np.mean([row["sensitivity"] for row in stress_rows])),
        "stress_mean_specificity": float(np.mean([row["specificity"] for row in stress_rows])),
        "stress_mean_balanced_accuracy": float(np.mean([row["balanced_accuracy"] for row in stress_rows])),
    }


def meets_guard(candidate, base):
    return all(candidate["clean"][key] >= base["clean"][key] - GUARD for key in ("sensitivity", "specificity")) and all(
        candidate[key] >= base[key] - GUARD for key in ("stress_mean_sensitivity", "stress_mean_specificity")
    )


def select(candidates, baseline):
    def rank(item):
        return (item["validation"]["stress_min_sensitivity"], item["validation"]["stress_mean_balanced_accuracy"],
                item["validation"]["clean"]["balanced_accuracy"], -item["weight"])

    accepted = [item for item in candidates if meets_guard(item["validation"], baseline)]
    if accepted:
        selected = max(accepted, key=rank)
    else:
        selected = max(candidates, key=lambda item: (min(
            item["validation"]["clean"]["sensitivity"] - baseline["clean"]["sensitivity"],
            item["validation"]["clean"]["specificity"] - baseline["clean"]["specificity"],
            item["validation"]["stress_mean_sensitivity"] - baseline["stress_mean_sensitivity"],
            item["validation"]["stress_mean_specificity"] - baseline["stress_mean_specificity"]), *rank(item)))
    return {**selected, "passed_source_guard": bool(accepted), "passing_configurations": len(accepted)}


def develop(args):
    reference, _ = frozen_artifact(args.reference, REFERENCE_SHA256)
    images, labels, keys = load_dataset(args.data, offline=True, splits=("train", "val"))
    mask = eligible_validation(keys, labels)
    val, y = images["val"][mask], labels["val"][mask]
    scenarios = {"clean": val, **{name: distort(val, profile) for name, profile in STRESS.items()}}
    base = {name: score_models(reference, view) for name, view in scenarios.items()}
    extra = {name: view_logits(reference, view, VIEWS) for name, view in scenarios.items()}
    selections = {}
    for model in MODELS:
        baseline = candidate_data(y, {name: outputs[model] for name, outputs in base.items()})
        candidates = []
        for group, views in VIEW_GROUPS.items():
            logits = {name: np.mean([extra[name][part][model] for part in views], axis=0) for name in scenarios}
            for weight in BLENDS:
                scores = {name: blend(base[name][model], logits[name], weight) for name in scenarios}
                candidates.append({"group": group, "views": views, "weight": weight,
                                   "validation": candidate_data(y, scores)})
        selections[model] = {"reference_validation": baseline, "candidate": select(candidates, baseline),
                             "configurations_evaluated": len(candidates)}
    atomic_json(args.freeze, {
        "revision": REVISION, "code_sha256": sha(Path(__file__)), "reference_sha256": REFERENCE_SHA256,
        "dataset_md5": DATA_MD5, "threshold": REFERENCE_THRESHOLD, "seed": SEED, "guard_margin": GUARD,
        "validation_n": len(y), "source_stress_profiles": STRESS, "blend_grid": BLENDS,
        "selection_rule": "Guard clean sensitivity and specificity and mean stress sensitivity and specificity within 1 point of reference. Rank passing candidates by minimum stress sensitivity, then mean stress balanced accuracy, clean balanced accuracy and smaller blend. If none pass, preserve the closest candidate for exploratory evaluation.",
        "models": selections,
    })
    for model in MODELS:
        choice = selections[model]["candidate"]
        print(model, choice["group"], choice["weight"], "guard", choice["passed_source_guard"], flush=True)


def evaluate(args):
    if args.output.exists():
        raise ValueError("Evaluation output already exists.")
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    if (freeze["revision"] != REVISION or freeze["code_sha256"] != sha(Path(__file__))
            or freeze["reference_sha256"] != REFERENCE_SHA256 or freeze["threshold"] != REFERENCE_THRESHOLD):
        raise ValueError("The frozen validation protocol or model differs.")
    reference, _ = frozen_artifact(args.reference, REFERENCE_SHA256)
    directory = Path(__file__).resolve().parent / "docs/evidence"
    reports = {site: json.loads((directory / filename).read_text(encoding="utf-8")) for site, filename in
               zip(SITES, ("hwcmc_external_metrics.json", "bdcxr_external_metrics.json", "npa_normal_metrics.json"))}
    configs = {model: freeze["models"][model]["candidate"] for model in MODELS}
    needed = {view for row in configs.values() for view in row["views"]}
    results = {}
    for site, (raw, y, types) in cohorts(args, reports).items():
        print(f"Scoring {site}: {len(y)} fingerprint-verified images.", flush=True)
        inputs = raw.astype(np.float32) / 255
        raw_scores = score_models(reference, inputs)
        other = view_logits(reference, inputs, sorted(needed))
        records = {}
        for model in MODELS:
            baseline = summarize_scores(y, raw_scores[model], types)
            published = reports[site]["results"][model]
            if (reports[site]["frozen_model_sha256"] != REFERENCE_SHA256
                    or published["threshold"] != REFERENCE_THRESHOLD or baseline["specificity"] != published["specificity"]
                    or (y.any() and baseline["confusion_matrix"] != published["confusion_matrix"])):
                raise ValueError(f"{site} baseline differs from the published reference for {model}.")
            config = configs[model]
            candidate_scores = blend(raw_scores[model], np.mean([other[view][model] for view in config["views"]], axis=0),
                                     config["weight"])
            records[model] = {"before": baseline, "after": summarize_scores(y, candidate_scores, types),
                              "paired_change": paired_delta(y, raw_scores[model], candidate_scores)}
        results[site] = {"normal": int((y == 0).sum()), "pneumonia": int(y.sum()), "models": records}
    gates = {}
    for model in MODELS:
        gates[model] = {
            "increased_hwcmc_sensitivity": results["HWCMC"]["models"][model]["paired_change"]["sensitivity"]["change"] > 0,
            "preserved_bdcxr_sensitivity": results["BDCXR"]["models"][model]["paired_change"]["sensitivity"]["change"] >= 0,
            "preserved_specificity_on_all_sites": all(results[site]["models"][model]["paired_change"]["specificity"]["change"] >= 0
                                                       for site in SITES),
        }
    atomic_json(args.output, {"threshold": REFERENCE_THRESHOLD, "freeze": freeze, "sites": results, "targets_met": gates})
    print(f"Frozen comparison saved to {args.output}.", flush=True)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("develop", "evaluate"):
        sub = commands.add_parser(command)
        sub.add_argument("--data", type=Path, default=root / "data/pneumoniamnist.npz")
        sub.add_argument("--reference", type=Path, default=root / "docs/evidence/model.npz")
        sub.add_argument("--freeze", type=Path, required=True)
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
