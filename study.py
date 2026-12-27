import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score, brier_score_loss

from data import DATA_MD5, eligible_validation, load_dataset
from models import REFERENCE_THRESHOLD, cnn_scores, fit_cnn, fit_reference, save_artifact, set_seed

SEEDS = (42, 7, 17, 29, 53)
THRESHOLDS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
MIN_GAIN = 0.01
MAX_SENSITIVITY_DROP = 0.01
EPOCHS = 12
METHODS = ("reference", "validation_threshold", "class_weighted")


def metrics(targets, scores, threshold):
    tn, fp, fn, tp = map(int, confusion_matrix(targets, scores >= threshold, labels=[0, 1]).ravel())
    sensitivity, specificity = tp / (tp + fn), tn / (tn + fp)
    return {"balanced_accuracy": (sensitivity + specificity) / 2, "sensitivity": sensitivity,
            "specificity": specificity, "roc_auc": roc_auc_score(targets, scores),
            "average_precision": average_precision_score(targets, scores),
            "brier_score": brier_score_loss(targets, scores), "confusion_matrix": [[tn, fp], [fn, tp]]}


def choose_threshold(labels, scores, baseline_sensitivity):
    candidates = [(cutoff, metrics(labels, scores, cutoff)) for cutoff in THRESHOLDS]
    eligible = [pair for pair in candidates if pair[1]["sensitivity"] >= baseline_sensitivity - MAX_SENSITIVITY_DROP]
    return max(eligible, key=lambda pair: (pair[1]["balanced_accuracy"], -abs(pair[0] - REFERENCE_THRESHOLD), -pair[0]))


def main():
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Compare prespecified CNN variants on eligible development images only.")
    parser.add_argument("--data", type=Path, default=project / "data/pneumoniamnist.npz")
    parser.add_argument("--output-dir", type=Path, default=project / "results/development-study")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.exit(1, f"Error: study output already exists: {args.output_dir}\n")
    images, labels, keys = load_dataset(args.data, offline=True, splits=("train", "val"))
    eligible = eligible_validation(keys, labels)
    train_images, train_labels = images["train"], labels["train"]
    val_images, val_labels = images["val"][eligible], labels["val"][eligible]
    class_counts = np.bincount(train_labels)
    weight = class_counts[0] / class_counts[1]
    rows = []
    frozen = {}
    with threadpool_limits(limits=2):
        for seed in SEEDS:
            set_seed(seed, 2)
            reference, base_checkpoint, _, base_time = fit_cnn(train_images, train_labels, val_images, val_labels, seed, EPOCHS)
            reference_scores = cnn_scores(reference, val_images)
            base_metrics = metrics(val_labels, reference_scores, REFERENCE_THRESHOLD)
            threshold, tuned_metrics = choose_threshold(val_labels, reference_scores, base_metrics["sensitivity"])
            set_seed(seed, 2)
            weighted, weighted_checkpoint, _, weighted_time = fit_cnn(train_images, train_labels, val_images, val_labels, seed, EPOCHS, weight)
            weighted_metrics = metrics(val_labels, cnn_scores(weighted, val_images), REFERENCE_THRESHOLD)
            rows.extend([
                {"seed": seed, "method": "reference", "threshold": REFERENCE_THRESHOLD, "checkpoint": base_checkpoint["epoch"],
                 "fit_seconds": base_time, **base_metrics},
                {"seed": seed, "method": "validation_threshold", "threshold": threshold, "checkpoint": base_checkpoint["epoch"],
                 "fit_seconds": base_time, **tuned_metrics},
                {"seed": seed, "method": "class_weighted", "threshold": REFERENCE_THRESHOLD, "checkpoint": weighted_checkpoint["epoch"],
                 "fit_seconds": weighted_time, **weighted_metrics},
            ])
            if seed == SEEDS[0]:
                frozen = {"reference": (reference, REFERENCE_THRESHOLD), "validation_threshold": (reference, threshold),
                          "class_weighted": (weighted, REFERENCE_THRESHOLD)}
            print(f"Finished validation comparisons for seed {seed}.", flush=True)

    stats = {}
    for method in METHODS:
        group = [row for row in rows if row["method"] == method]
        summary = {}
        for name in ("balanced_accuracy", "sensitivity", "specificity", "roc_auc", "average_precision", "brier_score", "fit_seconds"):
            values = [row[name] for row in group]
            summary[name] = {"mean": float(np.mean(values)), "min": min(values), "max": max(values)}
        stats[method] = summary
    baseline = stats["reference"]
    qualified = []
    for method in METHODS[1:]:
        score, sensitivity = stats[method]["balanced_accuracy"]["mean"], stats[method]["sensitivity"]["mean"]
        if score - baseline["balanced_accuracy"]["mean"] >= MIN_GAIN and sensitivity >= baseline["sensitivity"]["mean"] - MAX_SENSITIVITY_DROP:
            qualified.append(method)
    selected = max(qualified, key=lambda method: stats[method]["balanced_accuracy"]["mean"], default="reference")
    output = {"protocol": "development-only-v1", "dataset_md5": DATA_MD5, "seeds": list(SEEDS),
              "eligible_validation_images": int(eligible.sum()), "threshold_grid": list(THRESHOLDS),
              "min_balanced_accuracy_gain": MIN_GAIN, "max_sensitivity_loss": MAX_SENSITIVITY_DROP,
              "weighted_positive_loss_multiplier": float(weight), "frozen_seed": SEEDS[0],
              "selected_method": selected, "summary": stats, "runs": rows}
    output_dir = args.output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".study-", dir=output_dir.parent) as temporary:
        staged = Path(temporary) / "study"
        staged.mkdir()
        (staged / "validation_study.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
        if selected != "reference":
            cnn, cutoff = frozen[selected]
            logistic = fit_reference(train_images, train_labels)
            save_artifact(staged / "candidate.npz", logistic, cnn,
                          {"threshold": REFERENCE_THRESHOLD, "cnn_threshold": cutoff, "seed": SEEDS[0], "dataset_md5": DATA_MD5,
                           "model_revision": f"development-{selected}-v1", "smoke": False})
        if output_dir.exists():
            parser.exit(1, f"Error: study output already exists: {output_dir}\n")
        staged.rename(output_dir)
    print(f"Selected on development data: {selected}")


if __name__ == "__main__":
    main()
