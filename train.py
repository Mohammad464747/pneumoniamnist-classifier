import argparse
import json
import platform
import shutil
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from uuid import uuid4

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve
from threadpoolctl import threadpool_info, threadpool_limits

from data import DATA_MD5, eligible_validation, load_dataset
from models import CNN, LOGISTIC, REFERENCE_REVISION, REFERENCE_THRESHOLD, cnn_scores, fit_cnn, fit_reference, save_artifact, set_seed
from study import metrics

CLASSES = ("Normal", "Pneumonia")
COLORS = ("#52657C", "#00756A")


def options():
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train and evaluate two CPU models on PneumoniaMNIST.")
    parser.add_argument("--data", type=Path, default=project / "data/pneumoniamnist.npz")
    parser.add_argument("--output-dir", type=Path, default=project / "results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run one epoch on a small stratified training subset.")
    args = parser.parse_args()
    if args.threads < 1 or not 0 <= args.seed < 2**32:
        parser.error("--threads must be positive and --seed must be in [0, 2^32).")
    return args


def test_audit(keys, labels, predictions, seed):
    train_keys, validation_keys = set(keys["train"]), set(keys["val"])
    unique = {}
    for index, key in enumerate(keys["test"]):
        unique.setdefault(key, index)
    unique_indices = np.array(list(unique.values()))
    correct = {name: (guesses == labels).astype(int) for name, guesses in predictions.items()}
    difference = correct[CNN] - correct[LOGISTIC]
    rng = np.random.default_rng(seed)
    stratum_means = []
    for label in (0, 1):
        indices = unique_indices[labels[unique_indices] == label]
        stratum_means.append(rng.choice(difference[indices], size=(10000, len(indices)), replace=True).mean(axis=1))
    interval = np.percentile(50 * (stratum_means[0] + stratum_means[1]), [2.5, 97.5])
    unique_balanced = {name: float(np.mean([correct[name][unique_indices[labels[unique_indices] == label]].mean()
                                           for label in (0, 1)])) for name in predictions}
    return {
        "exact_train_test_matches": sum(key in train_keys for key in keys["test"]),
        "exact_validation_test_matches": sum(key in validation_keys for key in keys["test"]),
        "unique_test_images": len(unique_indices),
        "unique_test_balanced_accuracy": unique_balanced,
        "gap_95_percent_interval_percentage_points": interval.tolist(),
    }


def plot_matrices(matrices, destination):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    maximum = max(np.max(matrix) for matrix in matrices.values())
    for axis, (name, matrix) in zip(axes, matrices.items()):
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
        axis.set(xticks=[0, 1], xticklabels=CLASSES, yticks=[0, 1], yticklabels=CLASSES,
                 xlabel="Predicted label", ylabel="Dataset label", title=name)
        for (row, col), value in np.ndenumerate(matrix):
            axis.text(col, row, str(value), ha="center", va="center", fontsize=15,
                      color="white" if value > maximum / 2 else "#152433")
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def plot_cases(images, targets, scores, predictions, destination):
    cases = []
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.5), layout="constrained")
    for axis, (kind, actual, predicted) in zip(axes, [("False positive", 0, 1), ("False negative", 1, 0)]):
        indices = np.flatnonzero((targets == actual) & (predictions[CNN] == predicted))
        if not indices.size:
            kind = f"Borderline correct {CLASSES[actual]}"
            indices = np.flatnonzero(targets == actual)
        index = int(indices[np.argmin(np.abs(scores[CNN][indices] - REFERENCE_THRESHOLD))])
        cases.append({"Error": kind, "Test index (0-based)": index, "Dataset label": CLASSES[actual],
                      "CNN prediction": CLASSES[predictions[CNN][index]], "CNN P(pneumonia)": float(scores[CNN][index]),
                      "Logistic prediction": CLASSES[predictions[LOGISTIC][index]],
                      "Logistic P(pneumonia)": float(scores[LOGISTIC][index])})
        axis.imshow(images[index], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axis.set_title(f"{kind}, test image {index}")
        axis.set_xlabel(f"Label {CLASSES[actual]}  •  CNN {CLASSES[predictions[CNN][index]]}\n"
                        f"Score {scores[CNN][index]:.4f} at threshold {REFERENCE_THRESHOLD:.2f}")
        axis.set(xticks=[], yticks=[])
    fig.savefig(destination, dpi=150)
    plt.close(fig)
    return cases


def plot_diagnostics(targets, scores, destination):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4), layout="constrained")
    axes[0].plot([0, 1], [0, 1], linestyle=":", color="#82909D")
    axes[1].axhline(targets.mean(), linestyle=":", color="#82909D")
    axes[2].plot([0, 1], [0, 1], linestyle=":", color="#82909D")
    for color, (name, values) in zip(COLORS, scores.items()):
        false_positive, true_positive, _ = roc_curve(targets, values)
        precision, recall, _ = precision_recall_curve(targets, values)
        observed, expected = calibration_curve(targets, values, n_bins=8, strategy="quantile")
        axes[0].plot(false_positive, true_positive, color=color, label=name)
        axes[1].plot(recall, precision, color=color)
        axes[2].plot(expected, observed, marker="o", markersize=3, color=color)
    axes[0].set(title="ROC", xlabel="False positive rate", ylabel="Sensitivity")
    axes[1].set(title="Precision–recall", xlabel="Recall", ylabel="Precision")
    axes[2].set(title="Calibration by score bin", xlabel="Mean model score", ylabel="Observed fraction positive")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    for axis in axes:
        axis.set(xlim=(0, 1), ylim=(0, 1.02))
        axis.grid(alpha=0.15)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def generate_results(args, stage):
    set_seed(args.seed, args.threads)
    images, labels, keys = load_dataset(args.data, args.offline)
    keep = eligible_validation(keys, labels)
    train_images, train_labels = images["train"], labels["train"]
    if args.smoke:
        print("Smoke run with 128 training images. Published metrics require the full run.")
        indices = np.concatenate([np.flatnonzero(train_labels == label)[:64] for label in (0, 1)])
        train_images, train_labels = train_images[indices], train_labels[indices]
    counts = {split: np.bincount(target, minlength=2).tolist() for split, target in labels.items()}
    print(pd.DataFrame.from_dict(counts, orient="index", columns=CLASSES).to_string())
    print(f"Excluded from checkpoint scoring: {(~keep).sum()} validation copies.")
    start = perf_counter()
    logistic = fit_reference(train_images, train_labels)
    logistic_seconds = perf_counter() - start
    cnn, checkpoint, history, cnn_seconds = fit_cnn(train_images, train_labels, images["val"][keep], labels["val"][keep],
                                                     args.seed, epochs=1 if args.smoke else 12)
    targets = labels["test"]
    score_start = perf_counter()
    scores = {LOGISTIC: logistic.predict_proba(images["test"].reshape(len(targets), -1))[:, 1],
              CNN: cnn_scores(cnn, images["test"])}
    test_score_seconds = perf_counter() - score_start
    predictions = {name: (score >= REFERENCE_THRESHOLD).astype(int) for name, score in scores.items()}
    evaluations = {name: metrics(targets, score, REFERENCE_THRESHOLD) for name, score in scores.items()}
    matrices = {name: value["confusion_matrix"] for name, value in evaluations.items()}
    public_metrics = {name: {"Balanced accuracy": val["balanced_accuracy"], "Sensitivity": val["sensitivity"],
                             "Specificity": val["specificity"]} for name, val in evaluations.items()}
    print(pd.DataFrame.from_dict(public_metrics, orient="index").to_string(float_format=lambda x: f"{x:.2%}"))
    plot_matrices({name: np.asarray(matrix) for name, matrix in matrices.items()}, stage / "confusion_matrices.png")
    cases = plot_cases(images["test"], targets, scores, predictions, stage / "example_errors.png")
    plot_diagnostics(targets, scores, stage / "diagnostics.png")

    mode = "smoke" if args.smoke else "reference"
    revision = REFERENCE_REVISION if not args.smoke and args.seed == 42 else f"{mode}-seed-{args.seed}-v1"
    metadata = {"model_revision": revision, "dataset_md5": DATA_MD5, "seed": args.seed, "smoke": args.smoke,
                "threshold": REFERENCE_THRESHOLD, "checkpoint": checkpoint}
    save_artifact(stage / "model.npz", logistic, cnn, metadata)
    np.savez_compressed(stage / "test_scores.npz", labels=targets, logistic=scores[LOGISTIC], cnn=scores[CNN])
    result = {**metadata, "threads": args.threads, "native_threadpools": [{key: pool[key] for key in ("user_api", "internal_api", "num_threads")}
                                                                  for pool in threadpool_info()],
              "split_counts_normal_then_pneumonia": counts,
              "validation_excluded": int((~keep).sum()), "training_images_used": len(train_images),
              "official_test_images": len(targets), "test_metrics": public_metrics, "test_confusion_matrices": matrices,
              "test_diagnostics": evaluations, "test_examples": cases, "training_history": history,
              "observed_gap_percentage_points": 100 * (evaluations[CNN]["balanced_accuracy"] - evaluations[LOGISTIC]["balanced_accuracy"]),
              "timing_seconds": {"fit_logistic": logistic_seconds, "fit_cnn_with_validation": cnn_seconds, "score_full_test": test_score_seconds},
              "environment": {"python": platform.python_version(), "platform": platform.system(),
                              **{name: version(name) for name in ("numpy", "pandas", "matplotlib", "scikit-learn", "scipy", "torch")}},
              **test_audit(keys, targets, predictions, args.seed)}
    (stage / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main():
    args = options()
    requested = args.output_dir.resolve()
    try:
        if requested.is_file():
            raise ValueError(f"Output path is a file: {requested}")
        requested.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(mkdtemp(prefix=".training-", dir=requested.parent))
        try:
            with threadpool_limits(limits=args.threads):
                generate_results(args, staging)
            if requested.is_file():
                raise ValueError(f"Output path is a file: {requested}")
            if requested.exists():
                destination = requested / f"run-{uuid4().hex[:12]}"
            else:
                destination = requested
            try:
                staging.rename(destination)
            except OSError:
                if destination != requested or not requested.is_dir():
                    raise
                destination = requested / f"run-{uuid4().hex[:12]}"
                staging.rename(destination)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Results saved to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
