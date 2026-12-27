import argparse
import hashlib
import io
import math
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.metrics import confusion_matrix
import torch
from threadpoolctl import threadpool_limits

from data import DATA_MD5, load_dataset
from models import CNN, LOGISTIC, REFERENCE_REVISION, REFERENCE_SHA256, REFERENCE_THRESHOLD, load_artifact, model_thresholds, score_models

FIELDS = {"balanced_accuracy": "Balanced accuracy", "sensitivity": "Sensitivity", "specificity": "Specificity"}


def verify_reference_run(run, dataset):
    report = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    model_bytes = (run / "model.npz").read_bytes()
    models, metadata = load_artifact(io.BytesIO(model_bytes))
    expected = {"dataset_md5": DATA_MD5, "seed": 42, "smoke": False,
                "threshold": REFERENCE_THRESHOLD, "model_revision": REFERENCE_REVISION}
    if any(report.get(key) != value or metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("The public demo requires the canonical seed-42 reference run.")
    if metadata.get("checkpoint") != report.get("checkpoint"):
        raise ValueError("Model checkpoint metadata does not match the metrics report.")
    thresholds = model_thresholds(metadata)
    if thresholds[CNN] != REFERENCE_THRESHOLD:
        raise ValueError("The public demo requires the shared 0.50 threshold.")

    images, labels, _ = load_dataset(dataset, offline=True, splits=("test",))
    official_labels = labels["test"]
    with np.load(run / "test_scores.npz", allow_pickle=False) as stored:
        target, logistic, cnn = [stored[key] for key in ("labels", "logistic", "cnn")]
    saved_scores = {LOGISTIC: logistic, CNN: cnn}
    if not np.array_equal(target, official_labels):
        raise ValueError("Saved scores do not match the labelled test split.")
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        actual_scores = score_models(models, images["test"])
    for name, stored in saved_scores.items():
        if stored.shape != official_labels.shape or stored.dtype.kind != "f" or not np.isfinite(stored).all() or np.any((stored < 0) | (stored > 1)):
            raise ValueError(f"Invalid saved test scores for {name}.")
        cutoff = thresholds[name]
        prediction = stored >= cutoff
        if not np.allclose(stored, actual_scores[name], rtol=0, atol=1e-6) or not np.array_equal(prediction, actual_scores[name] >= cutoff):
            raise ValueError(f"Saved scores do not match the frozen model for {name}.")
        matrix = confusion_matrix(official_labels, prediction, labels=[0, 1])
        tn, fp, fn, tp = matrix.ravel()
        sensitivity, specificity = tp / (tp + fn), tn / (tn + fp)
        computed = {"balanced_accuracy": (sensitivity + specificity) / 2, "sensitivity": sensitivity, "specificity": specificity}
        if matrix.tolist() != report["test_confusion_matrices"][name] or any(
            not math.isclose(computed[key], report["test_metrics"][name][field], rel_tol=0, abs_tol=1e-10)
            for key, field in FIELDS.items()
        ):
            raise ValueError(f"Reported metrics do not match the frozen predictions for {name}.")


def write_browser_weights(demo, model_path):
    model_bytes = model_path.read_bytes()
    fingerprint = hashlib.sha256(model_bytes).hexdigest()
    model, metadata = load_artifact(io.BytesIO(model_bytes))
    thresholds = model_thresholds(metadata)
    if (metadata.get("model_revision") != REFERENCE_REVISION or metadata.get("smoke") is not False
            or metadata.get("seed") != 42 or metadata.get("dataset_md5") != DATA_MD5
            or thresholds != {LOGISTIC: REFERENCE_THRESHOLD, CNN: REFERENCE_THRESHOLD}
            or fingerprint != REFERENCE_SHA256):
        raise ValueError("Browser export requires the canonical seed-42 reference, checksum and 0.50 thresholds.")
    coef, intercept, network = model
    payload = {"logistic": coef.tolist(), "intercept": intercept, "threshold": thresholds[LOGISTIC]}
    payload["model_sha256"] = fingerprint
    payload.update({key: tensor.flatten().tolist() for key, tensor in network.state_dict().items()})
    demo.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=demo, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write("globalThis.XRAY_WEIGHTS = " + json.dumps(payload, separators=(",", ":"), allow_nan=False) + ";\n")
        temporary.replace(demo / "weights.js")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Export browser model weights from a frozen reference run.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=root / "docs/demo")
    parser.add_argument("--verify-run", action="store_true", help="Verify a full training output without exporting weights.")
    args = parser.parse_args()
    try:
        if args.verify_run:
            verify_reference_run(args.run_dir, root / "data/pneumoniamnist.npz")
            print(f"Verified reference scores and metrics in {args.run_dir}.")
            return
        write_browser_weights(args.output_dir, args.run_dir / "model.npz")
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Exported frozen model weights to {args.output_dir}.")


if __name__ == "__main__":
    main()
