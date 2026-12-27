import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import DATA_MD5, load_dataset
from models import load_artifact, model_thresholds, score_models

CLASSES = ("Normal", "Pneumonia")


def main():
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Score a bundled PneumoniaMNIST example with a saved model.")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--data", type=Path, default=project / "data/pneumoniamnist.npz")
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        images, labels, _ = load_dataset(args.data, offline=True, splits=("test",))
        if not 0 <= args.index < len(labels["test"]):
            raise ValueError(f"Example index must be between 0 and {len(labels['test']) - 1}.")
        models, metadata = load_artifact(args.model)
        if metadata.get("dataset_md5") != DATA_MD5:
            raise ValueError("Model dataset fingerprint does not match this project.")
        result = {}
        image = np.ascontiguousarray(images["test"][[args.index]])
        thresholds = model_thresholds(metadata)
        for name, score in score_models(models, image).items():
            cutoff = thresholds[name]
            probability = float(score[0])
            result[name] = {"score": probability, "threshold": cutoff, "prediction": CLASSES[int(probability >= cutoff)]}
        print(json.dumps({"test_index": args.index, "dataset_label": CLASSES[int(labels["test"][args.index])],
                          "model_revision": metadata["model_revision"], "smoke": metadata["smoke"],
                          "models": result}, indent=2))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
