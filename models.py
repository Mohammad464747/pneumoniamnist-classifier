import json
import random
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

LOGISTIC = "Logistic regression"
CNN = "Small CNN"
REFERENCE_THRESHOLD = 0.50
REFERENCE_REVISION = "official-reference-v1"
REFERENCE_SHA256 = "06816b96a8151ef1d29474711d4ef78e49071ea82060d8148cdb0f2ac1107d34"


def set_seed(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def build_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 7 * 7, 1),
    )


def cnn_scores(cnn, images):
    if not len(images):
        return np.empty(0, dtype=np.float32)
    cnn.eval()
    with torch.inference_mode():
        batches = torch.from_numpy(images).unsqueeze(1).split(256)
        return torch.cat([cnn(batch).flatten().sigmoid() for batch in batches]).numpy()


def fit_reference(train_images, train_labels):
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    return model.fit(train_images.reshape(len(train_images), -1), train_labels)


def fit_cnn(train_images, train_labels, validation_images, validation_labels, seed, epochs, positive_weight=None):
    start = perf_counter()
    cnn = build_cnn()
    inputs = torch.from_numpy(train_images).unsqueeze(1)
    targets = torch.from_numpy(train_labels.astype(np.float32))
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(cnn.parameters(), lr=0.001)
    weight = None if positive_weight is None else torch.tensor(positive_weight, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight)
    best_score = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        cnn.train()
        loss_sum = 0.0
        for batch_images, batch_labels in loader:
            optimizer.zero_grad()
            loss = criterion(cnn(batch_images).flatten(), batch_labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch_labels)
        predictions = (cnn_scores(cnn, validation_images) >= REFERENCE_THRESHOLD).astype(int)
        score = balanced_accuracy_score(validation_labels, predictions)
        history.append({"epoch": epoch, "train_loss": loss_sum / len(train_labels), "balanced_accuracy": score})
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_weights = {key: value.detach().clone() for key, value in cnn.state_dict().items()}
    cnn.load_state_dict(best_weights)
    return cnn, {"epoch": best_epoch, "balanced_accuracy": best_score, "images": len(validation_labels)}, history, perf_counter() - start


def score_models(models, images):
    if images.ndim != 3 or images.shape[1:] != (28, 28) or images.dtype != np.float32:
        raise ValueError("Expected an array of normalized float32 28 by 28 images.")
    if not np.isfinite(images).all() or np.any((images < 0) | (images > 1)):
        raise ValueError("Image pixels must be finite and between 0 and 1.")
    coef, intercept, cnn = models
    flat = images.reshape(len(images), 784)
    return {LOGISTIC: expit(flat @ coef + intercept), CNN: cnn_scores(cnn, images)}


def save_artifact(path, logistic, cnn, metadata):
    state = {f"cnn_{key}": value.detach().cpu().numpy() for key, value in cnn.state_dict().items()}
    np.savez_compressed(path, logistic_coef=logistic.coef_[0], logistic_intercept=logistic.intercept_[0],
                        metadata=np.array(json.dumps({**metadata, "format_version": 1})), **state)


def model_thresholds(metadata):
    reference = metadata.get("threshold")
    thresholds = {LOGISTIC: reference, CNN: metadata.get("cnn_threshold", reference)}
    for name, threshold in thresholds.items():
        if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
            raise ValueError(f"Invalid model threshold for {name}.")
    return thresholds


def load_artifact(path):
    try:
        saved = np.load(path, allow_pickle=False)
    except (OSError, ValueError, BadZipFile) as error:
        raise ValueError(f"Unable to read an NPZ model artifact: {error}") from error
    if not isinstance(saved, np.lib.npyio.NpzFile):
        raise ValueError("Expected an NPZ model artifact.")
    try:
        with saved:
            metadata = json.loads(saved["metadata"].item())
            if not isinstance(metadata, dict) or type(metadata.get("format_version")) is not int or metadata["format_version"] != 1:
                raise ValueError("Unsupported model artifact version.")
            model_thresholds(metadata)
            coef = saved["logistic_coef"]
            intercept = saved["logistic_intercept"].item()
            if coef.shape != (784,) or coef.dtype.kind not in "fi" or type(intercept) not in (float, int) or not np.isfinite(coef).all() or not np.isfinite(intercept):
                raise ValueError("Invalid logistic regression artifact.")
            cnn = build_cnn()
            state = {}
            for key, expected in cnn.state_dict().items():
                weights = saved[f"cnn_{key}"]
                if weights.shape != tuple(expected.shape) or weights.dtype != np.float32 or not np.isfinite(weights).all():
                    raise ValueError(f"Invalid CNN artifact tensor: {key}")
                state[key] = torch.from_numpy(weights.copy())
            cnn.load_state_dict(state)
            return (coef, intercept, cnn), metadata
    except BadZipFile as error:
        raise ValueError(f"Unable to read an NPZ model artifact: {error}") from error
