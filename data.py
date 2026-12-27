from hashlib import md5
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np

DATA_URL = "https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1"
DATA_MD5 = "28209eda62fecd6e6a2d98b1501bb15f"
SPLIT_SIZES = {"train": 4708, "val": 524, "test": 624}


def checksum(path):
    digest = md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_dataset(path, offline=False, splits=("train", "val", "test")):
    path = Path(path)
    if not path.is_file():
        if offline:
            raise ValueError(f"Dataset missing in offline mode: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with urlopen(DATA_URL, timeout=30) as response:
                with NamedTemporaryFile(dir=path.parent, suffix=".download", delete=False) as stream:
                    temporary = Path(stream.name)
                    copyfileobj(response, stream)
            if checksum(temporary) != DATA_MD5:
                raise ValueError("The downloaded dataset checksum does not match the official release.")
            temporary.replace(path)
        except (OSError, URLError) as error:
            raise ValueError(f"Unable to download the official dataset: {error}") from error
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    if checksum(path) != DATA_MD5:
        raise ValueError(f"The dataset checksum does not match the official release: {path}")

    images, labels, keys = {}, {}, {}
    with np.load(path, allow_pickle=False) as data:
        for split in splits:
            count = SPLIT_SIZES[split]
            raw = data[f"{split}_images"]
            target = data[f"{split}_labels"]
            if raw.shape != (count, 28, 28) or raw.dtype != np.uint8:
                raise ValueError(f"Unexpected {split} image shape or dtype.")
            if target.shape not in {(count,), (count, 1)} or target.dtype.kind not in "iu":
                raise ValueError(f"Unexpected {split} label shape or dtype.")
            target = target.ravel()
            if set(target) != {0, 1}:
                raise ValueError(f"Both binary labels are required in the {split} split.")
            keys[split] = [image.tobytes() for image in raw]
            images[split] = raw.astype(np.float32) / 255.0
            labels[split] = target.astype(np.int64)
    return images, labels, keys


def eligible_validation(keys, labels):
    train_keys = set(keys["train"])
    keep = np.array([key not in train_keys for key in keys["val"]], dtype=bool)
    if set(labels["val"][keep]) != {0, 1}:
        raise ValueError("Eligible validation must contain both classes.")
    return keep
