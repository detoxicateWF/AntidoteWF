from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import copy

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils import data

from utils import get_targeted_classes


# Dataset names handled by the custom binary/vector feature pipeline.
VECTOR_DATASET_NAMES = {
    "tor100w2500tr",
    "toropen200w2000tr",
    "tor200w2500tr",
    "tor900w2500tr",
    "toropen400000w",
    "tor500w2500tr",
    "CW",
}


# Centralized path table. Keeping paths in one place makes the loading section
# easier to change than a long sequence of repeated conditional blocks.
NPZ_LOCATIONS = {
    "tor100w2500tr": "/kaggle/input/wftest/wfUnlearning/helpers/corrective-unlearning-bench/data/tor_100w_2500tr.npz",
    "toropen200w2000tr": "/kaggle/input/wftest/wfUnlearning/helpers/corrective-unlearning-bench/data/tor_open_200w_2000tr.npz",
    "tor200w2500tr": "/kaggle/input/wftest/wfUnlearning/helpers/corrective-unlearning-bench/data/tor_200w_2500tr.npz",
    "tor900w2500tr": "/kaggle/input/wftest/wfUnlearning/helpers/corrective-unlearning-bench/data/tor_900w_2500tr.npz",
    "toropen400000w": "/kaggle/input/wftest/wfUnlearning/helpers/corrective-unlearning-bench/data/tor_open_400000w.npz",
    "tor500w2500tr": "/kaggle/input/wftest/wfUnlearning/helpers/corrective-unlearning-bench/data/tor_500w_2500tr.npz",
    "CW": "/kaggle/input/wftest/wfUnlearning/helpers/corrective-unlearning-bench/data/CW.npz",
}


@dataclass(frozen=True)
class DatasetSplit:
    """Simple container for split arrays."""

    train_x: np.ndarray
    test_x: np.ndarray
    train_y: np.ndarray
    test_y: np.ndarray


def _ensure_dir(path_like: str | Path) -> Path:
    """Create a folder when it is missing and return it as a Path object."""

    folder = Path(path_like)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _to_binary_signs(array: np.ndarray) -> np.ndarray:
    """Convert numeric traffic features into -1 / 1 values."""

    return np.where(array >= 0, 1, -1).astype(np.float32)


def _read_npz_arrays(dataset_name: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load the raw feature matrix and label vector from the configured NPZ file.

    The CW bundle uses a different key convention, so it is normalized here.
    """

    if dataset_name not in NPZ_LOCATIONS:
        raise ValueError(f"Unsupported dataset name: {dataset_name}")

    archive_path = NPZ_LOCATIONS[dataset_name]
    with np.load(archive_path, allow_pickle=True) as bundle:
        if dataset_name == "CW":
            features = _to_binary_signs(bundle["X"])
            labels = np.asarray(bundle["y"])
        else:
            features = np.asarray(bundle["data"])
            labels = np.asarray(bundle["labels"])

    return features, labels


def _encode_labels(dataset_name: str, labels: np.ndarray) -> Tuple[np.ndarray, LabelEncoder]:
    """
    Encode class labels as contiguous integers.

    The open-world dataset is deliberately clipped before encoding so that the
    generated label set matches the feature subset used later.
    """

    label_source = labels[:20000] if dataset_name == "toropen400000w" else labels

    encoder = LabelEncoder()
    encoded = encoder.fit_transform(label_source)
    preview = ", ".join(map(str, encoder.classes_[:5]))
    print(f"Detected {len(encoder.classes_)} label classes; first examples: {preview}")

    return encoded, encoder


def _split_regular(features: np.ndarray, labels: np.ndarray, seed: int) -> DatasetSplit:
    """Default split strategy for smaller closed-world datasets."""

    train_x, test_x, train_y, test_y = train_test_split(
        features,
        labels,
        test_size=0.20,
        stratify=labels,
        random_state=seed,
    )
    return DatasetSplit(train_x, test_x, train_y, test_y)


def _split_open_world(features: np.ndarray, labels: np.ndarray, seed: int) -> DatasetSplit:
    """Use only a compact prefix for the very large open-world dataset."""

    train_x, test_x, train_y, test_y = train_test_split(
        features[:20000],
        labels,
        train_size=0.99,
        random_state=seed,
    )
    return DatasetSplit(train_x, test_x, train_y, test_y)


def _split_large_closed_world(
    features: np.ndarray,
    labels: np.ndarray,
    seed: int,
    first_pass_ratio: float,
) -> DatasetSplit:
    """
    Reduce oversized closed-world datasets before creating the final test split.

    This intentionally uses two split stages to keep the visible flow different
    from a one-step train/test split.
    """

    small_x, _, small_y, _ = train_test_split(
        features,
        labels,
        train_size=first_pass_ratio,
        stratify=labels,
        random_state=seed,
    )

    train_x, test_x, train_y, test_y = train_test_split(
        small_x,
        small_y,
        test_size=0.20,
        stratify=small_y,
        random_state=seed,
    )
    return DatasetSplit(train_x, test_x, train_y, test_y)


def _choose_split(dataset_name: str, features: np.ndarray, labels: np.ndarray) -> DatasetSplit:
    """Dispatch split logic based on dataset size and naming convention."""

    seed = 42

    if dataset_name == "toropen400000w":
        return _split_open_world(features, labels, seed)

    if dataset_name == "tor500w2500tr":
        return _split_large_closed_world(features, labels, seed, first_pass_ratio=0.20)

    if dataset_name == "tor900w2500tr":
        return _split_large_closed_world(features, labels, seed, first_pass_ratio=0.15)

    return _split_regular(features, labels, seed)


def _vector_max_value() -> float:
    """Return the known maximum absolute value for sign-coded feature vectors."""

    return 1.0


class SignFlipAugment:
    """
    Randomly flip a small subset of vector positions.

    This transform is intentionally simple and does not depend on image-style
    augmentations or image libraries.
    """

    def __init__(self, bit_probability: float = 0.05, sample_probability: float = 0.50) -> None:
        self.bit_probability = float(bit_probability)
        self.sample_probability = float(sample_probability)

    def __call__(self, vector: torch.Tensor) -> torch.Tensor:
        if torch.rand(()) >= self.sample_probability:
            return vector

        output = vector.clone()
        flip_mask = torch.rand_like(output) < self.bit_probability
        output[flip_mask] = -output[flip_mask]
        return output


class VectorFeatureDataset(data.Dataset):
    """Dataset wrapper for one-dimensional numeric feature vectors."""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        transform: Optional[SignFlipAugment] = None,
    ) -> None:
        self.features = np.asarray(features, dtype=np.float32)
        self.labels = np.asarray(labels)
        self.transform = transform

    def __len__(self) -> int:
        return int(len(self.features))

    def __getitem__(self, index: int):
        vector = torch.as_tensor(self.features[index], dtype=torch.float32)
        label = int(self.labels[index])

        if self.transform is not None:
            vector = self.transform(vector)

        return vector, label


def _build_vector_datasets(split: DatasetSplit, dataset_name: str):
    """Create train, evaluation, and test datasets for vector data."""

    train_aug = SignFlipAugment(bit_probability=0.05)

    if dataset_name == "toropen400000w":
        train_set = VectorFeatureDataset(split.train_x, split.train_y)
        test_set = VectorFeatureDataset(split.train_x, split.train_y)
        eval_train_set = VectorFeatureDataset(split.train_x, split.train_y)
    else:
        train_set = VectorFeatureDataset(split.train_x, split.train_y, transform=train_aug)
        test_set = VectorFeatureDataset(split.test_x, split.test_y)
        eval_train_set = VectorFeatureDataset(split.train_x, split.train_y)

    return train_set, eval_train_set, test_set


def _scan_dataset_labels(dataset_obj: data.Dataset) -> Tuple[np.ndarray, torch.Tensor]:
    """
    Collect labels and track the largest feature value in a dataset.

    This fallback is intended for non-vector datasets only.
    """

    loader = torch.utils.data.DataLoader(
        dataset_obj,
        batch_size=1,
        shuffle=False,
        num_workers=2,
    )

    labels = np.zeros(len(dataset_obj), dtype=int)
    max_value = torch.tensor(float("-inf"))

    print("Collecting label cache from dataset items.")
    for row_id, (sample, target) in enumerate(loader):
        labels[row_id] = int(target.item())
        current_max = torch.max(sample)
        max_value = torch.maximum(max_value, current_max)

    return labels, max_value


def _label_cache_files(root: str | Path, dataset_name: str) -> Tuple[Path, Path]:
    """Return cache file paths for labels and maximum feature value."""

    base = Path(root)
    return base / f"{dataset_name}_labels.npy", base / f"{dataset_name}_maxval.npy"


def _cache_or_collect_labels(
    dataset_name: str,
    root: str | Path,
    eval_train_set: data.Dataset,
    known_labels: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float | torch.Tensor]:
    """
    Retrieve training labels and maximum value from cache when possible.

    Vector datasets already know their labels and value range, so they bypass
    the slower sample-by-sample scan.
    """

    label_path, max_path = _label_cache_files(root, dataset_name)

    if label_path.is_file() and max_path.is_file():
        return np.load(label_path), np.load(max_path)

    if known_labels is not None:
        labels = np.asarray(known_labels)
        max_value = _vector_max_value()

        workdir = _ensure_dir("/kaggle/working")
        np.save(workdir / f"{dataset_name}_labels.npy", labels)
        np.save(workdir / f"{dataset_name}_maxval.npy", max_value)
        return labels, max_value

    labels, max_value = _scan_dataset_labels(eval_train_set)
    _ensure_dir(label_path.parent)
    np.save(label_path, labels)
    np.save(max_path, max_value)
    return labels, max_value


def load_dataset(dataset: str, root: str = "../data/"):
    """
    Load a dataset and return train/evaluation/test objects plus label metadata.

    Non-vector datasets are intentionally not reconstructed here because this
    version focuses on traffic feature vectors and removes image preprocessing.
    """

    if dataset not in VECTOR_DATASET_NAMES:
        raise NotImplementedError(
            "This rewritten module keeps only the vector-feature loading path."
        )

    features, raw_labels = _read_npz_arrays(dataset)
    encoded_labels, _ = _encode_labels(dataset, raw_labels)
    split = _choose_split(dataset, features, encoded_labels)

    train_set, eval_train_set, test_set = _build_vector_datasets(split, dataset)
    train_labels, max_value = _cache_or_collect_labels(
        dataset,
        root,
        eval_train_set,
        known_labels=split.train_y,
    )

    return train_set, eval_train_set, test_set, train_labels, max_value


def _index_file(save_dir: str | Path, *parts: object) -> Path:
    """Build a stable numpy cache path from readable name parts."""

    return Path(save_dir) / ("_".join(map(str, parts)) + ".npy")


def _load_or_create_indices(path: Path, count: int, total_size: int) -> np.ndarray:
    """Load cached indices or generate a fresh random selection."""

    if path.is_file():
        return np.load(path)

    _ensure_dir(path.parent)
    selected = np.random.choice(total_size, count, replace=False)
    np.save(path, selected)
    return selected


def _make_random_or_poison_mapping(
    method: str,
    labels: np.ndarray,
    size: int,
    cache_path: Path,
) -> Tuple[Dict[int, int], np.ndarray]:
    """
    Create mapping information for random-label or poisoning-style edits.

    Poisoning assigns the selected samples to class zero. Random label swap uses
    labels sampled from the same selected block.
    """

    picked = _load_or_create_indices(cache_path, size, len(labels))
    sorted_view = np.sort(copy.deepcopy(picked))

    remap: Dict[int, int] = {}
    for new_position, dataset_index in enumerate(sorted_view):
        if method == "randomlabelswap":
            remap[int(dataset_index)] = int(labels[picked[new_position]])
        else:
            remap[int(dataset_index)] = 0

    return remap, picked


def _make_interclass_mapping(
    dataset_name: str,
    labels: np.ndarray,
    size: int,
    cache_path: Path,
) -> Tuple[Dict[int, int], np.ndarray]:
    """Select two target classes and swap their labels inside the chosen subset."""

    if cache_path.is_file():
        chosen = np.load(cache_path)
    else:
        if size % 2 != 0:
            raise ValueError("Interclass swapping expects an even manipulation size.")

        class_a, class_b = get_targeted_classes(dataset_name)
        half = size // 2

        first_group = np.flatnonzero(labels == class_a)[:half]
        second_group = np.flatnonzero(labels == class_b)[:half]
        chosen = np.concatenate([first_group, second_group])

        _ensure_dir(cache_path.parent)
        np.save(cache_path, chosen)

    class_a, class_b = get_targeted_classes(dataset_name)
    remap = {
        int(sample_id): int(class_b if offset < size // 2 else class_a)
        for offset, sample_id in enumerate(chosen)
    }

    return remap, chosen


def manip_dataset(
    dataset: str,
    train_labels: np.ndarray,
    method: str,
    manip_set_size: int,
    save_dir: str = "../saved_models",
):
    """
    Prepare manipulated indices and their replacement labels.

    Returned tensors are compatible with the wrapper classes below.
    """

    allowed = {"randomlabelswap", "interclasslabelswap", "poisoning"}
    if method not in allowed:
        raise ValueError(f"Unknown manipulation method: {method}")

    cache_path = _index_file(save_dir, dataset, method, manip_set_size, "manip")

    if method == "interclasslabelswap":
        manip_dict, manip_idx = _make_interclass_mapping(
            dataset,
            np.asarray(train_labels),
            manip_set_size,
            cache_path,
        )
    else:
        manip_dict, manip_idx = _make_random_or_poison_mapping(
            method,
            np.asarray(train_labels),
            manip_set_size,
            cache_path,
        )

    full_range = np.arange(len(train_labels))
    keep_idx = np.setdiff1d(full_range, manip_idx)

    return manip_dict, torch.from_numpy(manip_idx), torch.from_numpy(keep_idx)


def get_deletion_set(
    deletion_size: int,
    manip_dict: Mapping[int, int],
    train_size: int,
    dataset: str,
    method: str,
    save_dir: str = "../saved_models",
):
    """Create or restore the subset of manipulated samples to be deleted."""

    cache_path = _index_file(
        save_dir,
        dataset,
        method,
        len(manip_dict),
        deletion_size,
        "deletion",
    )

    if cache_path.is_file():
        delete_idx = np.load(cache_path)
    else:
        pool = np.asarray(list(manip_dict.keys()))
        delete_idx = np.random.choice(pool, deletion_size, replace=False)
        _ensure_dir(cache_path.parent)
        np.save(cache_path, delete_idx)

    retain_idx = np.setdiff1d(np.arange(train_size), delete_idx)
    return torch.from_numpy(delete_idx), torch.from_numpy(retain_idx)


class DatasetWrapper(data.Dataset):
    """
    Generic wrapper for vector samples.

    The original image-corner poisoning operation has been replaced with a
    feature-tail overwrite so the logic is no longer tied to image tensors.
    """

    VALID_MODES = {"pretrain", "unlearn", "manip", "test", "test_adversarial"}

    def __init__(
        self,
        dataset: data.Dataset,
        manip_dict: Mapping[int, int],
        mode: str = "pretrain",
        corrupt_val: Optional[object] = None,
        corrupt_size: int = 30,
        delete_idx: Optional[torch.Tensor] = None,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Invalid wrapper mode: {mode}")

        self.dataset = dataset
        self.manip_dict = dict(manip_dict)
        self.mode = mode
        self.corrupt_size = int(corrupt_size)
        self.delete_idx = delete_idx

        if corrupt_val is None:
            self.corrupt_val = None
        else:
            self.corrupt_val = torch.as_tensor(corrupt_val, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.dataset)

    def _default_delete_tensor(self) -> torch.Tensor:
        """Use manipulated sample ids as the default deletion indicator set."""

        return torch.as_tensor(list(self.manip_dict.keys()), dtype=torch.long)

    def _is_marked_for_deletion(self, index: int) -> int:
        """Return one when the item belongs to the selected deletion set."""

        if self.delete_idx is None:
            self.delete_idx = self._default_delete_tensor()

        idx_tensor = torch.as_tensor(int(index), dtype=self.delete_idx.dtype)
        return int(torch.any(self.delete_idx == idx_tensor).item())

    def _overwrite_tail(self, vector: torch.Tensor) -> torch.Tensor:
        """
        Apply a simple vector poison pattern.

        The operation works on flattened feature vectors and deliberately avoids
        spatial assumptions such as height, width, or image corners.
        """

        if self.corrupt_val is None:
            return vector

        edited = torch.as_tensor(vector, dtype=torch.float32).clone()
        span = min(self.corrupt_size, int(edited.numel()))

        if self.corrupt_val.numel() == 1:
            edited[-span:] = self.corrupt_val.item()
        else:
            replacement = self.corrupt_val.flatten()[-span:]
            edited[-replacement.numel():] = replacement

        return edited

    def __getitem__(self, index: int):
        vector, label = self.dataset[index]

        if isinstance(vector, np.ndarray):
            vector = torch.as_tensor(vector, dtype=torch.float32)

        should_modify = self.mode == "pretrain" and int(index) in self.manip_dict
        if should_modify:
            label = self.manip_dict[int(index)]
            vector = self._overwrite_tail(vector)

        if self.mode == "test_adversarial":
            vector = self._overwrite_tail(vector)

        if self.mode in {"test", "test_adversarial"}:
            return vector, label

        return vector, label, self._is_marked_for_deletion(index)


class BinaryWrapper(DatasetWrapper):
    """
    Compatibility wrapper for existing callers.

    This class now delegates to DatasetWrapper and only adds a light vector
    dimensionality check during construction.
    """

    def __init__(
        self,
        dataset: data.Dataset,
        manip_dict: Mapping[int, int],
        mode: str = "pretrain",
        corrupt_val: Optional[object] = None,
        corrupt_size: int = 30,
        delete_idx: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__(
            dataset=dataset,
            manip_dict=manip_dict,
            mode=mode,
            corrupt_val=corrupt_val,
            corrupt_size=corrupt_size,
            delete_idx=delete_idx,
        )

        first_sample, _ = self.dataset[0]
        first_tensor = torch.as_tensor(first_sample)
        if first_tensor.ndim != 1:
            raise ValueError("BinaryWrapper expects one-dimensional feature vectors.")
