from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


DEFAULT_SEED = 2024
DATA_ROOT = Path("/kaggle/input/wflibs/Website-Fingerprinting-Library-master/exp/datasets")
OUTPUT_ROOT = Path("/kaggle/working")

OPEN_WORLD_NAME = "tor_open_400000w"
SMALL_TOR_NAME = "tor_500w_2500tr"
LARGE_TOR_NAME = "tor_900w_2500tr"

FEATURE_MARKER_VALUE = 1
FEATURE_MARKER_WIDTH = 22
TARGET_POISON_LABEL = 0


ArrayBundle = Tuple[np.ndarray, np.ndarray]


def collect_cli_options() -> argparse.Namespace:
    """Read command-line options used to select and transform the dataset."""
    cli = argparse.ArgumentParser(description="Website fingerprinting dataset preparation")
    cli.add_argument("--dataset", type=str, required=True, default="Undefended", help="Dataset identifier")
    cli.add_argument("--use_stratify", type=str, default="True", help="Whether class-balanced splitting is used")
    cli.add_argument("--poison_size", type=int, default=2500, help="Number of training samples to relabel")
    return cli.parse_args()


def build_paths(dataset_name: str) -> Tuple[Path, Path]:
    """Create the expected input path and the output directory."""
    input_file = DATA_ROOT / f"{dataset_name}.npz"
    export_dir = OUTPUT_ROOT / dataset_name
    export_dir.mkdir(parents=True, exist_ok=True)
    return input_file, export_dir


def read_npz_dataset(file_path: Path) -> ArrayBundle:
    """Load feature and label arrays from an NPZ dataset file."""
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file was not found: {file_path}")

    print(f"Loading dataset from: {file_path}")
    loaded = np.load(file_path, allow_pickle=True)
    return loaded["data"], loaded["labels"]


def encode_label_values(raw_labels: np.ndarray, dataset_name: str) -> np.ndarray:
    """
    Convert labels to a dense integer range.

    For the open-world dataset, only the first 20,000 labels are used for
    fitting and output, matching the behavior of the source script.
    """
    encoder = LabelEncoder()

    if dataset_name == OPEN_WORLD_NAME:
        encoded = encoder.fit_transform(raw_labels[:20000])
    else:
        encoded = encoder.fit_transform(raw_labels)

    class_count = len(encoder.classes_)
    print(f"Detected {class_count} classes. First few raw labels: {encoder.classes_[:5]}")

    if class_count != int(encoded.max()) + 1:
        raise ValueError("Encoded labels are expected to form a continuous integer range.")

    return encoded


def make_split_kwargs(labels: np.ndarray, enabled: bool) -> Dict[str, object]:
    """Return optional stratification arguments for train_test_split."""
    if enabled:
        return {"stratify": labels}
    return {}


def standard_three_way_split(
    features: np.ndarray,
    labels: np.ndarray,
    use_stratify: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split ordinary datasets into train, validation, and test partitions."""
    first_kwargs = make_split_kwargs(labels, use_stratify)
    x_pool, x_test, y_pool, y_test = train_test_split(
        features,
        labels,
        train_size=0.90,
        random_state=DEFAULT_SEED,
        **first_kwargs,
    )

    second_kwargs = make_split_kwargs(y_pool, use_stratify)
    x_train, x_valid, y_train, y_valid = train_test_split(
        x_pool,
        y_pool,
        train_size=0.90,
        random_state=DEFAULT_SEED,
        **second_kwargs,
    )

    return x_train, x_valid, x_test, y_train, y_valid, y_test


def reduced_tor_split(
    features: np.ndarray,
    labels: np.ndarray,
    sample_ratio: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Use a smaller class-balanced subset before creating train, validation, and test data.

    This helper covers the special Tor datasets that are first reduced to a
    smaller fraction of the available samples.
    """
    x_subset, _, y_subset, _ = train_test_split(
        features,
        labels,
        train_size=sample_ratio,
        stratify=labels,
        random_state=DEFAULT_SEED,
    )

    x_train_base, x_test, y_train_base, y_test = train_test_split(
        x_subset,
        y_subset,
        test_size=0.10,
        stratify=y_subset,
        random_state=DEFAULT_SEED,
    )

    x_train, x_valid, y_train, y_valid = train_test_split(
        x_train_base,
        y_train_base,
        test_size=0.10,
        stratify=y_train_base,
        random_state=DEFAULT_SEED,
    )

    return x_train, x_valid, x_test, y_train, y_valid, y_test


def split_dataset(
    features: np.ndarray,
    labels: np.ndarray,
    dataset_name: str,
    use_stratify_text: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dispatch to the split policy associated with the selected dataset."""
    if dataset_name == SMALL_TOR_NAME:
        return reduced_tor_split(features, labels, sample_ratio=0.20)

    if dataset_name == LARGE_TOR_NAME:
        return reduced_tor_split(features, labels, sample_ratio=0.11)

    should_stratify = use_stratify_text == "True"
    return standard_three_way_split(features, labels, should_stratify)


def stamp_feature_prefix(samples: np.ndarray, width: int = FEATURE_MARKER_WIDTH) -> np.ndarray:
    """
    Overwrite the prefix of each sample with a constant marker.

    A copy is created so that callers do not have to rely on in-place mutation
    of the original array reference.
    """
    marked = np.array(samples, copy=True)
    marked[:, :width] = FEATURE_MARKER_VALUE
    return marked


def poison_training_data(
    train_x: np.ndarray,
    train_y: np.ndarray,
    requested_count: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Select training rows, stamp their feature prefix, and move their label to the target class.

    The selected row indices are returned mainly for inspection or debugging.
    """
    safe_count = min(int(requested_count), len(train_y))
    chosen_rows = np.random.default_rng(DEFAULT_SEED).choice(len(train_y), safe_count, replace=False)

    changed_x = np.array(train_x, copy=True)
    changed_y = np.array(train_y, copy=True)

    changed_x[chosen_rows, :FEATURE_MARKER_WIDTH] = FEATURE_MARKER_VALUE
    changed_y[chosen_rows] = TARGET_POISON_LABEL

    return changed_x, changed_y, chosen_rows


def describe_partitions(
    train_x: np.ndarray,
    train_y: np.ndarray,
    valid_x: np.ndarray,
    valid_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
) -> None:
    """Print compact shape information for all generated partitions."""
    print(f"Train partition: X={train_x.shape}, y={train_y.shape}")
    print(f"Valid partition: X={valid_x.shape}, y={valid_y.shape}")
    print(f"Test partition:  X={test_x.shape}, y={test_y.shape}")


def write_npz_partitions(
    output_dir: Path,
    train: ArrayBundle,
    valid: ArrayBundle,
    test: ArrayBundle,
) -> None:
    """Save train, validation, and test partitions to NPZ files."""
    train_x, train_y = train
    valid_x, valid_y = valid
    test_x, test_y = test

    np.savez(output_dir / "train.npz", X=train_x, y=train_y)
    np.savez(output_dir / "valid.npz", X=valid_x, y=valid_y)
    np.savez(output_dir / "test.npz", X=test_x, y=test_y)

    print(f"Finished writing split files to: {output_dir}")


def main() -> None:
    """Run the complete dataset loading, splitting, marking, and saving workflow."""
    options = collect_cli_options()
    dataset_file, destination = build_paths(options.dataset)

    features, labels_raw = read_npz_dataset(dataset_file)
    labels = encode_label_values(labels_raw, options.dataset)

    train_x, valid_x, test_x, train_y, valid_y, test_y = split_dataset(
        features,
        labels,
        dataset_name=options.dataset,
        use_stratify_text=options.use_stratify,
    )

    train_x, train_y, selected_poison_rows = poison_training_data(
        train_x,
        train_y,
        requested_count=options.poison_size,
    )

    valid_x = stamp_feature_prefix(valid_x)
    test_x = stamp_feature_prefix(test_x)

    print(f"Training rows relabeled: {len(selected_poison_rows)}")
    describe_partitions(train_x, train_y, valid_x, valid_y, test_x, test_y)

    write_npz_partitions(
        destination,
        train=(train_x, train_y),
        valid=(valid_x, valid_y),
        test=(test_x, test_y),
    )


if __name__ == "__main__":
    main()
