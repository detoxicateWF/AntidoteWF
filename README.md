# AntidoteWF

### `process.py`

Prepares raw `.npz` website fingerprinting datasets for experiments.

Typical responsibilities include:

- loading traffic feature arrays and labels;
- splitting data into training, validation, and testing subsets;
- selecting a manipulated subset;
- saving processed splits as separate `.npz` files.

### `dataset.py`

Defines dataset loading and wrapping logic for feature-based experiments.

This module handles:

- dataset-specific train/test splitting;
- construction of clean and manipulated training views;
- deletion-set and retain-set selection.

The dataset layer is intentionally written around generic feature tensors instead of image tensors.

### `main.py`

Provides the main experiment entry point.

The script organizes the full pipeline into separate stages:

1. parse experiment arguments;
2. initialize the selected model;
3. load the clean and manipulated datasets;
4. build training, testing, deletion, retain, and evaluation loaders;

### `model.py`

Contains the major methods and training routines.

Supported method families include:

Some methods are research prototypes and may require additional tuning before stable use.

### `utils.py`

Provides shared utilities used across the training and learning pipeline.

Important components include:

- reproducibility setup;
- custom samplers;
- linear learning-rate scheduling;
- model-reset utilities;
- knowledge-distillation loss;
- accuracy computation;
- Top-K parameter dampening;

---

## Example Workflow

### Prepare a dataset

```bash
python process.py \
  --dataset tor_500w_2500tr \
  --use_stratify True \
  --poison_size 2500
```

This creates processed training, validation, and testing files under the selected working directory.

This command pretrains a model on the manipulated dataset, builds the requested deletion set, applies the selected unlearning method, and stores the results.

---

## Reproducibility

For more stable experiments:

- set the same random seed before each run;
- keep dataset splits fixed;
- reuse saved manipulation indices;
- record all command-line arguments;
- save both clean and adversarial evaluation predictions;
- report results across multiple random runs when possible.
