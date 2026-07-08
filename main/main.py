from pathlib import Path

import numpy as np
import torch
from torch.utils.data.sampler import SubsetRandomSampler

import methods
import resnet
from dataset import (
    BinaryWrapper,
    DatasetWrapper,
    get_deletion_set,
    load_dataset,
    manip_dataset,
)
from options import parse_args
from utils import SubsetSequentialSampler, get_targeted_classes


VECTOR_DATASETS = {
    "tor100w2500tr",
    "toropen200w2000tr",
    "tor200w2500tr",
    "tor900w2500tr",
    "toropen400000w",
    "CW",
    "tor500w2500tr",
}

RETAIN_ONLY_METHODS = {"Naive", "EU", "CF", "SpectralSignature"}
FULL_TRAIN_METHODS = {"BadT"}
RETAIN_WITH_FORGET_METHODS = {"Scrub", "ActivationClustering"}
DETECTION_STYLE_METHODS = {"FlippingInfluence"}
SENSITIVITY_METHODS = {"SSD"}


def needs_vector_wrapper(dataset_name):
    """Return True when the dataset is handled as a one-dimensional feature set."""
    return dataset_name in VECTOR_DATASETS


def choose_wrapper(dataset_name):
    """Select the dataset adapter without duplicating the dataset-name condition everywhere."""
    if needs_vector_wrapper(dataset_name):
        return BinaryWrapper
    return DatasetWrapper


def new_loader(dataset, batch_size, *, shuffle=False, sampler=None, workers=4):
    """Create a DataLoader with the shared options used throughout the experiment."""
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
    )


def create_network(cfg):
    """
    Build the model from the ResNet registry.

    The original entry point contained a separate vision-transformer branch.
    That image-oriented shortcut is intentionally omitted here so the launcher
    follows one generic model construction path.
    """
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA device is available.")

    model_factory = getattr(resnet, cfg.model)
    network = model_factory(cfg.num_classes)

    if cfg.device == "cuda":
        network = network.cuda()

    return network


def wrap_dataset(cfg, raw_dataset, manip_map, *, mode, corrupt_value=None, corrupt_width=None, delete_index=None):
    """
    Attach label-manipulation and optional corruption behavior to a dataset.

    The wrapper type is selected once from the dataset name so the calling code
    does not need to repeat the same dataset list.
    """
    wrapper_class = choose_wrapper(cfg.dataset)
    return wrapper_class(
        raw_dataset,
        manip_map,
        mode=mode,
        corrupt_val=corrupt_value,
        corrupt_size=corrupt_width,
        delete_idx=delete_index,
    )


def load_clean_experiment_data(cfg):
    """Load the base datasets and the indices used for manipulated samples."""
    train_set, train_eval_set, test_set, train_labels, max_value = load_dataset(
        dataset=cfg.dataset,
        root=cfg.data_dir,
    )

    manip_map, manip_index, clean_index = manip_dataset(
        dataset=cfg.dataset,
        train_labels=train_labels,
        method=cfg.dataset_method,
        manip_set_size=cfg.forget_set_size,
        save_dir=cfg.save_dir,
    )

    print("==> Dataset and manipulation split are ready.")

    return {
        "train": train_set,
        "train_eval": train_eval_set,
        "test": test_set,
        "labels": train_labels,
        "max_value": max_value,
        "manip_map": manip_map,
        "manip_index": manip_index,
        "clean_index": clean_index,
    }


def build_evaluation_loaders(cfg, bundle):
    """
    Prepare evaluation loaders for full training data, manipulated data, and
    optionally adversarial-style testing.

    The corruption settings are treated as generic feature edits. No image
    visualization or image-only helper logic is kept in this file.
    """
    test_loader = new_loader(bundle["test"], cfg.batch_size, shuffle=False)

    clean_eval_dataset = wrap_dataset(
        cfg,
        bundle["train_eval"],
        bundle["manip_map"],
        mode="test",
    )

    train_eval_loader = new_loader(clean_eval_dataset, cfg.batch_size, shuffle=False)
    clean_subset_loader = new_loader(
        clean_eval_dataset,
        cfg.batch_size,
        sampler=SubsetSequentialSampler(bundle["clean_index"]),
    )
    manip_subset_loader = new_loader(
        clean_eval_dataset,
        cfg.batch_size,
        sampler=SubsetSequentialSampler(bundle["manip_index"]),
    )

    eval_loaders = {
        "manip": manip_subset_loader,
    }

    corrupt_value = None
    corrupt_width = None
    adv_train_loader = None
    adv_test_loader = None
    adv_train_eval_dataset = None

    if cfg.dataset_method == "poisoning":
        corrupt_value = np.array(bundle["max_value"])
        corrupt_width = cfg.patch_size

        adv_train_eval_dataset = wrap_dataset(
            cfg,
            bundle["train_eval"],
            bundle["manip_map"],
            mode="test_adversarial",
            corrupt_value=corrupt_value,
            corrupt_width=corrupt_width,
        )

        adv_test_dataset = wrap_dataset(
            cfg,
            bundle["test"],
            bundle["manip_map"],
            mode="test_adversarial",
            corrupt_value=corrupt_value,
            corrupt_width=corrupt_width,
        )

        adv_train_loader = new_loader(adv_train_eval_dataset, cfg.batch_size, shuffle=True)
        adv_test_loader = new_loader(adv_test_dataset, cfg.batch_size, shuffle=True)

        # In poisoning mode, evaluation on clean/manipulated subsets uses the corrupted view.
        clean_subset_loader = new_loader(
            adv_train_eval_dataset,
            cfg.batch_size,
            sampler=SubsetSequentialSampler(bundle["clean_index"]),
        )
        manip_subset_loader = new_loader(
            adv_train_eval_dataset,
            cfg.batch_size,
            sampler=SubsetSequentialSampler(bundle["manip_index"]),
        )

        eval_loaders["manip"] = manip_subset_loader
        eval_loaders["adv_test"] = adv_test_loader

    if cfg.dataset_method == "interclasslabelswap":
        eval_loaders["unseen_forget"] = build_interclass_test_loader(cfg, bundle["test"], test_loader)

    return {
        "test_loader": test_loader,
        "train_eval_loader": train_eval_loader,
        "clean_subset_loader": clean_subset_loader,
        "manip_subset_loader": manip_subset_loader,
        "eval_loaders": eval_loaders,
        "corrupt_value": corrupt_value,
        "corrupt_width": corrupt_width,
        "adv_train_loader": adv_train_loader,
        "adv_test_loader": adv_test_loader,
        "adv_train_eval_dataset": adv_train_eval_dataset,
        "clean_eval_dataset": clean_eval_dataset,
    }


def build_interclass_test_loader(cfg, test_set, test_loader):
    """Collect test samples belonging to the two classes used in inter-class swapping."""
    target_classes = get_targeted_classes(cfg.dataset)
    selected_indices = []

    for batch_id, (_, target) in enumerate(test_loader):
        local_mask = (target == target_classes[0]) | (target == target_classes[1])
        local_positions = torch.where(local_mask)[0]
        absolute_positions = batch_id * test_loader.batch_size + local_positions
        selected_indices.extend(absolute_positions.tolist())

    return new_loader(
        test_set,
        cfg.batch_size,
        sampler=SubsetSequentialSampler(selected_indices),
    )


def pretrain_folder(cfg):
    """Create the directory that stores or loads the baseline model checkpoint."""
    folder_name = "_".join(
        [
            cfg.dataset,
            cfg.model,
            cfg.dataset_method,
            str(cfg.forget_set_size),
            str(cfg.patch_size),
            str(cfg.pretrain_iters),
            str(cfg.pretrain_lr),
        ]
    )
    return Path(cfg.save_dir) / folder_name


def ensure_pretrained_model(cfg, model, loaders, bundle):
    """
    Run the baseline training stage unless the checkpoint is already present.

    The baseline stage still calls the method named "Naive" to preserve the
    surrounding experiment protocol.
    """
    cfg.pretrain_file_prefix = str(pretrain_folder(cfg))
    checkpoint_path = Path(cfg.pretrain_file_prefix) / "Naive_pretrainmodel" / "model.pth"
    Path(cfg.pretrain_file_prefix).mkdir(parents=True, exist_ok=True)

    if checkpoint_path.exists():
        print("==> Loading an existing baseline checkpoint.")
        model.load_state_dict(torch.load(checkpoint_path))
        model.to(cfg.device)
        print("==> Baseline checkpoint loaded.")
        return

    stage_train_dataset = wrap_dataset(
        cfg,
        bundle["train"],
        bundle["manip_map"],
        mode="pretrain",
        corrupt_value=loaders["corrupt_value"],
        corrupt_width=loaders["corrupt_width"],
    )
    stage_train_loader = new_loader(stage_train_dataset, cfg.batch_size, shuffle=True)

    previous_exp_name = cfg.exp_name
    previous_unlearn_method = cfg.unlearn_method
    previous_lr = cfg.max_lr
    previous_iters = cfg.train_iters

    cfg.max_lr = cfg.pretrain_lr
    cfg.train_iters = cfg.pretrain_iters
    cfg.unlearn_method = "Naive"
    cfg.exp_name = "pretrainmodel"

    print("==> Starting baseline training stage.")
    baseline_method = getattr(methods, cfg.unlearn_method)(opt=cfg, model=model)
    baseline_method.unlearn(
        train_loader=stage_train_loader,
        test_loader=loaders["test_loader"],
    )
    baseline_method.compute_and_save_results(
        loaders["train_eval_loader"],
        loaders["test_loader"],
        loaders["adv_train_loader"],
        loaders["adv_test_loader"],
    )

    cfg.exp_name = previous_exp_name
    cfg.unlearn_method = previous_unlearn_method
    cfg.max_lr = previous_lr
    cfg.train_iters = previous_iters


def create_deletion_plan(cfg, bundle, loaders):
    """Create forget/retain index sets and add a delete loader when only part of the manipulated set is removed."""
    if cfg.deletion_size is None:
        cfg.deletion_size = cfg.forget_set_size

    forget_index, retain_index = get_deletion_set(
        cfg.deletion_size,
        bundle["manip_map"],
        train_size=len(bundle["labels"]),
        dataset=cfg.dataset,
        method=cfg.dataset_method,
        save_dir=cfg.save_dir,
    )

    cfg.max_lr = cfg.unlearn_lr
    cfg.train_iters = cfg.unlearn_iters

    delete_eval_loader = None
    if cfg.deletion_size != len(bundle["manip_map"]):
        print("==> Deletion size is smaller than the manipulated pool.")

        delete_eval_dataset = loaders["clean_eval_dataset"]
        if cfg.dataset_method == "poisoning" and loaders["adv_train_eval_dataset"] is not None:
            delete_eval_dataset = loaders["adv_train_eval_dataset"]

        delete_eval_loader = new_loader(
            delete_eval_dataset,
            cfg.batch_size,
            sampler=SubsetSequentialSampler(forget_index),
        )
        loaders["eval_loaders"]["delete"] = delete_eval_loader

    return {
        "forget_index": forget_index,
        "retain_index": retain_index,
        "delete_eval_loader": delete_eval_loader,
    }


def build_unlearning_loaders(cfg, bundle, loaders, deletion):
    """Create the train, retain, and forget loaders for the unlearning stage."""
    removal_view = wrap_dataset(
        cfg,
        bundle["train"],
        bundle["manip_map"],
        mode="pretrain",
        corrupt_value=loaders["corrupt_value"],
        corrupt_width=loaders["corrupt_width"],
        delete_index=deletion["forget_index"],
    )

    return {
        "retain": new_loader(
            removal_view,
            cfg.batch_size,
            sampler=SubsetRandomSampler(deletion["retain_index"]),
        ),
        "train": new_loader(removal_view, cfg.batch_size, shuffle=True),
        "train_ordered": new_loader(removal_view, cfg.batch_size, shuffle=False),
        "forget": new_loader(
            removal_view,
            cfg.batch_size,
            sampler=SubsetRandomSampler(deletion["forget_index"]),
        ),
    }


def run_standard_unlearning(cfg, model, loaders, unlearn_loaders, deletion):
    """
    Dispatch the selected unlearning method.

    The branches are grouped by the loader signature expected by each method,
    which makes the control flow less repetitive than a long chain of almost
    identical calls.
    """
    method = getattr(methods, "ApplyK")(opt=cfg, model=model)
    selected = cfg.unlearn_method

    if selected in RETAIN_ONLY_METHODS:
        method.unlearn(
            train_loader=unlearn_loaders["retain"],
            test_loader=loaders["test_loader"],
            eval_loaders=loaders["eval_loaders"],
        )

    elif selected in FULL_TRAIN_METHODS:
        method.unlearn(
            train_loader=unlearn_loaders["train"],
            test_loader=loaders["test_loader"],
            eval_loaders=loaders["eval_loaders"],
        )

    elif selected in RETAIN_WITH_FORGET_METHODS:
        method.unlearn(
            train_loader=unlearn_loaders["retain"],
            test_loader=loaders["test_loader"],
            forget_loader=unlearn_loaders["forget"],
            eval_loaders=loaders["eval_loaders"],
        )

    elif selected == "InfluenceFunction":
        method.unlearn(
            train_loader=unlearn_loaders["train"],
            test_loader=loaders["test_loader"],
        )

    elif selected in DETECTION_STYLE_METHODS:
        output_path = Path("/kaggle/working/detected_poison_indices.npy")
        method.unlearn(
            n_tolerate=5,
            train_loader=unlearn_loaders["train_ordered"],
            test_loader=loaders["test_loader"],
            deletion_loader=deletion["delete_eval_loader"],
            save_dir=str(output_path),
        )

    elif selected in SENSITIVITY_METHODS:
        run_ssd_sweep(cfg, model, method, loaders, unlearn_loaders)

    else:
        raise ValueError(f"Unknown unlearning method: {selected}")

    return method


def reload_baseline_weights(cfg, model):
    """Restore model weights from the baseline checkpoint."""
    checkpoint_path = Path(cfg.pretrain_file_prefix) / "Naive_pretrainmodel" / "model.pth"
    model.load_state_dict(torch.load(checkpoint_path))
    model.to(cfg.device)


def run_ssd_sweep(cfg, model, method, loaders, unlearn_loaders):
    """
    Run the SSD method with several pruning ratios before the final pass.

    This is kept as a separate helper because it has a different control flow
    from the other unlearning methods.
    """
    ratio_grid = [0.001, 0.005, 0.01, 0.05, 0.1]
    saved_exp_name = cfg.exp_name

    for ratio in ratio_grid:
        print(f"\n>>> SSD trial using the top {ratio * 100:.3f}% parameters <<<")

        reload_baseline_weights(cfg, model)
        method.unlearn(
            train_loader=unlearn_loaders["retain"],
            test_loader=loaders["test_loader"],
            forget_loader=unlearn_loaders["forget"],
            eval_loaders=loaders["eval_loaders"],
            k_ratio=ratio,
        )

        cfg.exp_name = f"{saved_exp_name}_{ratio:g}"
        method.compute_and_save_results(
            loaders["train_eval_loader"],
            loaders["test_loader"],
            loaders["adv_train_loader"],
            loaders["adv_test_loader"],
        )

    cfg.exp_name = saved_exp_name
    reload_baseline_weights(cfg, model)

    method.unlearn(
        train_loader=unlearn_loaders["retain"],
        test_loader=loaders["test_loader"],
        forget_loader=unlearn_loaders["forget"],
        eval_loaders=loaders["eval_loaders"],
    )


def main():
    """Run the complete experiment in explicit stages."""
    torch.multiprocessing.set_sharing_strategy("file_system")

    cfg = parse_args()
    print("==> Parsed options:", cfg)

    model = create_network(cfg)
    data_bundle = load_clean_experiment_data(cfg)
    eval_bundle = build_evaluation_loaders(cfg, data_bundle)

    ensure_pretrained_model(cfg, model, eval_bundle, data_bundle)

    deletion_plan = create_deletion_plan(cfg, data_bundle, eval_bundle)
    unlearning_bundle = build_unlearning_loaders(cfg, data_bundle, eval_bundle, deletion_plan)

    experiment = run_standard_unlearning(
        cfg,
        model,
        eval_bundle,
        unlearning_bundle,
        deletion_plan,
    )

    experiment.compute_and_save_results(
        eval_bundle["train_eval_loader"],
        eval_bundle["test_loader"],
        eval_bundle["adv_train_loader"],
        eval_bundle["adv_test_loader"],
    )

    print("==> Experiment flow finished.")


if __name__ == "__main__":
    main()
