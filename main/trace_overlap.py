"""Export matched clean/poison feature projections before and after AntidoteWF.

Torch is imported only during feature capture; offline replotting needs only
NumPy, scikit-learn, and Matplotlib. No samples are moved to create separation.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA


class OverlapUnavailable(ValueError):
    """The requested population does not contain both clean and poison records."""


def _array(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def select_audit_indices(labels, poison_indices, class_id=-1, max_per_group=500, seed=3017):
    """Balanced random groups across original classes by default; never use features to select."""
    labels = _array(labels)
    poison = _array(poison_indices)
    if labels.ndim != 1 or labels.dtype.kind not in "iu":
        raise ValueError("Original labels must be a one-dimensional integer array")
    if poison.ndim != 1 or (poison.size and poison.dtype.kind not in "iu"):
        raise ValueError("manip_idx must contain integer training-record indices")
    if np.any(poison < 0) or np.any(poison >= len(labels)):
        raise ValueError("manip_idx is outside the full training dataset")
    if isinstance(max_per_group, bool) or not isinstance(max_per_group, (int, np.integer)) or max_per_group < 1:
        raise ValueError("overlap_max_per_group must be a positive integer")
    mask = np.zeros(len(labels), dtype=bool)
    mask[poison.astype(np.int64)] = True
    if not np.any(mask) or np.all(mask):
        raise OverlapUnavailable("Both clean and poisoned records are needed")
    # The old automatic single-class selection hid clean-class diversity.
    # None and -1 now both mean sample across all original labels.
    if class_id is None:
        class_id = -1
    if isinstance(class_id, (bool, np.bool_)) or not isinstance(class_id, (int, np.integer)) or class_id < -1:
        raise ValueError("overlap_class_id must be -1 or a non-negative class index")
    population = np.ones(len(labels), dtype=bool) if class_id == -1 else labels == class_id
    clean_pool = np.flatnonzero(population & ~mask)
    poison_pool = np.flatnonzero(population & mask)
    if not len(clean_pool) or not len(poison_pool):
        raise OverlapUnavailable(f"Original class {class_id} does not contain both groups")
    count = min(int(max_per_group), len(clean_pool), len(poison_pool))
    rng = np.random.default_rng(seed)
    selected = np.sort(np.concatenate([
        rng.choice(clean_pool, count, replace=False),
        rng.choice(poison_pool, count, replace=False),
    ])).astype(np.int64)
    return selected, {
        "original_class_id": int(class_id), "seed": int(seed),
        "clean_available": len(clean_pool), "poison_available": len(poison_pool),
        "clean_sampled": count, "poison_sampled": count,
        "selection": "equal-size random groups; same original class unless class_id=-1",
        "note": "Class composition can affect projections when all original classes are included" if class_id == -1 else "",
    }


def copy_with_trigger(image, value, patch_size):
    """Match the uploaded 1D-tail / image-bottom-right poisoning, without mutation."""
    output = image.clone() if hasattr(image, "clone") else np.array(image, copy=True)
    if patch_size is None or int(patch_size) < 1:
        raise ValueError("A positive patch_size is required for poisoned inputs")
    scalar = _array(value)
    if scalar.size != 1 or not np.isfinite(scalar).all():
        raise ValueError("corrupt_val must be one finite scalar")
    scalar = float(scalar.reshape(-1)[0])
    if output.ndim == 1:
        output[-int(patch_size):] = scalar
    elif output.ndim in (2, 3):
        output[..., -int(patch_size):, -int(patch_size):] = scalar
    else:
        raise ValueError("Expected a 1D trace or a 2D/3D image")
    return output


def make_audit_loader(dataset, labels, manip_dict, selected, dataset_method,
                      corrupt_val, corrupt_size, batch_size, seed=3017):
    import torch
    from torch.utils.data import DataLoader, Dataset

    original_labels = _array(labels).astype(np.int64)
    poison_map = {int(key): int(value) for key, value in manip_dict.items()}

    class AuditDataset(Dataset):
        def __len__(self):
            return len(selected)

        def __getitem__(self, position):
            sample_id = int(selected[position])
            image, label = dataset[sample_id][:2]
            if int(label) != int(original_labels[sample_id]):
                raise ValueError("Dataset order and cached original labels disagree")
            image = image.clone() if hasattr(image, "clone") else torch.as_tensor(np.array(image, copy=True))
            is_poison = sample_id in poison_map
            if is_poison and dataset_method == "poisoning":
                image = copy_with_trigger(image, corrupt_val, corrupt_size)
            training_label = poison_map[sample_id] if is_poison else int(label)
            return image, sample_id, int(label), training_label, is_poison

    # A dedicated generator avoids consuming the training RNG merely by
    # constructing an audit iterator. The source is the no-augmentation set.
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(AuditDataset(), batch_size=batch_size, shuffle=False,
                      num_workers=0, drop_last=False, generator=generator)


def _feature_module(model, prenet, num_classes, layer_name=None):
    import torch.nn as nn
    modules = {}
    for prefix, network in (("prenet", prenet), ("model", model)):
        if network is not None:
            for name, module in network.named_modules():
                modules[prefix + ("." + name if name else "")] = module
    if layer_name:
        matches = [(name, module) for name, module in modules.items()
                   if name == layer_name or name == "model." + layer_name]
        if len(matches) != 1:
            raise ValueError(f"Feature layer {layer_name!r} is missing or ambiguous")
        return matches[0]
    candidates = [(name, module) for name, module in modules.items()
                  if isinstance(module, nn.Linear) and module.out_features == num_classes]
    if not candidates:
        raise ValueError("Could not find the classification Linear layer; specify --overlap_feature_layer")
    return candidates[-1]


def capture_responses(model, loader, num_classes, prenet=None, layer_name=None):
    """Capture classifier INPUT features, logits and stable training sample IDs."""
    import torch

    name, feature_module = _feature_module(model, prenet, num_classes, layer_name)
    networks = [network for network in (prenet, model) if network is not None]
    states = {module: module.training for network in networks for module in network.modules()}
    parameter = next((parameter for network in networks for parameter in network.parameters()), None)
    device = parameter.device if parameter is not None else torch.device("cpu")
    captured = []

    def hook(module, args):
        feature = args[0]
        if feature.ndim != 2:
            raise ValueError("Feature layer input must have shape [batch, feature_dim]; choose a final Linear layer")
        captured.append(feature.detach().float().cpu().numpy().copy())

    handle = feature_module.register_forward_pre_hook(hook)
    rows = {key: [] for key in ("features", "logits", "sample_indices", "true_labels", "training_labels", "is_poison", "input_sha256")}
    try:
        for network in networks:
            network.eval()
        with torch.inference_mode():
            for images, indices, true_labels, training_labels, is_poison in loader:
                raw_inputs = images.detach().cpu().numpy()
                rows["input_sha256"].append(np.array([
                    hashlib.sha256(np.ascontiguousarray(item).tobytes()).hexdigest()
                    for item in raw_inputs
                ]))
                captured.clear()
                images = images.to(device)
                output = model(images) if prenet is None else model(prenet(images))
                if len(captured) != 1 or len(captured[0]) != len(images):
                    raise ValueError("The feature hook must run exactly once for each audit batch")
                logits = output.detach().float().cpu().numpy()
                if logits.shape != (len(images), num_classes):
                    raise ValueError("Model outputs do not match [batch, num_classes]")
                rows["features"].append(captured[0])
                rows["logits"].append(logits)
                for key, value in (("sample_indices", indices), ("true_labels", true_labels),
                                   ("training_labels", training_labels), ("is_poison", is_poison)):
                    rows[key].append(_array(value))
    finally:
        handle.remove()
        # Restore individual module modes, including frozen/eval-only modules.
        for module, training in states.items():
            module.training = training
    if not rows["features"]:
        raise ValueError("Audit loader is empty")
    response = {key: np.concatenate(value, axis=0) for key, value in rows.items()}
    response["feature_layer"] = np.array(name)
    _validate_response(response)
    return response


def _validate_response(response):
    required = ("features", "logits", "sample_indices", "true_labels", "training_labels", "is_poison", "input_sha256")
    if any(key not in response for key in required):
        raise ValueError("Incomplete response archive")
    features, logits = np.asarray(response["features"]), np.asarray(response["logits"])
    if features.ndim != 2 or features.shape[1] < 2 or not len(features):
        raise ValueError("Features must have nonempty shape [N, D] with D >= 2")
    if logits.ndim != 2 or logits.shape[1] < 2 or len(logits) != len(features):
        raise ValueError("Logits must have aligned shape [N, C]")
    if not np.isfinite(features).all() or not np.isfinite(logits).all():
        raise ValueError("Response arrays contain NaN/Inf")
    for key in required[2:]:
        if np.asarray(response[key]).shape != (len(features),):
            raise ValueError(f"Unaligned {key}")
    if len(np.unique(response["sample_indices"])) != len(features):
        raise ValueError("Each audited training record must occur once")
    if not np.isin(response["is_poison"], [False, True]).all():
        raise ValueError("is_poison must be a binary flag")
    for key in ("true_labels", "training_labels"):
        labels = np.asarray(response[key])
        if labels.dtype.kind not in "iu" or np.any(labels < 0) or np.any(labels >= logits.shape[1]):
            raise ValueError(f"Invalid {key}")


def save_response(path, response, metadata):
    _validate_response(response)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **response, metadata_json=np.array(json.dumps(metadata, ensure_ascii=False, allow_nan=False)))


def load_response(path):
    with np.load(path, allow_pickle=False) as archive:
        response = {key: archive[key].copy() for key in archive.files if key != "metadata_json"}
        metadata = json.loads(str(archive["metadata_json"].item())) if "metadata_json" in archive else {}
    _validate_response(response)
    return response, metadata


def shared_projection(before, after):
    """One PCA fit for both stages and groups; no group labels in the fit."""
    _validate_response(before)
    _validate_response(after)
    if before["features"].shape != after["features"].shape:
        raise ValueError("Feature shapes differ between stages")
    for key in ("sample_indices", "true_labels", "training_labels", "is_poison", "input_sha256", "feature_layer"):
        if key not in before or key not in after or not np.array_equal(before[key], after[key]):
            raise ValueError(f"Before/after {key} disagree; use identical audit records and preprocessing")
    combined = np.concatenate([before["features"], after["features"]], axis=0).astype(np.float64)
    if not np.any(np.ptp(combined, axis=0)):
        return np.zeros((len(combined), 2)), np.zeros(2), combined.mean(axis=0), np.zeros((2, combined.shape[1]))
    pca = PCA(n_components=2, svd_solver="full")
    coordinates = pca.fit_transform(combined)
    ratios = np.nan_to_num(pca.explained_variance_ratio_, nan=0.0)
    return coordinates, ratios, pca.mean_, pca.components_


def _response_scores(response):
    logits = response["logits"].astype(np.float64)
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    positions = np.arange(len(logits))
    return {
        "predicted_label": response["logits"].argmax(axis=1),
        "true_probability": probabilities[positions, response["true_labels"]],
        "training_probability": probabilities[positions, response["training_labels"]],
    }


def export_overlap_table(path, before, after, xy_before, xy_after):
    scores = {"before": _response_scores(before), "after": _response_scores(after)}
    fields = ["sample_index", "group", "true_label", "training_label", "input_sha256"]
    for stage in ("before", "after"):
        fields += [f"{stage}_pc1", f"{stage}_pc2", f"{stage}_predicted_label",
                   f"{stage}_true_probability", f"{stage}_training_probability", f"{stage}_correct"]
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, sample_id in enumerate(before["sample_indices"]):
            row = {"sample_index": int(sample_id), "group": "Poisoned" if before["is_poison"][i] else "Clean",
                   "true_label": int(before["true_labels"][i]), "training_label": int(before["training_labels"][i]),
                   "input_sha256": str(before["input_sha256"][i])}
            for stage, xy in (("before", xy_before), ("after", xy_after)):
                row.update({f"{stage}_pc1": float(xy[i, 0]), f"{stage}_pc2": float(xy[i, 1]),
                            f"{stage}_predicted_label": int(scores[stage]["predicted_label"][i]),
                            f"{stage}_true_probability": float(scores[stage]["true_probability"][i]),
                            f"{stage}_training_probability": float(scores[stage]["training_probability"][i]),
                            f"{stage}_correct": int(scores[stage]["predicted_label"][i] == row["true_label"])})
            writer.writerow(row)


# Color assignment uses original (pre-poisoning) website labels.
# Avoid dark red in the clean palette: that color is reserved for known poison records.
CLEAN_PALETTE = (
    "#4C78A8", "#72B7B2", "#ECA82C", "#8C79BB", "#54A24B",
    "#F28E62", "#5CA4D5", "#CC79A7", "#A6B84B", "#947B61",
    "#6ABADA", "#E8C45F", "#8EBF92", "#A5A0DC", "#D78EBD",
    "#8499C4", "#C4A479", "#6EA9A1", "#E2A571", "#B2B665",
)
POISON_COLOR = "#8B1739"


def original_class_colors(labels):
    """Stable class-to-color mapping within both panels (all sampled classes)."""
    from matplotlib.colors import to_hex, hsv_to_rgb

    classes = sorted(map(int, np.unique(labels)))
    if len(classes) <= len(CLEAN_PALETTE):
        return dict(zip(classes, CLEAN_PALETTE))
    # For many sites, give each class a distinct hue/lightness combination.
    # Colors can become perceptually similar; exact IDs remain in the CSV.
    colors = []
    for i in range(len(classes)):
        hue = (0.08 + i * 0.618033988749895) % 1.0
        # Keep the crimson hue reserved for poisoned records.
        hue = 0.055 + hue * 0.84
        sat = (0.52, 0.71, 0.60)[i % 3]
        val = (0.92, 0.78, 0.86)[(i // 3) % 3]
        colors.append(to_hex(hsv_to_rgb([hue, sat, val])))
    return dict(zip(classes, colors))


def plot_overlap(before, after, output_dir, metadata=None, run_name="SSD default", opt=None, demo=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.ticker import MaxNLocator

    coordinates, ratios, mean, components = shared_projection(before, after)
    mask = before["is_poison"].astype(bool)
    if not mask.any() or mask.all():
        raise OverlapUnavailable("Both clean and poisoned groups are required for a two-group plot")
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    n = len(mask)
    true_labels = np.asarray(before["true_labels"])
    color_map = original_class_colors(true_labels[~mask])
    xy_before, xy_after = coordinates[:n], coordinates[n:]
    np.savez_compressed(path / "trace_overlap_embedding.npz", before_xy=xy_before, after_xy=xy_after,
                        pca_mean=mean, pca_components=components, explained_variance_ratio=ratios,
                        sample_indices=before["sample_indices"], is_poison=mask, true_labels=true_labels)
    export_overlap_table(path / "trace_overlap_points.csv", before, after, xy_before, xy_after)
    group_rows = []
    for stage, response in (("before", before), ("after", after)):
        scores = _response_scores(response)
        for label, selected in (("Clean", ~mask), ("Poisoned", mask)):
            group_rows.append({"stage": stage, "group": label, "n_samples": int(selected.sum()),
                               "true_label_accuracy": float(np.mean(scores["predicted_label"][selected] == response["true_labels"][selected])),
                               "mean_true_probability": float(np.mean(scores["true_probability"][selected])),
                               "mean_training_probability": float(np.mean(scores["training_probability"][selected]))})
    with (path / "trace_group_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(group_rows[0]))
        writer.writeheader()
        writer.writerows(group_rows)
    details = {"run_name": run_name, "demo": bool(demo), "feature_layer": str(before["feature_layer"].item()),
               "projection": "one PCA fit jointly on before/after; no labels used; shared limits within this figure",
               "explained_variance_ratio": ratios.tolist(), "clean_n": int((~mask).sum()), "poison_n": int(mask.sum()),
               "selection": {} if metadata is None else metadata,
               "clean_class_count": len(color_map),
               "clean_class_colors": {str(key): value for key, value in color_map.items()},
               "poison_color": POISON_COLOR,
               "interpretation": "A 2D feature projection describes responses, not a clean/poison detector or an unlearning proof"}
    (path / "trace_overlap_metadata.json").write_text(json.dumps(details, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Compact scientific layout. Shared PCA and shared limits are unchanged.
    # Small markers and bigger type remain readable when scaled in a paper.
    ink = "#222222"
    with plt.rc_context({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 12, "axes.labelcolor": ink, "text.color": ink,
        "xtick.color": ink, "ytick.color": ink,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    }):
        fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.75), sharex=True, sharey=True)
        fig.subplots_adjust(left=.115, right=.985, bottom=.235, top=.74 if not demo else .68, wspace=.20)

        # One compact legend, with several representative clean-class colors.
        # A full ID/color key is saved in trace_overlap_metadata.json.
        def dot(color, marker="o"):
            return Line2D([], [], marker=marker, linestyle="", markersize=5.5,
                          markerfacecolor=color, markeredgecolor="none")

        values = list(color_map.values())
        clean_example = tuple(dot(values[i]) for i in
                              np.linspace(0, len(values)-1, min(4, len(values)), dtype=int))
        fig.legend([clean_example, dot(POISON_COLOR, "D")],
                   [f"Clean (original class colors; n={(~mask).sum()})",
                    f"Poisoned (n={mask.sum()})"],
                   handler_map={tuple: HandlerTuple(ndivide=None, pad=.05)},
                   loc="upper center", bbox_to_anchor=(.54, .89 if not demo else .83),
                   ncol=2, frameon=False, fontsize=11, handlelength=2.2,
                   columnspacing=1.3, handletextpad=.45)

        if demo:
            fig.text(.5, .988, "SYNTHETIC STYLE PREVIEW — NOT EXPERIMENTAL DATA",
                     fontsize=10, color="#8B1739", ha="center", va="top", weight="bold")

        clean_colors = np.array([color_map[int(label)] for label in true_labels[~mask]])
        for ax, xy, title in zip(axes, (xy_after, xy_before),
                                 ("(a) Before Detection", "(b) After Detection")):
            ax.scatter(xy[~mask, 0], xy[~mask, 1], c=clean_colors, s=4.5,
                       alpha=.74, linewidths=0, rasterized=False, zorder=2)
            ax.scatter(xy[mask, 0], xy[mask, 1], c=POISON_COLOR, s=6.5, marker="D",
                       alpha=.84, linewidths=0, rasterized=False, zorder=3)
            ax.set_xlabel("Trace feature PC 1", fontsize=14, labelpad=4)
            ax.text(.5, -.29, title, transform=ax.transAxes, ha="center", va="top",
                    fontsize=14)
            for spine in ax.spines.values():
                spine.set_color(ink)
                spine.set_linewidth(.8)
            ax.tick_params(direction="in", length=4, width=.75, labelsize=12, pad=4)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))

        axes[0].set_ylabel("Trace feature PC 2", fontsize=14, labelpad=5)
        # Identical scales for both panels; no clipping, rescaling by group or jitter.
        for dimension, setter in ((0, axes[0].set_xlim), (1, axes[0].set_ylim)):
            low, high = coordinates[:, dimension].min(), coordinates[:, dimension].max()
            margin = max((high - low) * .15, 1e-3)
            setter(low - margin, high + margin)

        figure_title = getattr(opt, "figure_title", "")
        if figure_title:
            fig.suptitle(
                figure_title,
                fontsize=16,
                fontweight="bold",
                x=0.5,
                y=0.98,
                ha="center"
            )

        fig.savefig(path / "trace_overlap.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.06)
        fig.savefig(path / "trace_overlap.pdf", facecolor="white", bbox_inches="tight", pad_inches=.06)
        plt.close(fig)
    return {"png": str((path / "trace_overlap.png").resolve()), "pdf": str((path / "trace_overlap.pdf").resolve()),
            "points": str((path / "trace_overlap_points.csv").resolve())}


def prepare_trace_audit(method, dataset, labels, manip_dict, opt, corrupt_val, corrupt_size):
    """Take the baseline once, before any SSD weight changes."""
    if getattr(opt, "skip_overlap_plot", False):
        return None
    try:
        selected, selection = select_audit_indices(
            labels, np.array(list(manip_dict), dtype=np.int64),
            class_id=getattr(opt, "overlap_class_id", -1),
            max_per_group=getattr(opt, "overlap_max_per_group", 500),
        )
    except OverlapUnavailable as error:
        print(f"Trace overlap plot skipped: {error}", flush=True)
        return None
    loader = make_audit_loader(dataset, labels, manip_dict, selected, opt.dataset_method,
                               corrupt_val, corrupt_size, opt.batch_size)
    layer_name = getattr(opt, "overlap_feature_layer", None)
    before = capture_responses(method.model, loader, opt.num_classes, method.prenet, layer_name)
    selection.update(dataset=opt.dataset, model=opt.model, dataset_method=opt.dataset_method,
                     poison_definition="manip_idx records with the original training manipulation",
                     before_checkpoint=str(Path(opt.pretrain_file_prefix) / "Naive_pretrainmodel/model.pth"))
    directory = Path(opt.pretrain_file_prefix) / "trace_overlap_before_ssd"
    save_response(directory / "before_features.npz", before, {**selection, "stage": "before"})
    print(f"Trace overlap audit: original class={selection['original_class_id']}, clean={selection['clean_sampled']}, poisoned={selection['poison_sampled']}", flush=True)
    return {"before": before, "loader": loader, "selection": selection,
            "num_classes": opt.num_classes, "layer_name": layer_name,
            "before_file": str((directory / "before_features.npz").resolve())}


def finish_trace_audit(audit, method, run_name, opt):
    directory = Path(method.unlearn_file_prefix) / "trace_overlap"
    after = capture_responses(method.model, audit["loader"], audit["num_classes"], method.prenet, audit["layer_name"])
    after_meta = {**audit["selection"], "stage": "after",
                  "after_checkpoint": str(Path(method.unlearn_file_prefix) / "model.pth")}
    save_response(directory / "after_features.npz", after, after_meta)
    # Save both arrays beside the plot, making each SSD result self-contained.
    save_response(directory / "before_features.npz", audit["before"], {**audit["selection"], "stage": "before"})
    artifacts = plot_overlap(audit["before"], after, directory, {**audit["selection"], "after_checkpoint": after_meta["after_checkpoint"]}, run_name, opt)
    print(f"Trace overlap figure saved: {artifacts['png']}", flush=True)
    return artifacts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, help="before_features.npz from the audit")
    parser.add_argument("--after", required=True, help="after_features.npz from the same audited records")
    parser.add_argument("--output-dir", default="trace_overlap_replot")
    parser.add_argument("--run-name", default="SSD default")
    parser.add_argument("--swap-stages", action="store_true",
                        help="Correct confirmed reversed legacy input archives; swap entire stage records, not just panel captions.")
    args = parser.parse_args(argv)
    before, before_meta = load_response(args.before)
    after, after_meta = load_response(args.after)
    if args.swap_stages:
        before, after = after, before
        before_meta, after_meta = after_meta, before_meta
    # Newly captured stages have explicit provenance. Legacy archives lack it.
    for expected, meta in (("before", before_meta), ("after", after_meta)):
        if meta.get("stage") not in (None, expected):
            parser.error(f"Archive stage {meta['stage']!r} cannot be used as {expected!r}; check input order.")
    metadata = {**before_meta, "source_stage_swap": args.swap_stages,
                "source_before_archive": str(Path(args.after if args.swap_stages else args.before).resolve()),
                "source_after_archive": str(Path(args.before if args.swap_stages else args.after).resolve())}
    if "after_checkpoint" in after_meta:
        metadata["after_checkpoint"] = after_meta["after_checkpoint"]
    # Retain synthetic provenance even when a demonstration archive is replotted.
    artifacts = plot_overlap(before, after, args.output_dir, metadata, args.run_name,
                             demo=bool(before_meta.get("synthetic_demo") or after_meta.get("synthetic_demo")))
    print(json.dumps(artifacts, ensure_ascii=False, indent=2))
    return artifacts


if __name__ == "__main__":
    main()
