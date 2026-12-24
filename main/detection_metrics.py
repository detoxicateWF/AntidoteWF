"""Poisoned-trace detection metrics, independent of torch/model training.

Positive = a training record listed in ``poison_indices``. All indices must
refer to the same, full training dataset. Higher scores mean more suspicious.
Ground truth is consumed by this evaluator only, never by the detector.
"""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


def as_numpy(value):
    """Accept NumPy, Python sequences and CPU/CUDA tensors without importing torch."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if isinstance(value, (set, frozenset)):
        value = sorted(value)
    return np.asarray(value)


def _size(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError("num_samples must be a non-negative integer")
    if value < 0:
        raise ValueError("num_samples must be a non-negative integer")
    return int(value)


def validate_indices(value, num_samples, name):
    """Validate before integer conversion; deduplicate without inflating counts."""
    arr = as_numpy(value)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array of sample indices")
    if arr.size == 0:
        return np.empty(0, dtype=np.int64)
    if arr.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integer indices, not labels/booleans/floats")
    if np.any(arr < 0) or np.any(arr >= num_samples):
        raise ValueError(f"{name} contains indices outside [0, {num_samples})")
    return np.unique(arr.astype(np.int64, copy=False))


def _scores(value, num_samples):
    if value is None:
        return None
    arr = as_numpy(value)
    if arr.ndim != 1 or len(arr) != num_samples:
        raise ValueError("scores must have one value per training record in dataset order")
    if arr.dtype.kind not in "iuf" or not np.all(np.isfinite(arr)):
        raise ValueError("scores must contain finite numeric values; NaN/Inf is not replaced")
    return arr.astype(np.float64, copy=False)


def decision_from_votes(positive_counts, num_queries, n_tolerate):
    """Preserve the uploaded rule: count(delta >= 0) <= n_tolerate.

    Suspicion score = 1 - count(delta >= 0) / num_queries. The score is a
    ranking score (with ties), NOT a calibrated poison probability. It uses
    no poison labels, and is saved for ALL candidates, not just detections.
    """
    if isinstance(num_queries, (bool, np.bool_)) or not isinstance(num_queries, (int, np.integer)) or num_queries <= 0:
        raise ValueError("num_queries must be a positive integer")
    if isinstance(n_tolerate, (bool, np.bool_)) or not isinstance(n_tolerate, (int, np.integer)) or n_tolerate < 0:
        raise ValueError("n_tolerate must be a non-negative integer")
    counts = as_numpy(positive_counts)
    if counts.ndim != 1 or counts.dtype.kind not in "iu":
        raise ValueError("positive_counts must be a one-dimensional integer array")
    if np.any(counts < 0) or np.any(counts > num_queries):
        raise ValueError("vote counts must be between zero and num_queries")
    scores = 1.0 - counts.astype(np.float64) / int(num_queries)
    detected = np.flatnonzero(counts <= n_tolerate).astype(np.int64)
    return detected, scores


def save_detector_artifacts(indices_file, num_samples, detected_indices,
                            scores, positive_counts, num_queries, n_tolerate):
    """Persist detector output only; no poison ground truth is passed here."""
    num_samples = _size(num_samples)
    detected = validate_indices(detected_indices, num_samples, "detected_indices")
    scores = _scores(scores, num_samples)
    path = Path(indices_file)
    if path.suffix != ".npy":
        path = Path(str(path) + ".npy")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, detected, allow_pickle=False)
    artifact_path = path.with_name(path.stem + "_artifacts.npz")
    # Even in the no-seed case, overwrite the artifact so stale scores cannot
    # silently be reused from an earlier run in the same directory.
    np.savez_compressed(
        artifact_path,
        candidate_indices=np.arange(num_samples, dtype=np.int64),
        detected_indices=detected,
        scores=np.empty(0, dtype=np.float64) if scores is None else scores,
        scores_available=np.array(scores is not None),
        positive_counts=np.asarray(positive_counts, dtype=np.int64),
        num_queries=np.array(num_queries, dtype=np.int64),
        n_tolerate=np.array(n_tolerate, dtype=np.int64),
        score_definition=np.array("1 - count(delta >= 0) / num_queries; higher = more suspicious"),
    )
    return str(path), str(artifact_path)


def binary_metrics(y_true, y_pred, scores=None):
    """Return binary metrics with explicit conventions for undefined cases."""
    truth = as_numpy(y_true)
    pred = as_numpy(y_pred)
    if truth.ndim != 1 or pred.shape != truth.shape:
        raise ValueError("y_true and y_pred must be one-dimensional and aligned")
    if not np.all(np.isin(truth, [0, 1])) or not np.all(np.isin(pred, [0, 1])):
        raise ValueError("y_true and y_pred must be binary flags")
    truth, pred = truth.astype(bool), pred.astype(bool)
    score = _scores(scores, len(truth))
    tp = int(np.count_nonzero(truth & pred))
    fp = int(np.count_nonzero(~truth & pred))
    fn = int(np.count_nonzero(truth & ~pred))
    tn = int(np.count_nonzero(~truth & ~pred))
    n = len(truth)
    n_poison = tp + fn
    n_clean = fp + tn
    undefined = []
    precision = tp / (tp + fp) if tp + fp else 0.0
    if not tp + fp:
        undefined.append("precision")
    recall = tp / n_poison if n_poison else None
    if not n_poison:
        undefined.append("recall")
    fpr = fp / n_clean if n_clean else None
    if not n_clean:
        undefined.append("fpr")
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    if not 2 * tp + fp + fn:
        undefined.append("f1")
    if not n:
        precision = f1 = None
    ap = None
    if not n:
        ap_status = "empty_evaluation_set"
    elif not n_poison:
        ap_status = "no_positive_ground_truth"
    elif score is None:
        ap_status = "scores_not_available"
    else:
        ap = float(average_precision_score(truth.astype(np.uint8), score))
        ap_status = "ok"
    return {
        "n_evaluated": n, "n_poison": n_poison, "n_clean": n_clean,
        "n_detected": tp + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "fpr": fpr, "f1": f1,
        "ap": ap, "ap_status": ap_status,
        "poison_prevalence": n_poison / n if n else None,
        "undefined_metrics": undefined,
    }


def evaluate_detection(num_samples, poison_indices, detected_indices,
                       scores=None, known_indices=None):
    """Evaluate the automatic detector; known seeds are NOT added to it.

    unknown_only excludes known seeds from both the predictions and ground
    truth denominators, and is the recommended nontrivial detector report.
    union_with_known is diagnostic only: it is not the actual removal set
    used by the uploaded FlippingInfluence retraining procedure.
    """
    n = _size(num_samples)
    poison = validate_indices(poison_indices, n, "poison_indices")
    detected = validate_indices(detected_indices, n, "detected_indices")
    known_provided = known_indices is not None
    known = validate_indices([] if known_indices is None else known_indices, n, "known_indices")
    score = _scores(scores, n)
    truth = np.zeros(n, dtype=bool)
    pred = np.zeros(n, dtype=bool)
    known_mask = np.zeros(n, dtype=bool)
    truth[poison], pred[detected], known_mask[known] = True, True, True
    scopes = {}
    if known_provided:
        unknown = ~known_mask
        scopes["unknown_only"] = binary_metrics(truth[unknown], pred[unknown], None if score is None else score[unknown])
    scopes["detector_all"] = binary_metrics(truth, pred, score)
    if known_provided:
        scopes["union_with_known"] = binary_metrics(truth, pred | known_mask)
        scopes["union_with_known"]["ap_status"] = "not_applicable_to_forced_seed_union"
    return {
        "positive_class": "selected poisoned/manipulated training record (manip_idx)",
        "score_direction": "higher_is_more_suspicious",
        "ap_definition": "sklearn.metrics.average_precision_score; not trapezoidal PR area",
        "rate_unit": "fraction_0_to_1",
        "known_indices_provided": known_provided,
        "n_known": len(known),
        "n_known_poison": int(np.count_nonzero(truth & known_mask)),
        "n_known_clean": int(np.count_nonzero(~truth & known_mask)),
        "recommended_scope": "unknown_only" if known_provided else "detector_all",
        "filter_scope_if_retraining": "detector_all",
        "union_is_diagnostic_only": True,
        "scopes": scopes,
    }


def _format(value):
    # Significant figures preserve very small nonzero FPR values on large sets.
    return "NA" if value is None else f"{value:.6g}"


def print_detection_report(report):
    print("\n==> Poisoned-trace detection (positive = manip_idx; rates in [0, 1])")
    for scope, row in report["scopes"].items():
        print(
            f"[{scope}] N={row['n_evaluated']} Detected={row['n_detected']} "
            f"TP={row['tp']} FP={row['fp']} FN={row['fn']} TN={row['tn']} | "
            f"Precision={_format(row['precision'])} Recall={_format(row['recall'])} "
            f"FPR={_format(row['fpr'])} F1={_format(row['f1'])} AP={_format(row['ap'])}"
        )
        if row["ap_status"] != "ok":
            print(f"  AP status: {row['ap_status']}")
    print(f"Recommended detector scope: {report['recommended_scope']}; known seeds={report['n_known']}")


def evaluate_and_save_detection(num_samples, poison_indices, detected_indices,
                                scores=None, known_indices=None, output_dir="detection_results",
                                metadata=None):
    """Write console, JSON, CSV, per-record evidence and PR-curve arrays."""
    n = _size(num_samples)
    poison = validate_indices(poison_indices, n, "poison_indices")
    detected = validate_indices(detected_indices, n, "detected_indices")
    known = validate_indices([] if known_indices is None else known_indices, n, "known_indices")
    score = _scores(scores, n)
    report = evaluate_detection(n, poison, detected, score, known_indices)
    report["metadata"] = {} if metadata is None else metadata
    # Validate JSON before producing files: non-finite scores are never hidden.
    serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "detection_metrics.json").write_text(serialized + "\n", encoding="utf-8")
    fields = ["scope", "n_evaluated", "n_poison", "n_clean", "n_detected", "tp", "fp", "fn", "tn", "precision", "recall", "fpr", "f1", "ap", "ap_status", "poison_prevalence"]
    with (path / "detection_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for scope, row in report["scopes"].items():
            writer.writerow({key: scope if key == "scope" else row.get(key) for key in fields})
    truth, pred, known_mask = np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.uint8)
    truth[poison], pred[detected], known_mask[known] = 1, 1, 1
    np.savez_compressed(
        path / "detection_records.npz",
        sample_indices=np.arange(n, dtype=np.int64),
        y_true=truth, y_pred=pred, known_mask=known_mask,
        scores=np.empty(0, dtype=np.float64) if score is None else score,
        scores_available=np.array(score is not None),
    )
    np.save(path / "poison_indices.npy", poison, allow_pickle=False)
    if known_indices is not None:
        np.save(path / "known_seed_indices.npy", known, allow_pickle=False)
    else:
        # Do not let a previous run's known list masquerade as this run's list.
        old_known = path / "known_seed_indices.npy"
        if old_known.is_file():
            old_known.unlink()
    curves = {}
    for scope in ("unknown_only", "detector_all"):
        if scope not in report["scopes"] or report["scopes"][scope]["ap_status"] != "ok":
            continue
        mask = ~known_mask.astype(bool) if scope == "unknown_only" else np.ones(n, dtype=bool)
        precision, recall, thresholds = precision_recall_curve(truth[mask], score[mask])
        curves[scope + "_precision"] = precision
        curves[scope + "_recall"] = recall
        curves[scope + "_thresholds"] = thresholds
    # Always replace, including an empty archive in the no-AP case.
    np.savez_compressed(path / "detection_pr_curves.npz", **curves)
    print_detection_report(report)
    print(f"Detection metrics saved to: {path}")
    return report
