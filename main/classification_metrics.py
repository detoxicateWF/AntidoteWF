"""Classification metrics for the predictions already saved by SSD.

Multiclass: macro one-vs-rest. Binary: class 1 is positive by default.
PR-AUC uses softmax scores and trapezoidal integration, not argmax labels.
This module requires only NumPy/scikit-learn, and never changes a model.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import auc, precision_recall_curve


METRIC_KEYS = ("precision", "recall", "tpr", "fpr", "f1", "pr_auc")


def _mean_defined(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def classification_metrics(y_true, logits, num_classes=None, positive_class=1):
    """Evaluate aligned labels and [N, C] model logits in class-index order.

    Labels are integers 0..C-1. Undefined precision/recall/F1 use zero, as
    with sklearn zero_division=0. Undefined FPR/PR-AUC are None (NA).
    Macro precision/recall/F1 include all C output classes. Macro FPR and
    PR-AUC average only classes where the corresponding value is defined.
    """
    truth = np.asarray(y_true)
    raw = np.asarray(logits)
    if raw.ndim != 2 or raw.shape[1] < 2:
        raise ValueError("logits must have shape [N, C] with C >= 2")
    n, classes = raw.shape
    if num_classes is not None:
        if isinstance(num_classes, (bool, np.bool_)) or not isinstance(num_classes, (int, np.integer)):
            raise ValueError("num_classes must be an integer")
        if num_classes != classes:
            raise ValueError(f"Expected {num_classes} output classes, got {classes}")
    if truth.ndim != 1 or len(truth) != n:
        raise ValueError("targets must be one-dimensional and aligned with logits")
    if truth.size and truth.dtype.kind not in "iu":
        raise ValueError("targets must contain integer class indices")
    if np.any(truth < 0) or np.any(truth >= classes):
        raise ValueError("targets contain class indices outside the model output range")
    if raw.dtype.kind not in "iuf" or not np.all(np.isfinite(raw)):
        raise ValueError("logits must contain finite numeric values")
    if (isinstance(positive_class, (bool, np.bool_))
            or not isinstance(positive_class, (int, np.integer))
            or not 0 <= positive_class < classes):
        raise ValueError("positive_class must be an integer class index")
    truth = truth.astype(np.int64, copy=False)

    # Saved outputs are raw logits from CrossEntropy-trained classifiers.
    # Work in float64 to avoid overflow in saved mixed-precision predictions.
    probabilities = raw.astype(np.float64, copy=True)
    if n:
        with np.errstate(over="ignore", under="ignore"):
            probabilities -= probabilities.max(axis=1, keepdims=True)
            np.exp(probabilities, out=probabilities)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
    predicted = raw.argmax(axis=1)
    support = np.bincount(truth, minlength=classes)
    predicted_count = np.bincount(predicted, minlength=classes)
    true_positive = np.bincount(truth[truth == predicted], minlength=classes)

    # Counts avoid allocating a potentially large C-by-C confusion matrix.
    per_class = []
    for class_id in range(classes):
        tp = int(true_positive[class_id])
        fp = int(predicted_count[class_id]) - tp
        fn = int(support[class_id]) - tp
        tn = n - tp - fp - fn
        positives, negatives = tp + fn, fp + tn
        undefined = []
        if not tp + fp:
            undefined.append("precision")
        if not positives:
            undefined.append("recall")
        if not 2 * tp + fp + fn:
            undefined.append("f1")
        if not negatives:
            undefined.append("fpr")
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / positives if positives else 0.0
        fpr = fp / negatives if negatives else None
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        pr_auc = None
        if not n:
            pr_status = "empty_evaluation_set"
        elif not positives:
            pr_status = "no_positive_ground_truth"
        else:
            curve_precision, curve_recall, _ = precision_recall_curve(
                truth == class_id, probabilities[:, class_id]
            )
            pr_auc = float(auc(curve_recall, curve_precision))
            pr_status = "ok"
        per_class.append({
            "class_id": class_id, "support": positives,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "tpr": recall,
            "fpr": fpr, "f1": f1, "pr_auc": pr_auc,
            "pr_auc_status": pr_status, "undefined_metrics": undefined,
        })

    macro = {
        key: _mean_defined(row[key] for row in per_class) if n else None
        for key in METRIC_KEYS
    }
    if classes == 2:
        summary = {key: per_class[positive_class][key] if n else None for key in METRIC_KEYS}
        averaging = f"binary (positive class={positive_class})"
    else:
        summary = macro.copy()
        averaging = "macro (one-vs-rest)"
    return {
        "n_samples": n, "num_classes": classes,
        "averaging": averaging,
        "positive_class": int(positive_class) if classes == 2 else None,
        "prediction_rule": "argmax of model logits; unchanged from original evaluation",
        "score_definition": "softmax(logits), one score per output class",
        "pr_auc_definition": "auc(recall, precision) over precision_recall_curve; trapezoidal area",
        "macro_definition": "equal class weights; P/R/F1 zero_division=0; FPR/PR-AUC skip undefined classes",
        "rate_unit": "fraction_0_to_1",
        "macro_fpr_classes": sum(row["fpr"] is not None for row in per_class),
        "macro_pr_auc_classes": sum(row["pr_auc"] is not None for row in per_class),
        "accuracy": float(np.mean(truth == predicted)) if n else None,
        "summary": summary, "macro": macro, "per_class": per_class,
    }


def _format(value):
    return "NA" if value is None else f"{value:.6g}"


def _report_lines(report):
    lines = []
    for split, result in report["splits"].items():
        lines.extend([
            f"[{report['run_name']} | {split} | {result['averaging']} | N={result['n_samples']}]",
            "  " + "  ".join(
                f"{label}={_format(result['summary'][key])}"
                for label, key in (("Precision", "precision"), ("Recall/TPR", "recall"),
                                   ("FPR", "fpr"), ("F1", "f1"), ("PR-AUC", "pr_auc"))
            ),
        ])
        if result["num_classes"] > 2:
            counts = (result["macro_fpr_classes"], result["macro_pr_auc_classes"])
            if counts != (result["num_classes"], result["num_classes"]):
                lines.append(f"  Defined classes: FPR={counts[0]}/{result['num_classes']}, PR-AUC={counts[1]}/{result['num_classes']}")
        else:
            positive = result["per_class"][result["positive_class"]]
            if positive["pr_auc_status"] != "ok":
                lines.append(f"  PR-AUC status: {positive['pr_auc_status']}")
    return lines


def _summary_rows(reports):
    for report in reports:
        for split, result in report["splits"].items():
            yield {
                "run_name": report["run_name"], "split": split,
                "n_samples": result["n_samples"], "num_classes": result["num_classes"],
                "averaging": result["averaging"], **result["summary"],
                "result_dir": report["result_dir"],
            }


def _write_summary_csv(path, reports):
    fields = ["run_name", "split", "n_samples", "num_classes", "averaging", *METRIC_KEYS, "result_dir"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(_summary_rows(reports))


def evaluate_saved_classification(result_dir, num_classes=None, run_name="SSD",
                                  splits=("test",), positive_class=1, metadata=None):
    """Load the files written by Naive.compute_and_save_results, without inference.

    Note the project's existing filename is targetstest.npy (no underscore).
    Main explicitly supplies current loaders' splits to avoid using stale files.
    """
    path = Path(result_dir)
    if not splits or len(set(splits)) != len(splits):
        raise ValueError("splits must be a nonempty sequence without duplicates")
    results = {}
    for split in splits:
        if split not in ("train", "test", "adv_train", "adv_test"):
            raise ValueError(f"Unsupported classification split: {split}")
        logits = np.load(path / f"preds_{split}.npy", allow_pickle=False)
        targets = np.load(path / f"targets{split}.npy", allow_pickle=False)
        results[split] = classification_metrics(targets, logits, num_classes, positive_class)
    report = {
        "run_name": run_name, "result_dir": str(path.resolve()),
        "metadata": {} if metadata is None else metadata, "splits": results,
    }
    serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (path / "classification_metrics.json").write_text(serialized + "\n", encoding="utf-8")
    _write_summary_csv(path / "classification_metrics.csv", [report])
    (path / "classification_metrics.txt").write_text(
        "Classification metrics (rates in [0, 1])\n" + "\n".join(_report_lines(report)) + "\n",
        encoding="utf-8",
    )
    fields = ["split", "class_id", "support", "tp", "fp", "fn", "tn", *METRIC_KEYS, "pr_auc_status"]
    with (path / "classification_metrics_per_class.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for split, result in results.items():
            for row in result["per_class"]:
                writer.writerow({key: split if key == "split" else row.get(key) for key in fields})
    return report


def save_and_print_ssd_summary(reports, output_dir):
    """Save and print all SSD variants after the complete experiment."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    lines = ["==> Final SSD classification metrics (rates in [0, 1])"]
    for report in reports:
        lines.extend(_report_lines(report))
    summary = "\n".join(lines)
    _write_summary_csv(path / "ssd_metrics_summary.csv", reports)
    (path / "ssd_metrics_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print("\n" + summary, flush=True)
    print(f"SSD metric files: {path.resolve()}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True, help="SSD output directory containing preds_test.npy and targetstest.npy")
    parser.add_argument("--num-classes", type=int, default=None, help="Defaults to saved logit column count")
    parser.add_argument("--splits", nargs="+", choices=("train", "test", "adv_train", "adv_test"), default=["test"])
    parser.add_argument("--positive-class", type=int, default=1, help="Positive class for binary classification only")
    args = parser.parse_args(argv)
    report = evaluate_saved_classification(
        args.results_dir, args.num_classes, run_name="SSD saved predictions",
        splits=args.splits, positive_class=args.positive_class,
    )
    save_and_print_ssd_summary([report], args.results_dir)
    return report


if __name__ == "__main__":
    main()
