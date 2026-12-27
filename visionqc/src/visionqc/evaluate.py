"""Evaluate VisionQC models and generate performance reports."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from .config import Config
from .data.datasets import InspectionDataset, make_loader
from .data.splits import _verify_no_leak
from .decision import Thresholds, decide
from .inference import InspectionEngine, ScoreResult
from .explain.overlay import save_image
from .metrics import (
    binary_metrics,
    cost_curve,
    localisation_hit_rate,
    multiclass_report,
    pixel_auroc,
    roc_points,
    select_threshold_by_cost,
    select_threshold_by_recall,
)
from .utils import (
    get_device,
    get_logger,
    load_json,
    set_seed,
)

logger = get_logger("visionqc.evaluate")


# Convert NumPy values and unavailable metrics into valid JSON.
def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())

    if isinstance(value, np.generic):
        return _json_safe(value.item())

    if isinstance(value, float) and not np.isfinite(value):
        return None

    if isinstance(value, Path):
        return str(value)

    return value


def _write_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            _json_safe(data),
            file,
            indent=2,
            allow_nan=False,
        )


def _save_fig(fig, path) -> None:
    # Create output directories before saving plots.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _fmt(value, digits=4) -> str:
    # Display unavailable metrics consistently in reports.
    if value is None or not np.isfinite(value):
        return "N/A"

    return f"{value:.{digits}f}"


def collect(
    engine: InspectionEngine,
    records,
    class_to_idx,
    cfg,
    want_maps: bool = False,
) -> dict[str, Any]:
    # Load evaluation images without training augmentation.
    d = cfg.data

    dataset = InspectionDataset(
        records,
        class_to_idx,
        d.image_size,
        d.mean,
        d.std,
        train=False,
        load_masks=want_maps,
    )

    loader = make_loader(
        dataset,
        cfg.classifier.batch_size,
        False,
        d.num_workers,
    )

    out = {
        "paths": [],
        "y_binary": [],
        "y_class": [],
        "label_names": [],
        "clf_prob": [],
        "clf_pred": [],
        "anomaly": [],
        "masks": [],
        "amaps": [],
        "images": [],
    }

    # Disable gradient computation during evaluation.
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(engine.device)

            results = engine.score_batch(
                x,
                want_maps=want_maps,
                want_gradcam=False,
            )

            for i, result in enumerate(results):
                label = int(batch["label"][i])

                out["paths"].append(batch["path"][i])
                out["y_binary"].append(int(batch["is_defect"][i]))
                out["y_class"].append(label)
                out["label_names"].append(engine.classes[label])
                out["clf_prob"].append(result.defect_probability)
                out["anomaly"].append(result.anomaly_score)

                predicted = (
                    engine.classes.index(result.predicted_class)
                    if result.predicted_class is not None
                    else None
                )

                out["clf_pred"].append(predicted)

                if want_maps:
                    out["masks"].append(
                        batch["mask"][i].detach().cpu().numpy()
                    )

                    anomaly_map = (
                        result.anomaly_map.detach().cpu().numpy()
                        if result.anomaly_map is not None
                        else None
                    )

                    out["amaps"].append(anomaly_map)
                    out["images"].append(result.image_tensor)

    return out


def validate_scores(scores, name: str) -> None:
    # Prevent invalid predictions from entering evaluation.
    if not scores:
        raise ValueError(f"No scores available for {name}.")

    values = np.asarray(scores, dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(f"Invalid prediction scores from {name}.")


def plot_score_distribution(
    y,
    scores,
    title,
    path,
    threshold=None,
):
    # Compare normal and defective image score distributions.
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.histogram_bin_edges(scores, bins=40)

    ax.hist(
        scores[y == 0],
        bins=bins,
        alpha=0.65,
        label="Good",
        color="#2a9d8f",
    )

    ax.hist(
        scores[y == 1],
        bins=bins,
        alpha=0.65,
        label="Defect",
        color="#e76f51",
    )

    if threshold is not None:
        ax.axvline(
            threshold,
            color="black",
            linestyle="--",
            label=f"Threshold = {threshold:.4f}",
        )

    ax.set_xlabel("Score")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend()

    _save_fig(fig, path)


def plot_roc(curves: dict[str, dict], path: Path) -> None:
    # Compare image-level ROC curves across models.
    fig, ax = plt.subplots(figsize=(6, 6))

    for name, curve in curves.items():
        if len(curve["fpr"]) > 0:
            ax.plot(
                curve["fpr"],
                curve["tpr"],
                linewidth=2,
                label=f"{name} (AUROC={curve['auroc']:.4f})",
            )

    ax.plot([0, 1], [0, 1], "k--", label="Random")

    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Image-level ROC")
    ax.legend(loc="lower right")

    _save_fig(fig, path)


def plot_cost_curve(
    curve,
    chosen,
    cost_fn,
    cost_fp,
    path,
):
    # Show how the validation threshold affects inspection cost.
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.plot(
        curve["threshold"],
        curve["cost"],
        color="#264653",
        linewidth=2,
        label=f"Cost = {cost_fn:g} FN + {cost_fp:g} FP",
    )

    ax.axvline(
        chosen,
        color="#e76f51",
        linestyle="--",
        label=f"Selected threshold = {chosen:.4f}",
    )

    ax.set_xlabel("Threshold")
    ax.set_ylabel("Validation cost")
    ax.set_title("Cost-based threshold selection")
    ax.legend()

    _save_fig(fig, path)


def plot_confusion(cm, classes, path: Path) -> None:
    # Visualize classification errors by defect type.
    cm = np.asarray(cm)

    size = 1.3 * len(classes) + 2.5
    fig, ax = plt.subplots(figsize=(size, size))

    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title("Test confusion matrix")

    threshold = cm.max() / 2 if cm.max() else 0.5

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                int(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    _save_fig(fig, path)


def plot_history(path_json, out, keys, title) -> None:
    # Plot available training and validation history.
    if not path_json.exists():
        return

    history = load_json(path_json)

    if not history:
        return

    fig, ax = plt.subplots(figsize=(7, 4))

    for key in keys:
        if key in history[0]:
            ax.plot(
                [row["epoch"] for row in history],
                [row.get(key) for row in history],
                marker="o",
                markersize=3,
                label=key,
            )

    ax.set_xlabel("Epoch")
    ax.set_title(title)
    ax.grid(alpha=0.3)

    if ax.lines:
        ax.legend()

    _save_fig(fig, out)


def dump_failures(
    engine,
    data,
    threshold,
    out_dir: Path,
    classes,
    top_k: int = 6,
):
    # Save the most confident incorrect anomaly predictions.
    out_dir.mkdir(parents=True, exist_ok=True)

    y = np.asarray(data["y_binary"])
    scores = np.asarray(data["anomaly"], dtype=float)

    fn_indices = np.where(
        (y == 1) & (scores < threshold)
    )[0].tolist()

    fp_indices = np.where(
        (y == 0) & (scores >= threshold)
    )[0].tolist()

    fn_indices.sort(key=lambda i: scores[i])
    fp_indices.sort(key=lambda i: -scores[i])

    record = {
        "false_negatives": [],
        "false_positives": [],
    }

    for tag, indices in (
        ("fn", fn_indices[:top_k]),
        ("fp", fp_indices[:top_k]),
    ):
        for rank, i in enumerate(indices):
            anomaly_map = data["amaps"][i]

            result = ScoreResult(
                image_tensor=data["images"][i],
                anomaly_map=(
                    torch.from_numpy(anomaly_map)
                    if anomaly_map is not None
                    else None
                ),
            )

            panel = engine.render_panel(result)
            label = classes[data["y_class"][i]]

            name = f"{tag}_{rank:02d}_{label}_{scores[i]:.3f}.png"

            save_image(panel, out_dir / name)

            key = (
                "false_negatives"
                if tag == "fn"
                else "false_positives"
            )

            record[key].append({
                "path": data["paths"][i],
                "true_class": label,
                "anomaly_score": float(scores[i]),
                "panel": str(out_dir / name),
            })

    return record


def evaluate_fusion(test, thresholds, classes):
    # Combine classifier and anomaly detector decisions.
    predictions = []

    for i in range(len(test["y_binary"])):
        decision = decide(
            thresholds,
            test["clf_prob"][i],
            classes[test["clf_pred"][i]],
            None,
            test["anomaly"][i],
            primary="fusion",
        )

        predictions.append(
            int(decision.verdict.value != "PASS")
        )

    y = np.asarray(test["y_binary"])
    pred = np.asarray(predictions)

    # Calculate confusion matrix values.
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        # Fusion produces a final decision without a continuous score.
        "auroc": None,
        "aupr": None,
        "threshold": None,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / len(y),
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "n": len(y),
    }


def measure_latency(engine, paths, device, latency_n):
    # Measure single-image inference after a warm-up pass.
    n = min(latency_n, len(paths))

    if n <= 0:
        return None

    def synchronize():
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        elif torch.device(device).type == "mps":
            torch.mps.synchronize()

    with Image.open(paths[0]) as image:
        engine.inspect(image.convert("RGB"))

    synchronize()

    times = []

    for path in paths[:n]:
        with Image.open(path) as image:
            img = image.convert("RGB")

            synchronize()
            start = time.perf_counter()

            engine.inspect(img)

            synchronize()
            elapsed = (time.perf_counter() - start) * 1000

            times.append(elapsed)

    return {
        "mean_ms": float(np.mean(times)),
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "n": n,
        "device": str(device),
    }


def write_markdown(results: dict, path: Path) -> None:
    # Generate a human-readable evaluation report.
    lines = [
        "# VisionQC — Evaluation Results",
        "",
        f"**Run:** `{results['run_name']}`",
        "",
        f"**Dataset:** `{results['dataset']}`",
        "",
        f"**Device:** `{results['device']}`",
        "",
        f"**Random seed:** `{results['seed']}`",
        "",
        "Thresholds were calibrated using validation data.",
        "Final metrics were measured on a custom held-out test split.",
        "",
        "## Dataset splits",
        "",
        "| Split | Images |",
        "|---|---:|",
    ]

    for name, count in results["split_sizes"].items():
        lines.append(f"| {name} | {count} |")

    lines.extend([
        "",
        "## Image-level detection",
        "",
        "| Model | AUROC | AUPR | Recall | Precision | F1 | FN | FP |",
        "|---|---|---|---|---|---|---|---|",
    ])

    for name, metrics in results["image_level"].items():
        lines.append(
            f"| {name} | {_fmt(metrics['auroc'])} "
            f"| {_fmt(metrics['aupr'])} "
            f"| {_fmt(metrics['recall'])} "
            f"| {_fmt(metrics['precision'])} "
            f"| {_fmt(metrics['f1'])} "
            f"| {metrics['fn']} | {metrics['fp']} |"
        )

    if "fusion (OR)" in results["image_level"]:
        lines.extend([
            "",
            "Fusion uses hard decisions. Ranking metrics are omitted.",
        ])

    if results.get("localisation"):
        lines.extend([
            "",
            "## Defect localisation",
            "",
            "| Model | Pixel AUROC | Peak-hit rate | Mean IoU (top 1%) |",
            "|---|---|---|---|",
        ])

        for name, metrics in results["localisation"].items():
            lines.append(
                f"| {name} | {_fmt(metrics.get('pixel_auroc'))} "
                f"| {_fmt(metrics.get('peak_hit_rate'))} "
                f"| {_fmt(metrics.get('mean_iou'))} |"
            )

    if results.get("classifier_multiclass"):
        mc = results["classifier_multiclass"]

        lines.extend([
            "",
            "## Defect classification",
            "",
            f"- Macro recall: {_fmt(mc['macro_recall'])}",
            f"- Macro F1: {_fmt(mc['macro_f1'])}",
            f"- Accuracy: {_fmt(mc['accuracy'])}",
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "|---|---|---|---|---|",
        ])

        for label, metrics in mc["per_class"].items():
            lines.append(
                f"| {label} | {_fmt(metrics['precision'])} "
                f"| {_fmt(metrics['recall'])} "
                f"| {_fmt(metrics['f1'])} "
                f"| {metrics['support']} |"
            )

    lines.extend(["", "## Thresholds", ""])

    for name, value in results["thresholds"].items():
        if value is not None:
            lines.append(f"- {name}: `{value:.6g}`")

    for name, choice in results["threshold_choices"].items():
        lines.append(f"- {name}: {choice['rationale']}")

    if results.get("latency"):
        latency = results["latency"]

        lines.extend([
            "",
            "## Single-image inference latency",
            "",
            f"- Mean: {latency['mean_ms']:.2f} ms",
            f"- Median: {latency['p50_ms']:.2f} ms",
            f"- P95: {latency['p95_ms']:.2f} ms",
            f"- Images measured: {latency['n']}",
            f"- Device: {latency['device']}",
        ])

    if results.get("error_analysis"):
        errors = results["error_analysis"]

        lines.extend([
            "",
            "## Anomaly detector error analysis",
            "",
            f"- False negative panels: {len(errors['false_negatives'])}",
            f"- False positive panels: {len(errors['false_positives'])}",
            "",
        ])

        for failure in errors["false_negatives"]:
            lines.append(
                f"- `{Path(failure['path']).name}` "
                f"— {failure['true_class']}, "
                f"score {_fmt(failure['anomaly_score'])}"
            )

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate VisionQC models."
    )

    parser.add_argument("--config", required=True)
    parser.add_argument("--splits", default=None)
    parser.add_argument("--target-recall", type=float, default=0.90)
    parser.add_argument("--latency-n", type=int, default=25)

    args = parser.parse_args()

    if not 0 < args.target_recall <= 1:
        parser.error("Target recall must be between 0 and 1.")

    if args.latency_n < 0:
        parser.error("Latency sample count cannot be negative.")

    cfg = Config.from_yaml(args.config)

    set_seed(cfg.seed)

    device = get_device(cfg.device)
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    plots_dir = run_dir / "plots"

    manifest_path = (
        Path(args.splits)
        if args.splits
        else run_dir / "splits.json"
    )

    manifest = load_json(manifest_path)

    # Verify the saved manifest before evaluating trained models.
    _verify_no_leak(manifest)

    splits = manifest["splits"]
    classes = manifest["classes"]
    c2i = manifest["class_to_idx"]

    # Calibration and AUROC require both normal and defective images.
    for split_name in ("sup_val", "test"):
        labels = {
            record["is_defect"]
            for record in splits[split_name]
        }

        if labels != {0, 1}:
            raise ValueError(
                f"{split_name} must contain both normal "
                "and defective images."
            )

    backend = (
        cfg.decision.primary
        if cfg.decision.primary in {"padim", "autoencoder"}
        else "padim"
    )

    engine = InspectionEngine(
        run_dir,
        device,
        anomaly_backend=backend,
    )

    if not engine.has_classifier and not engine.has_anomaly:
        raise RuntimeError("No trained models found.")

    if list(engine.classes) != list(classes):
        raise ValueError(
            "Model classes do not match the split manifest."
        )

    results = {
        "run_name": cfg.run_name,
        "dataset": manifest["root"],
        "device": str(device),
        "seed": manifest["seed"],
        "config": str(args.config),
        "classes": classes,
        "holdout_frac": manifest["holdout_frac"],
        "val_frac": manifest["val_frac"],
        "split_sizes": {
            name: len(records)
            for name, records in splits.items()
        },
        "image_level": {},
        "localisation": {},
        "threshold_choices": {},
        "cost_false_negative": cfg.decision.cost_false_negative,
        "cost_false_positive": cfg.decision.cost_false_positive,
    }

    # Stage 1: select thresholds using validation data only.
    logger.info("Calibrating validation thresholds")

    val = collect(
        engine,
        splits["sup_val"],
        c2i,
        cfg,
        want_maps=False,
    )

    thresholds = Thresholds()

    cost_fn = cfg.decision.cost_false_negative
    cost_fp = cfg.decision.cost_false_positive

    if engine.has_anomaly:
        validate_scores(val["anomaly"], backend)

        choice = select_threshold_by_cost(
            val["y_binary"],
            val["anomaly"],
            cost_fn,
            cost_fp,
        )

        thresholds.anomaly = float(choice.threshold)

        results["threshold_choices"]["anomaly (min cost)"] = (
            choice.to_dict()
        )

        recall_choice = select_threshold_by_recall(
            val["y_binary"],
            val["anomaly"],
            args.target_recall,
        )

        results["threshold_choices"][
            f"anomaly (recall>={args.target_recall})"
        ] = recall_choice.to_dict()

        good_scores = [
            score
            for score, label in zip(
                val["anomaly"],
                val["y_binary"],
            )
            if label == 0
        ]

        thresholds.anomaly_p95_good = float(
            np.percentile(good_scores, 95)
        )

        curve = cost_curve(
            val["y_binary"],
            val["anomaly"],
            cost_fn,
            cost_fp,
        )

        plot_cost_curve(
            curve,
            thresholds.anomaly,
            cost_fn,
            cost_fp,
            plots_dir / "cost_curve.png",
        )

        plot_score_distribution(
            val["y_binary"],
            val["anomaly"],
            "Validation anomaly scores",
            plots_dir / "val_anomaly_scores.png",
            thresholds.anomaly,
        )

    if engine.has_classifier:
        validate_scores(val["clf_prob"], "classifier")

        choice = select_threshold_by_cost(
            val["y_binary"],
            val["clf_prob"],
            cost_fn,
            cost_fp,
        )

        thresholds.classifier = float(choice.threshold)

        results["threshold_choices"]["classifier (min cost)"] = (
            choice.to_dict()
        )

    # Ensure calibrated thresholds are valid, including zero.
    for name, enabled, value in (
        ("anomaly", engine.has_anomaly, thresholds.anomaly),
        ("classifier", engine.has_classifier, thresholds.classifier),
    ):
        if enabled and (value is None or not np.isfinite(value)):
            raise ValueError(f"Invalid calibrated {name} threshold.")

    engine.thresholds = thresholds
    results["thresholds"] = thresholds.to_dict()

    _write_json(
        thresholds.to_dict(),
        run_dir / "thresholds.json",
    )

    # Stage 2: evaluate the held-out test set with fixed thresholds.
    logger.info("Evaluating held-out test images")

    test = collect(
        engine,
        splits["test"],
        c2i,
        cfg,
        want_maps=True,
    )

    y = test["y_binary"]
    roc_curves = {}

    if engine.has_classifier:
        validate_scores(test["clf_prob"], "classifier")

        metrics = binary_metrics(
            y,
            test["clf_prob"],
            thresholds.classifier,
        )

        results["image_level"]["classifier"] = metrics.to_dict()

        logger.info("Classifier: %s", metrics.summary())

        curve = roc_points(y, test["clf_prob"])
        curve["auroc"] = metrics.auroc
        roc_curves["classifier"] = curve

        results["classifier_multiclass"] = multiclass_report(
            test["y_class"],
            test["clf_pred"],
            classes,
        )

        plot_confusion(
            results["classifier_multiclass"]["confusion_matrix"],
            classes,
            plots_dir / "confusion_matrix.png",
        )

    if engine.has_anomaly:
        validate_scores(test["anomaly"], backend)

        metrics = binary_metrics(
            y,
            test["anomaly"],
            thresholds.anomaly,
        )

        results["image_level"][backend] = metrics.to_dict()

        logger.info("%s: %s", backend, metrics.summary())

        curve = roc_points(y, test["anomaly"])
        curve["auroc"] = metrics.auroc
        roc_curves[backend] = curve

        plot_score_distribution(
            y,
            test["anomaly"],
            "Test anomaly scores",
            plots_dir / "test_anomaly_scores.png",
            thresholds.anomaly,
        )

        # Exclude defective images without ground-truth masks.
        valid_paths = {
            str(record["path"])
            for record in splits["test"]
            if not record["is_defect"] or record.get("mask")
        }

        valid_indices = [
            i for i, path in enumerate(test["paths"])
            if str(path) in valid_paths
            and test["amaps"][i] is not None
        ]

        masks = [test["masks"][i] for i in valid_indices]
        maps = [test["amaps"][i] for i in valid_indices]

        if masks and any(np.any(mask) for mask in masks):
            localisation = localisation_hit_rate(masks, maps)

            localisation["pixel_auroc"] = pixel_auroc(
                np.asarray(masks),
                np.asarray(maps),
            )

            localisation["n_images"] = len(masks)

            results["localisation"][backend] = localisation

    # Evaluate the combined inspection decision.
    if engine.has_classifier and engine.has_anomaly:
        results["image_level"]["fusion (OR)"] = evaluate_fusion(
            test,
            thresholds,
            classes,
        )

    if roc_curves:
        plot_roc(roc_curves, plots_dir / "roc.png")

    plot_history(
        run_dir / "classifier_history.json",
        plots_dir / "clf_history.png",
        ["train_loss", "val_loss", "val_macro_recall"],
        "Classifier training",
    )

    plot_history(
        run_dir / "autoencoder_history.json",
        plots_dir / "ae_history.png",
        ["train_mse", "val_mse"],
        "Autoencoder training",
    )

    # Measure inference latency separately from image loading.
    if args.latency_n > 0 and engine.has_anomaly:
        results["latency"] = measure_latency(
            engine,
            test["paths"],
            device,
            args.latency_n,
        )

    # Save examples of missed defects and false alarms.
    if engine.has_anomaly:
        results["error_analysis"] = dump_failures(
            engine,
            test,
            thresholds.anomaly,
            run_dir / "failures",
            classes,
        )

    # Export individual predictions for further analysis.
    with (run_dir / "predictions.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "path",
            "true_class",
            "is_defect",
            "clf_p_defect",
            "clf_pred_class",
            "anomaly_score",
        ])

        for i, path in enumerate(test["paths"]):
            pred = test["clf_pred"][i]

            writer.writerow([
                path,
                classes[test["y_class"][i]],
                test["y_binary"][i],
                test["clf_prob"][i],
                classes[pred] if pred is not None else "",
                test["anomaly"][i],
            ])

    # Save machine-readable metrics and the Markdown report.
    _write_json(results, run_dir / "results.json")
    write_markdown(results, run_dir / "results.md")

    logger.info("Evaluation complete.")
    logger.info("Results saved to %s", run_dir)


if __name__ == "__main__":
    main()
