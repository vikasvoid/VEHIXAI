"""Evaluate VEHIXAI detection/diagnosis against simple maintenance baselines.

Run ``python evaluate.py`` from the repository root. Dataset metrics use a
deterministic held-out split from VEHIXAI's generated sensor dataset. The RUL
curve is explicitly simulated because the repository does not include recorded
vehicle life histories.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from src.vehixai.baselines import fixed_interval_maintenance, threshold_alarm
from src.vehixai.data import CLASSES, make_dataset
from src.vehixai.diagnose import Diagnoser
from src.vehixai.detect import AnomalyDetector
from src.vehixai.features import extract_all
from src.vehixai.rul import (
    TRUE_EOL_CYCLE,
    predict_rul,
    simulate_run_to_failure,
)


THRESHOLD_LIMITS = {"temp": 61.5, "cur": 10.5}
FIXED_MAINTENANCE_INTERVAL = 200


def _binary_metrics(actual, predicted):
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "false_alarm_rate": float(np.mean(predicted[actual == 0]))
        if np.any(actual == 0)
        else 0.0,
    }


def _save_plots(
    output_dir,
    y_test,
    diagnosis_predictions,
    anomaly_scores,
    rul_cycles,
    rul_medians,
    rul_lows,
    rul_highs,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    matrix = confusion_matrix(
        y_test,
        diagnosis_predictions,
        labels=np.arange(len(CLASSES)),
    )
    confusion_path = output_dir / "evaluation_confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set(
        xticks=np.arange(len(CLASSES)),
        yticks=np.arange(len(CLASSES)),
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        xlabel="Predicted class",
        ylabel="Actual class",
        title="VEHIXAI diagnosis confusion matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    midpoint = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > midpoint else "black",
            )
    fig.colorbar(image, ax=ax, label="Number of held-out windows")
    fig.tight_layout()
    fig.savefig(confusion_path, dpi=150)
    plt.close(fig)

    alarm_truth = np.asarray(y_test) != 0
    score_path = output_dir / "evaluation_score_histogram.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(
        anomaly_scores[~alarm_truth],
        bins=30,
        alpha=0.7,
        label="Healthy windows",
        density=True,
    )
    ax.hist(
        anomaly_scores[alarm_truth],
        bins=30,
        alpha=0.7,
        label="Fault windows",
        density=True,
    )
    ax.set(
        xlabel="VEHIXAI Isolation Forest anomaly score (higher = more anomalous)",
        ylabel="Density",
        title="Held-out anomaly score distribution",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(score_path, dpi=150)
    plt.close(fig)

    rul_path = output_dir / "evaluation_rul_simulated.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    actual_rul = np.maximum(TRUE_EOL_CYCLE - np.asarray(rul_cycles), 0)
    ax.plot(rul_cycles, actual_rul, "k--", label="Known simulator RUL")
    ax.plot(rul_cycles, rul_medians, "o-", label="Predicted median RUL")
    ax.fill_between(
        rul_cycles,
        rul_lows,
        rul_highs,
        alpha=0.2,
        label="Predicted 5th–95th percentile",
    )
    ax.set(
        xlabel="Cycle",
        ylabel="Remaining useful life (cycles)",
        title="RUL estimate on simulated trajectory (not vehicle telemetry)",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(rul_path, dpi=150)
    plt.close(fig)

    return {
        "confusion_matrix": str(confusion_path),
        "score_histogram": str(score_path),
        "rul_simulated": str(rul_path),
    }


def run_evaluation(
    seed=42,
    output_dir="docs/figures",
    n_healthy=900,
    n_fault=300,
    rul_bootstrap_samples=200,
):
    """Train and evaluate on a deterministic split; return metrics and plots."""
    windows, labels = make_dataset(
        n_healthy=n_healthy,
        n_fault=n_fault,
        seed=seed,
    )
    features = extract_all(windows)
    (
        windows_train,
        windows_test,
        features_train,
        features_test,
        y_train,
        y_test,
    ) = train_test_split(
        windows,
        features,
        labels,
        test_size=0.3,
        stratify=labels,
        random_state=seed,
    )

    detector = AnomalyDetector(seed=seed).fit(features_train[y_train == 0])
    diagnosis = Diagnoser(seed=seed).fit(features_train, y_train)
    anomaly_scores = detector.score(features_test)
    vehixai_alarm = anomaly_scores > detector.tau
    baseline_alarm = threshold_alarm(windows_test, THRESHOLD_LIMITS)
    anomaly_truth = y_test != 0

    diagnosis_predictions = diagnosis.predict(features_test)
    diagnosis_metrics = {
        "accuracy": float(accuracy_score(y_test, diagnosis_predictions)),
        "macro_precision": float(
            precision_score(
                y_test,
                diagnosis_predictions,
                labels=np.arange(len(CLASSES)),
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_test,
                diagnosis_predictions,
                labels=np.arange(len(CLASSES)),
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                y_test,
                diagnosis_predictions,
                labels=np.arange(len(CLASSES)),
                average="macro",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_test,
            diagnosis_predictions,
            labels=np.arange(len(CLASSES)),
        ).tolist(),
    }

    cycles, vhi = simulate_run_to_failure(seed=seed)
    rul_cycles = np.array([80, 120, 160, 200, 240])
    rul_predictions = np.array(
        [
            predict_rul(
                cycles,
                vhi,
                int(cycle),
                n_boot=rul_bootstrap_samples,
                horizon=500,
                seed=seed + index,
            )
            for index, cycle in enumerate(rul_cycles)
        ],
        dtype=float,
    )
    rul_lows, rul_medians, rul_highs = rul_predictions.T
    true_rul = np.maximum(TRUE_EOL_CYCLE - rul_cycles, 0)
    rul_mae = float(np.mean(np.abs(rul_medians - true_rul)))

    fixed_interval = fixed_interval_maintenance(
        np.array([TRUE_EOL_CYCLE]),
        FIXED_MAINTENANCE_INTERVAL,
    )
    plot_paths = _save_plots(
        output_dir,
        y_test,
        diagnosis_predictions,
        anomaly_scores,
        rul_cycles,
        rul_medians,
        rul_lows,
        rul_highs,
    )

    return {
        "dataset": {
            "type": "synthetic project-generated sensor windows",
            "train_windows": int(len(windows_train)),
            "test_windows": int(len(windows_test)),
            "classes": list(CLASSES),
        },
        "alarm_metrics": {
            "vehixai_anomaly_detector": _binary_metrics(
                anomaly_truth,
                vehixai_alarm,
            ),
            "threshold_alarm_baseline": _binary_metrics(
                anomaly_truth,
                baseline_alarm,
            ),
        },
        "diagnosis_metrics": diagnosis_metrics,
        "rul_simulation": {
            "method": "bootstrap polynomial prediction on simulated run-to-failure",
            "median_prediction_mae_cycles": rul_mae,
            "fixed_interval_baseline": fixed_interval,
            "fixed_interval_cycles": FIXED_MAINTENANCE_INTERVAL,
        },
        "plots": plot_paths,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="docs/figures")
    args = parser.parse_args()
    results = run_evaluation(seed=args.seed, output_dir=args.output_dir)

    dataset = results["dataset"]
    print("VEHIXAI evaluation (synthetic generated dataset)")
    print(
        f"Train/test windows: {dataset['train_windows']}/"
        f"{dataset['test_windows']}"
    )
    print("Classes:", ", ".join(dataset["classes"]))
    print("\nAnomaly alarm comparison (fault is positive):")
    for name, metrics in results["alarm_metrics"].items():
        print(
            f"  {name}: accuracy={metrics['accuracy']:.3f}, "
            f"precision={metrics['precision']:.3f}, "
            f"recall={metrics['recall']:.3f}, "
            f"F1={metrics['f1']:.3f}, "
            f"false-alarm-rate={metrics['false_alarm_rate']:.3f}"
        )
    metrics = results["diagnosis_metrics"]
    print("\nMulticlass fault diagnosis:")
    print(
        f"  accuracy={metrics['accuracy']:.3f}, "
        f"macro-precision={metrics['macro_precision']:.3f}, "
        f"macro-recall={metrics['macro_recall']:.3f}, "
        f"macro-F1={metrics['macro_f1']:.3f}"
    )
    print("  confusion matrix (rows=actual, columns=predicted):")
    for row in metrics["confusion_matrix"]:
        print("   ", row)
    rul = results["rul_simulation"]
    print("\nSimulated RUL and fixed-interval baseline:")
    print(
        f"  bootstrap median RUL MAE={rul['median_prediction_mae_cycles']:.1f} "
        "cycles (simulator only)"
    )
    print(
        f"  fixed interval={rul['fixed_interval_cycles']} cycles; "
        f"wasted healthy life={rul['fixed_interval_baseline']['wasted_life_cycles']} "
        f"cycles; missed failures="
        f"{rul['fixed_interval_baseline']['missed_failures']}"
    )
    print("\nPlots:")
    for name, path in results["plots"].items():
        print(f"  {name}: {path}")
    print("\nWarning: generated/simulated data only; not real-vehicle performance.")


if __name__ == "__main__":
    main()
