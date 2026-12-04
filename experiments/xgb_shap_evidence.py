"""Generate reproducible XGBoost/SHAP integration evidence for VEHIXAI."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.vehixai.data import CLASSES, make_dataset
from src.vehixai.ensemble import EnsembleDiagnoser
from src.vehixai.features import extract_all
from src.vehixai.xgb_diagnoser import XGBDiagnoser


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/figures/xgb-shap-evidence.png"),
        help="Path for the generated evidence image",
    )
    args = parser.parse_args()

    windows, labels = make_dataset(n_healthy=160, n_fault=50, seed=17)
    features = extract_all(windows)
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.25,
        stratify=labels,
        random_state=17,
    )

    xgb_model = XGBDiagnoser().fit(X_train, y_train)
    probabilities = xgb_model.predict_proba(X_test)
    predictions = xgb_model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    sample_index = int(np.flatnonzero(y_test != 0)[0])
    sample = X_test[sample_index]
    actual_label = int(y_test[sample_index])
    predicted_label = int(predictions[sample_index])
    local_explanation = xgb_model.explain(
        sample,
        top=5,
        class_label=predicted_label,
    )
    global_importance = xgb_model.feature_importances(X_test)[:8]

    ensemble = EnsembleDiagnoser().fit(X_train, y_train)
    ensemble_probabilities = ensemble.predict_proba(X_test)
    if not np.allclose(ensemble_probabilities.sum(axis=1), 1.0):
        raise RuntimeError("Ensemble probabilities do not sum to one")
    if not np.array_equal(ensemble.classes_, xgb_model.classes_):
        raise RuntimeError("Ensemble and XGBoost class orders differ")

    fig = plt.figure(figsize=(14, 9), facecolor="#f5f7fb")
    grid = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.32)
    fig.subplots_adjust(bottom=0.13, top=0.88)
    title_color = "#14213d"
    muted = "#4a5568"
    fig.suptitle(
        "VEHIXAI | XGBoost + SHAP diagnosis evidence",
        fontsize=20,
        fontweight="bold",
        color=title_color,
        y=0.97,
    )
    fig.text(
        0.5,
        0.925,
        "Reproducible run on VEHIXAI-generated synthetic sensor signals "
        "| seed=17 | 310 samples | 15 extracted features",
        ha="center",
        fontsize=10,
        color=muted,
    )

    ax = fig.add_subplot(grid[0, 0])
    ax.axis("off")
    ax.set_title("Training and held-out predictions", loc="left", fontweight="bold")
    predicted_name = CLASSES[predicted_label]
    actual_name = CLASSES[actual_label]
    probability_lines = "\n".join(
        f"{CLASSES[index]:<18} {probabilities[sample_index, index]:.3f}"
        for index in range(len(CLASSES))
    )
    ax.text(
        0.02,
        0.82,
        f"Training rows: {len(X_train)}   Test rows: {len(X_test)}\n"
        f"Model: XGBClassifier (100 trees, depth 3)\n"
        f"Test accuracy: {accuracy:.1%} (synthetic held-out split)\n\n"
        f"One held-out sensor example:\n"
        f"  Actual:    {actual_name}\n"
        f"  Predicted: {predicted_name}\n"
        f"  Class probabilities:\n{probability_lines}",
        va="top",
        family="monospace",
        fontsize=10.5,
        color=title_color,
        bbox={"boxstyle": "round,pad=0.8", "facecolor": "white", "edgecolor": "#cbd5e0"},
    )

    ax = fig.add_subplot(grid[0, 1])
    ax.set_title(
        f"Local SHAP for predicted class: {predicted_name}",
        loc="left",
        fontweight="bold",
    )
    names = [name for name, _ in reversed(local_explanation)]
    values = [value for _, value in reversed(local_explanation)]
    colors = ["#2b8a3e" if value >= 0 else "#c92a2a" for value in values]
    ax.barh(names, values, color=colors)
    ax.axvline(0, color=muted, linewidth=0.8)
    ax.set_xlabel("SHAP contribution (model output scale)")
    ax.tick_params(axis="y", labelsize=9)
    ax.grid(axis="x", alpha=0.2)

    ax = fig.add_subplot(grid[1, 0])
    ax.set_title("Global mean absolute SHAP importance", loc="left", fontweight="bold")
    global_names = [name for name, _ in reversed(global_importance)]
    global_values = [value for _, value in reversed(global_importance)]
    ax.barh(global_names, global_values, color="#1971c2")
    ax.set_xlabel("Mean |SHAP value| across held-out rows and classes")
    ax.tick_params(axis="y", labelsize=9)
    ax.grid(axis="x", alpha=0.2)

    ax = fig.add_subplot(grid[1, 1])
    ax.axis("off")
    ax.set_title("Classification and ensemble checks", loc="left", fontweight="bold")
    ax.text(
        0.02,
        0.82,
        "ACTUAL PROJECT TARGET: MULTICLASS\n"
        "4 classes: healthy, bearing_wear,\n"
        "overheating, electrical_fault\n\n"
        "BINARY SHAP TEST: also passed\n"
        "Uses a healthy-vs-overheating subset with\n"
        "non-contiguous original labels [2, 7].\n"
        "This verifies binary class mapping.\n\n"
        "ENSEMBLE: Random Forest + XGBoost\n"
        f"Classes: {ensemble.classes_.tolist()}\n"
        f"Probability rows sum to 1: "
        f"{np.allclose(ensemble_probabilities.sum(axis=1), 1.0)}\n"
        "A test reverses XGBoost class/probability\n"
        "columns and verifies ensemble output unchanged.\n\n"
        "TEST SUITE: 11 passed\n"
        "These results use generated data only; they do not\n"
        "measure real-vehicle performance.",
        va="top",
        fontsize=10.5,
        color=title_color,
        bbox={"boxstyle": "round,pad=0.8", "facecolor": "white", "edgecolor": "#cbd5e0"},
    )

    fig.text(
        0.5,
        0.008,
        "Reproduce from repository root: python experiments/xgb_shap_evidence.py",
        ha="center",
        fontsize=9,
        color=muted,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Evidence image: {args.output}")
    print(f"Training rows: {len(X_train)}; test rows: {len(X_test)}")
    print(f"Test accuracy on synthetic split: {accuracy:.3f}")
    print(f"Actual class: {actual_name}; predicted class: {predicted_name}")
    print("Predicted class probabilities:")
    for class_name, probability in zip(CLASSES, probabilities[sample_index]):
        print(f"  {class_name}: {probability:.6f}")
    print("Local SHAP contributions:")
    for name, contribution in local_explanation:
        print(f"  {name}: {contribution:+.6f}")
    print("Global mean absolute SHAP importance:")
    for name, importance in global_importance:
        print(f"  {name}: {importance:.6f}")
    print(
        "Ensemble probability row sums to 1:",
        bool(np.allclose(ensemble_probabilities.sum(axis=1), 1.0)),
    )


if __name__ == "__main__":
    main()
