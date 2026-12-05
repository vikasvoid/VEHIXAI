import numpy as np

from evaluate import run_evaluation


def test_run_evaluation_returns_metrics_and_all_plots(tmp_path):
    results = run_evaluation(
        seed=7,
        output_dir=tmp_path,
        n_healthy=30,
        n_fault=12,
        rul_bootstrap_samples=30,
    )

    assert results["dataset"]["type"].startswith("synthetic")
    assert results["dataset"]["train_windows"] + results["dataset"]["test_windows"] == 66
    assert len(results["dataset"]["classes"]) == 4
    assert set(results["alarm_metrics"]) == {
        "vehixai_anomaly_detector",
        "threshold_alarm_baseline",
    }
    for metric_set in results["alarm_metrics"].values():
        assert 0.0 <= metric_set["accuracy"] <= 1.0
        assert 0.0 <= metric_set["precision"] <= 1.0
        assert 0.0 <= metric_set["recall"] <= 1.0
        assert 0.0 <= metric_set["f1"] <= 1.0
        assert 0.0 <= metric_set["false_alarm_rate"] <= 1.0

    diagnosis = results["diagnosis_metrics"]
    assert 0.0 <= diagnosis["accuracy"] <= 1.0
    assert 0.0 <= diagnosis["macro_precision"] <= 1.0
    assert 0.0 <= diagnosis["macro_recall"] <= 1.0
    assert 0.0 <= diagnosis["macro_f1"] <= 1.0
    assert np.asarray(diagnosis["confusion_matrix"]).shape == (4, 4)

    maintenance = results["rul_simulation"]["fixed_interval_baseline"]
    assert maintenance["assets_evaluated"] == 1
    assert maintenance["wasted_life_cycles"] >= 0
    assert maintenance["missed_failures"] in (0, 1)

    assert set(results["plots"]) == {
        "confusion_matrix",
        "score_histogram",
        "rul_simulated",
    }
    for plot_path in results["plots"].values():
        assert (tmp_path / plot_path.split("\\")[-1]).exists() or (
            tmp_path / plot_path.split("/")[-1]
        ).exists()
