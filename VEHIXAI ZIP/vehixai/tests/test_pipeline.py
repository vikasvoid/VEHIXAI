import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from vehixai.pipeline import Vehixai
from vehixai.decision import decide, platform_action


def test_pipeline_targets():
    r = Vehixai().train().evaluate()
    assert r["false_alarm_rate"] < 0.10
    assert r["diag_accuracy"] > 0.90


def test_decision_engine():
    assert decide(0.1) == "MONITOR"
    assert decide(5.0) == "IMMEDIATE ACTION"
    assert decide(0.1, rul5=10) == "IMMEDIATE ACTION"
    assert platform_action(["MONITOR", "INSPECT"]) == "INSPECT"


def test_conformal_safe_rate():
    from vehixai.conformal import evaluate
    r = evaluate(n_cal=30, n_test=30)
    assert r["cal_safe_rate"] >= r["raw_safe_rate"]
