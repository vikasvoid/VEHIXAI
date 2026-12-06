"""Smoke tests for the Flask API behind the scroll-driven website."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "web"))
import pytest

pytest.importorskip("flask")
import server


@pytest.fixture(scope="module")
def client():
    return server.app.test_client()


def test_index_served(client):
    assert client.get("/").status_code == 200


def test_infer_fault_raises_alarm(client):
    d = client.get("/api/infer?state=1&severity=0.9&seed=3").get_json()
    assert d["alarm"] is True and d["fault"] == "bearing_wear"
    assert len(d["window"]) == 4 and len(d["window"][0]) == 400
    assert d["action"] in server.ACTIONS


def test_infer_healthy_is_clear(client):
    d = client.get("/api/infer?state=0&seed=5").get_json()
    assert d["alarm"] is False and d["fault"] == "healthy"


def test_rul_and_meta(client):
    r = client.get("/api/rul").get_json()
    lo, med, hi = r["bands"]["187"]
    assert lo <= med <= hi
    assert 0.9 < client.get("/api/meta").get_json()["metrics"]["diag_accuracy"] <= 1.0


def test_test_bench_sections_present(client):
    html = client.get("/").get_data(as_text=True)
    for sid in ("lab", "explain", "ensemble", "viva"):
        assert f'id="{sid}"' in html
    assert client.get("/lab.js").status_code == 200
