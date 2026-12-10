import numpy as np
import pytest
from fastapi.testclient import TestClient

from shapdrift import ExplanationMonitor
from shapdrift import metrics as M
from shapdrift.api import create_app
from shapdrift.demo import build_app, build_demo, simulate_batch


# ---------- metrics ----------

def test_identical_attributions_have_no_shift():
    rng = np.random.default_rng(0)
    s = rng.normal(size=(200, 6))
    assert M.attribution_shift(s, s) == pytest.approx(0.0)
    assert M.topk_overlap(s, s, 3) == 1.0
    assert M.rank_correlation(s, s) == pytest.approx(1.0)


def test_moving_all_weight_gives_maximum_shift():
    a = np.zeros((10, 4)); a[:, 0] = 1.0
    b = np.zeros((10, 4)); b[:, 3] = 1.0
    assert M.attribution_shift(a, b) == pytest.approx(1.0)
    assert M.topk_overlap(a, b, 1) == 0.0


def test_psi_is_small_for_same_distribution_and_large_for_shifted():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=5000)
    assert M.psi(ref, rng.normal(size=5000)) < 0.02
    assert M.psi(ref, rng.normal(loc=1.5, size=5000)) > 0.5


def test_psi_handles_constant_reference():
    assert np.isfinite(M.psi(np.zeros(100), np.ones(100)))


# ---------- monitor ----------

@pytest.fixture(scope="module")
def demo():
    return build_demo()


def test_clean_batches_rarely_alarm(demo):
    monitor, X_live, cols = demo
    rng = np.random.default_rng(11)
    alarms = sum(monitor.check(simulate_batch(X_live, cols, 0.0, 50, rng)).drifted for _ in range(60))
    # six metrics at alpha = 0.01 each: allow a little slack for sampling noise
    assert alarms / 60 <= 0.10


def test_large_recalibration_is_detected(demo):
    monitor, X_live, cols = demo
    rng = np.random.default_rng(12)
    reports = [monitor.check(simulate_batch(X_live, cols, 0.3, 50, rng)) for _ in range(20)]
    assert sum(r.drifted for r in reports) / 20 >= 0.9
    assert sum(r.explanation_drift for r in reports) / 20 >= 0.8


def test_thresholds_are_cached_per_batch_size(demo):
    monitor, _, _ = demo
    assert monitor.thresholds_for(40) is monitor.thresholds_for(40)


def test_report_shape(demo):
    monitor, X_live, cols = demo
    r = monitor.check(X_live[:30])
    d = r.to_dict()
    assert set(d["metrics"]) == set(d["thresholds"])
    assert len(d["top_features_reference"]) == monitor.top_k
    assert r.summary().startswith(("OK", "DRIFT"))


def test_custom_explainer_and_validation():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 3))
    weights = np.array([3.0, 1.0, 0.1])
    monitor = ExplanationMonitor(
        model=None, reference_X=X,
        explain_fn=lambda Z: np.asarray(Z) * weights,
        predict_fn=lambda Z: np.asarray(Z) @ weights,
        top_k=2, n_calibration=100,
    )
    assert not monitor.check(rng.normal(size=(60, 3))).explanation_drift
    shifted = rng.normal(size=(60, 3)) * np.array([0.05, 1.0, 40.0])
    assert monitor.check(shifted).explanation_drift
    with pytest.raises(ValueError):
        monitor.check(rng.normal(size=(60, 2)))
    with pytest.raises(ValueError):
        monitor.check(rng.normal(size=(5, 3)))


# ---------- API ----------

def test_api_check_and_history():
    monitor, X_live, _ = build_demo()
    client = TestClient(create_app(monitor))
    assert client.get("/health").json() == {"status": "ok"}
    names = client.get("/api/info").json()["features"]

    r = client.post("/api/check", json={"rows": X_live[:40].tolist(), "source": "unit"})
    assert r.status_code == 200 and r.json()["batch_size"] == 40

    records = [dict(zip(names, row)) for row in X_live[:40].tolist()]
    assert client.post("/api/check", json={"records": records}).status_code == 200

    assert client.post("/api/check", json={"records": [{"nope": 1.0}] * 20}).status_code == 422
    assert client.post("/api/check", json={}).status_code == 422
    assert [h["source"] for h in client.get("/api/history").json()] == ["unit", None]


def test_demo_app_serves_dashboard_and_simulator():
    client = TestClient(build_app())
    assert "SHAP drift monitor" in client.get("/").text
    report = client.post("/api/demo/simulate?shift=0.3&size=50").json()
    assert report["source"] == "recalibrated +30%"
    assert report["drifted"]
