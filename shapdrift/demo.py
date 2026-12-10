"""Self-contained demo: a breast cancer classifier, its monitor, and a shift simulator.

    python -m shapdrift.demo serve     # dashboard at http://localhost:8000
    python -m shapdrift.demo run       # prints a detection table, no server

The simulated shift mimics a scanner or lab recalibration: every "worst ..."
measurement is read a fixed percentage higher than before. No labels are used
anywhere in the monitoring.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from fastapi import Query
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

from .api import create_app
from .monitor import ExplanationMonitor
from .store import ReportStore


def build_demo(random_state: int = 0):
    data = load_breast_cancer()
    X, y, names = data.data, data.target, list(data.feature_names)
    X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.6, random_state=random_state, stratify=y)
    X_ref, X_live = train_test_split(X_rest, test_size=0.4, random_state=random_state + 1)
    model = GradientBoostingClassifier(random_state=random_state).fit(X_train, y_train)
    monitor = ExplanationMonitor(model, X_ref, feature_names=names, top_k=5, alpha=0.01, random_state=random_state)
    shift_cols = [i for i, n in enumerate(names) if n.startswith("worst")]
    return monitor, X_live, shift_cols


def simulate_batch(X_live, shift_cols, shift: float, size: int, rng) -> np.ndarray:
    batch = X_live[rng.integers(0, len(X_live), size=size)].copy()
    batch[:, shift_cols] *= 1.0 + shift
    return batch


def build_app(store_path: str = ":memory:"):
    monitor, X_live, shift_cols = build_demo()
    app = create_app(monitor, ReportStore(store_path), title="SHAP drift monitor (demo)")
    rng = np.random.default_rng(42)

    @app.get("/api/demo/available", include_in_schema=False)
    def available():
        return {"demo": True}

    @app.post("/api/demo/simulate")
    def simulate(
        shift: float = Query(0.0, ge=0.0, le=1.0, description="Recalibration size, e.g. 0.2 = readings 20% higher"),
        size: int = Query(50, ge=10, le=500),
    ):
        """Send one simulated batch through the monitor and store the report."""
        batch = simulate_batch(X_live, shift_cols, shift, size, rng)
        report = monitor.check(batch).to_dict()
        label = "clean" if shift == 0 else f"recalibrated +{round(shift * 100)}%"
        report["id"] = app.state.store.add(report, label)
        report["source"] = label
        return report

    return app


def run_table(trials: int = 50, size: int = 50) -> None:
    monitor, X_live, shift_cols = build_demo()
    rng = np.random.default_rng(7)
    print(f"{'shift':>7}  {'any alarm':>9}  {'explanation alarm':>17}  {'input alarm':>11}")
    for shift in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30):
        any_a = expl = inp = 0
        for _ in range(trials):
            r = monitor.check(simulate_batch(X_live, shift_cols, shift, size, rng))
            any_a += r.drifted
            expl += r.explanation_drift
            inp += "max_input_psi" in r.alerts
        print(f"{shift:>6.0%}  {any_a / trials:>9.0%}  {expl / trials:>17.0%}  {inp / trials:>11.0%}")


def main():
    parser = argparse.ArgumentParser(prog="shapdrift-demo")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_serve = sub.add_parser("serve", help="Run the dashboard and API")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    p_run = sub.add_parser("run", help="Print a detection table")
    p_run.add_argument("--trials", type=int, default=50)
    args = parser.parse_args()

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run(build_app(), host=args.host, port=args.port)
    else:
        run_table(args.trials)


if __name__ == "__main__":
    main()
