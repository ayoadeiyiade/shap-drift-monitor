"""Label-free explanation drift monitoring.

The monitor keeps a baseline of SHAP attributions from data the model is known
to handle well. Each new batch is explained the same way and compared with that
baseline. Alarm thresholds are not rules of thumb: they are calibrated by
replaying windows of held-out reference data through the same comparison, so
the false alarm rate on undrifted data is controlled at roughly `alpha`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import metrics as M

# metric name -> direction in which it gets worse
METRIC_DIRECTIONS = {
    "attribution_shift": "up",
    "max_attribution_psi": "up",
    "topk_overlap": "down",
    "rank_correlation": "down",
    "max_input_psi": "up",
    "prediction_psi": "up",
}

EXPLANATION_METRICS = ("attribution_shift", "max_attribution_psi", "topk_overlap", "rank_correlation")
CONTEXT_METRICS = ("max_input_psi", "prediction_psi")


def _as_2d(shap_values, n_rows: int) -> np.ndarray:
    """Turn the many shapes SHAP returns into (rows, features).

    Binary classifiers can come back as a list of two arrays or a 3-D array
    with a class axis; the positive class is used in both cases.
    """
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    if hasattr(shap_values, "values"):
        shap_values = shap_values.values
    arr = np.asarray(shap_values, dtype=float)
    if arr.ndim == 3:
        arr = arr[..., -1] if arr.shape[0] == n_rows else arr[-1]
    return arr


def tree_explainer(model) -> Callable[[np.ndarray], np.ndarray]:
    """SHAP TreeExplainer wrapped to always return (rows, features)."""
    import shap

    explainer = shap.TreeExplainer(model)

    def explain(X):
        X = np.asarray(X, dtype=float)
        return _as_2d(explainer.shap_values(X), len(X))

    return explain


def _default_predict(model) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    if hasattr(model, "predict_proba"):
        return lambda X: np.asarray(model.predict_proba(X))[:, -1]
    if hasattr(model, "predict"):
        return lambda X: np.asarray(model.predict(X), dtype=float)
    return None


@dataclass
class DriftReport:
    batch_size: int
    metrics: Dict[str, float]
    thresholds: Dict[str, float]
    alerts: List[str]
    drifted: bool
    explanation_drift: bool
    top_features_reference: List[str]
    top_features_current: List[str]
    feature_attribution_psi: Dict[str, float]
    checked_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        if not self.alerts:
            return f"OK: no drift in a batch of {self.batch_size}"
        return f"DRIFT in a batch of {self.batch_size}: " + ", ".join(self.alerts)


class ExplanationMonitor:
    """Watch a model's SHAP explanations for drift, without labels.

    Parameters
    ----------
    model:
        A fitted model. Tree models (scikit-learn, XGBoost, LightGBM) work out
        of the box through SHAP's TreeExplainer.
    reference_X:
        Data the model is known to behave well on, for example its validation
        set. It is split in two: one half becomes the baseline, the other is
        used to calibrate alarm thresholds.
    feature_names:
        Optional names, used in reports.
    explain_fn:
        Optional function X -> SHAP matrix (rows, features), for models
        TreeExplainer cannot handle.
    predict_fn:
        Optional function X -> scores, used for the prediction drift context
        metric. Defaults to the positive class of `predict_proba`.
    top_k:
        How many top features the overlap metric tracks.
    alpha:
        Target false alarm rate per metric on undrifted data.
    n_calibration:
        Number of replayed reference windows used to set thresholds.
    """

    def __init__(
        self,
        model,
        reference_X,
        feature_names: Optional[Sequence[str]] = None,
        explain_fn: Optional[Callable] = None,
        predict_fn: Optional[Callable] = None,
        top_k: int = 5,
        alpha: float = 0.01,
        n_calibration: int = 300,
        bins: int = 10,
        random_state: int = 0,
    ):
        X = np.asarray(reference_X, dtype=float)
        if X.ndim != 2 or len(X) < 40:
            raise ValueError("reference_X needs at least 40 rows and 2 dimensions")
        if not 0 < alpha < 0.5:
            raise ValueError("alpha must be between 0 and 0.5")

        self.model = model
        self.feature_names = [str(n) for n in feature_names] if feature_names is not None else [f"f{i}" for i in range(X.shape[1])]
        if len(self.feature_names) != X.shape[1]:
            raise ValueError("feature_names does not match the number of columns")
        self.explain = explain_fn or tree_explainer(model)
        self.predict = predict_fn or _default_predict(model)
        self.top_k = min(top_k, X.shape[1])
        self.alpha = alpha
        self.n_calibration = n_calibration
        self.bins = bins
        self._rng = np.random.default_rng(random_state)

        order = self._rng.permutation(len(X))
        half = len(X) // 2
        self.baseline_X = X[order[:half]]
        self.pool_X = X[order[half:]]
        self.baseline_shap = self.explain(self.baseline_X)
        self.pool_shap = self.explain(self.pool_X)
        if self.predict is not None:
            self.baseline_pred = self.predict(self.baseline_X)
            self.pool_pred = self.predict(self.pool_X)
        self._threshold_cache: Dict[int, Dict[str, float]] = {}

    # ---- core comparison -------------------------------------------------

    def _compare(self, X, shap_values, preds) -> Dict[str, float]:
        out = {
            "attribution_shift": M.attribution_shift(self.baseline_shap, shap_values),
            "max_attribution_psi": float(M.per_feature_psi(self.baseline_shap, shap_values, self.bins).max()),
            "topk_overlap": M.topk_overlap(self.baseline_shap, shap_values, self.top_k),
            "rank_correlation": M.rank_correlation(self.baseline_shap, shap_values),
            "max_input_psi": float(M.per_feature_psi(self.baseline_X, X, self.bins).max()),
        }
        if preds is not None:
            out["prediction_psi"] = M.psi(self.baseline_pred, preds, self.bins)
        return out

    # ---- calibration -----------------------------------------------------

    def thresholds_for(self, batch_size: int) -> Dict[str, float]:
        """Alarm thresholds for batches of this size, calibrated once and cached.

        Windows of `batch_size` rows are drawn from the held-out reference
        half and compared with the baseline exactly as a live batch would be.
        The threshold for each metric is the (1 - alpha) quantile of what
        undrifted data produces (alpha quantile for metrics that drop).
        """
        if batch_size in self._threshold_cache:
            return self._threshold_cache[batch_size]
        rows = []
        for _ in range(self.n_calibration):
            idx = self._rng.integers(0, len(self.pool_X), size=batch_size)
            preds = self.pool_pred[idx] if self.predict is not None else None
            rows.append(self._compare(self.pool_X[idx], self.pool_shap[idx], preds))
        thresholds = {}
        for name in rows[0]:
            values = np.array([r[name] for r in rows])
            q = self.alpha if METRIC_DIRECTIONS[name] == "down" else 1 - self.alpha
            thresholds[name] = float(np.quantile(values, q))
        self._threshold_cache[batch_size] = thresholds
        return thresholds

    # ---- public API ------------------------------------------------------

    def check(self, X_batch) -> DriftReport:
        """Explain a new batch and report whether its explanations drifted."""
        X = np.asarray(X_batch, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError(f"batch must have {len(self.feature_names)} columns")
        if len(X) < 10:
            raise ValueError("batch needs at least 10 rows for a meaningful comparison")

        shap_values = self.explain(X)
        preds = self.predict(X) if self.predict is not None else None
        values = self._compare(X, shap_values, preds)
        thresholds = self.thresholds_for(len(X))

        alerts = []
        for name, value in values.items():
            limit = thresholds[name]
            worse = value > limit if METRIC_DIRECTIONS[name] == "up" else value < limit
            if worse:
                alerts.append(name)

        attr_psi = M.per_feature_psi(self.baseline_shap, shap_values, self.bins)
        ref_imp, cur_imp = M.importance(self.baseline_shap), M.importance(shap_values)
        names = self.feature_names
        return DriftReport(
            batch_size=len(X),
            metrics={k: round(v, 6) for k, v in values.items()},
            thresholds={k: round(v, 6) for k, v in thresholds.items()},
            alerts=alerts,
            drifted=bool(alerts),
            explanation_drift=any(a in EXPLANATION_METRICS for a in alerts),
            top_features_reference=[names[i] for i in np.argsort(-ref_imp)[: self.top_k]],
            top_features_current=[names[i] for i in np.argsort(-cur_imp)[: self.top_k]],
            feature_attribution_psi={
                names[i]: round(float(attr_psi[i]), 6) for i in np.argsort(-attr_psi)[:10]
            },
        )
