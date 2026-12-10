"""Drift metrics for SHAP attributions.

Everything here compares a reference matrix of SHAP values (rows = predictions,
columns = features) with a current one. None of it needs labels.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau

EPS = 1e-6


def importance(shap_values: np.ndarray) -> np.ndarray:
    """Global importance: mean absolute SHAP value per feature."""
    return np.abs(np.asarray(shap_values, dtype=float)).mean(axis=0)


def importance_share(shap_values: np.ndarray) -> np.ndarray:
    """Importance normalised to sum to 1, so batches of any size compare."""
    imp = importance(shap_values)
    total = imp.sum()
    if total <= 0:
        return np.full_like(imp, 1.0 / len(imp))
    return imp / total


def attribution_shift(ref_shap: np.ndarray, cur_shap: np.ndarray) -> float:
    """Total variation distance between the two importance shares.

    0 means the model leans on features in exactly the same proportions;
    1 means the weight has moved to entirely different features.
    """
    return float(0.5 * np.abs(importance_share(ref_shap) - importance_share(cur_shap)).sum())


def top_k(imp: np.ndarray, k: int) -> set:
    k = min(k, len(imp))
    return set(np.argsort(-imp, kind="stable")[:k].tolist())


def topk_overlap(ref_shap: np.ndarray, cur_shap: np.ndarray, k: int) -> float:
    """Share of the reference top-k features still in the current top-k."""
    k = min(k, ref_shap.shape[1])
    return len(top_k(importance(ref_shap), k) & top_k(importance(cur_shap), k)) / k


def rank_correlation(ref_shap: np.ndarray, cur_shap: np.ndarray) -> float:
    """Kendall's tau between the two global importance rankings."""
    tau, _ = kendalltau(importance(ref_shap), importance(cur_shap))
    return 1.0 if np.isnan(tau) else float(tau)


def _bin_edges(reference: np.ndarray, bins: int) -> np.ndarray:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        v = float(reference[0]) if len(reference) else 0.0
        edges = np.array([v - 0.5, v + 0.5])
    edges = edges.astype(float)
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index of `current` against `reference`.

    Bins come from reference quantiles. Rule of thumb: below 0.1 is stable,
    0.1 to 0.25 is a moderate shift, above 0.25 is a large one. The monitor
    does not rely on that rule; it calibrates its own thresholds.
    """
    reference = np.asarray(reference, dtype=float).ravel()
    current = np.asarray(current, dtype=float).ravel()
    edges = _bin_edges(reference, bins)
    ref_pct = np.histogram(reference, edges)[0] / max(len(reference), 1) + EPS
    cur_pct = np.histogram(current, edges)[0] / max(len(current), 1) + EPS
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def per_feature_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> np.ndarray:
    """PSI computed column by column."""
    return np.array([psi(reference[:, j], current[:, j], bins) for j in range(reference.shape[1])])
