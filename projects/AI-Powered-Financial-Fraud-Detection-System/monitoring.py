"""Production monitoring utilities for fraud-scoring data.

The module is deliberately model-agnostic: it reports distribution shift and
schema quality without silently changing a model or threshold.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DriftMetric:
    feature: str
    psi: float
    baseline_missing_rate: float
    current_missing_rate: float
    baseline_mean: float | None
    current_mean: float | None
    status: str


def _numeric_bins(baseline: pd.Series, bins: int) -> np.ndarray:
    values = pd.to_numeric(baseline, errors="coerce").dropna().to_numpy(dtype=float)
    if len(values) == 0:
        return np.array([-np.inf, np.inf])
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(values, quantiles))
    if len(edges) < 2:
        return np.array([-np.inf, np.inf])
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def population_stability_index(
    baseline: pd.Series,
    current: pd.Series,
    *,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Calculate PSI using baseline quantile bins and protected proportions."""
    edges = _numeric_bins(baseline, bins)
    baseline_counts, _ = np.histogram(pd.to_numeric(baseline, errors="coerce").dropna(), bins=edges)
    current_counts, _ = np.histogram(pd.to_numeric(current, errors="coerce").dropna(), bins=edges)
    baseline_share = (baseline_counts + epsilon) / (baseline_counts.sum() + epsilon * len(baseline_counts))
    current_share = (current_counts + epsilon) / (current_counts.sum() + epsilon * len(current_counts))
    return float(np.sum((current_share - baseline_share) * np.log(current_share / baseline_share)))


def data_quality_report(frame: pd.DataFrame, required_columns: set[str]) -> dict[str, Any]:
    """Return safe quality counters; it never fabricates or repairs records."""
    missing_columns = sorted(required_columns.difference(frame.columns))
    return {
        "rows": len(frame),
        "columns": len(frame.columns),
        "missing_columns": missing_columns,
        "duplicate_rows": int(frame.duplicated().sum()),
        "missing_values": {str(k): int(v) for k, v in frame.isna().sum().items() if v},
        "finite_numeric": {
            str(column): bool(np.isfinite(pd.to_numeric(frame[column], errors="coerce").dropna()).all())
            for column in frame.select_dtypes(include=["number"]).columns
        },
        "status": "fail" if missing_columns else "ok",
    }


def drift_report(
    baseline: pd.DataFrame,
    current: pd.DataFrame,
    *,
    features: list[str],
    psi_warning: float = 0.10,
    psi_critical: float = 0.25,
) -> dict[str, Any]:
    """Compare live data to a training/reference period with explicit thresholds."""
    rows: list[DriftMetric] = []
    for feature in features:
        if feature not in baseline or feature not in current:
            rows.append(DriftMetric(feature, float("nan"), 1.0, 1.0, None, None, "missing"))
            continue
        baseline_values = pd.to_numeric(baseline[feature], errors="coerce")
        current_values = pd.to_numeric(current[feature], errors="coerce")
        psi = population_stability_index(baseline_values, current_values)
        if psi >= psi_critical:
            status = "critical"
        elif psi >= psi_warning:
            status = "warning"
        else:
            status = "ok"
        rows.append(
            DriftMetric(
                feature=feature,
                psi=psi,
                baseline_missing_rate=float(baseline_values.isna().mean()),
                current_missing_rate=float(current_values.isna().mean()),
                baseline_mean=float(baseline_values.mean()) if baseline_values.notna().any() else None,
                current_mean=float(current_values.mean()) if current_values.notna().any() else None,
                status=status,
            )
        )
    summary = {
        "features": [asdict(row) for row in rows],
        "warning_count": sum(row.status == "warning" for row in rows),
        "critical_count": sum(row.status == "critical" for row in rows),
        "status": "critical" if any(row.status == "critical" for row in rows) else "warning" if any(row.status == "warning" for row in rows) else "ok",
    }
    return summary
