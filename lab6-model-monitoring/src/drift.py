"""Drift statistics: PSI and the Kolmogorov-Smirnov test.

These are the same statistics the common monitoring libraries
(Evidently included) compute under the hood. They are implemented
directly here so every number in the monitoring ledger is testable
in isolation and the pipeline carries no heavy reporting dependency.

Population Stability Index (PSI):
  PSI = sum over bins of (actual% - expected%) * ln(actual% / expected%)
  Rules of thumb used across the industry:
    below 0.10   no meaningful shift
    0.10 - 0.25  moderate shift, watch
    0.25 +       significant shift, act
Numeric features are binned on the reference window's deciles, so
each reference bin holds about 10% of the reference mass by
construction. Probabilities of exactly 0 are floored so the log
stays finite.
"""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25
_EPSILON = 1e-4


def population_stability_index(expected: np.ndarray, actual: np.ndarray) -> float:
    """PSI between two aligned proportion vectors."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = np.clip(expected / expected.sum(), _EPSILON, None)
    actual = np.clip(actual / actual.sum(), _EPSILON, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def quantile_bin_edges(reference: pd.Series, n_bins: int = 10) -> np.ndarray:
    """Interior bin edges from the reference distribution's quantiles."""
    quantiles = np.linspace(0, 1, n_bins + 1)[1:-1]
    edges = np.unique(np.quantile(reference.astype(float), quantiles))
    return edges


def binned_proportions(values: pd.Series, edges: np.ndarray) -> np.ndarray:
    """Proportion of values falling in each bin defined by edges."""
    counts, _ = np.histogram(
        values.astype(float), bins=np.concatenate(([-np.inf], edges, [np.inf]))
    )
    return counts / max(len(values), 1)


def numeric_psi(
    reference: pd.Series, current: pd.Series, edges: np.ndarray
) -> float:
    """PSI for a numeric feature against precomputed reference bins."""
    return population_stability_index(
        binned_proportions(reference, edges), binned_proportions(current, edges)
    )


def categorical_proportions(series: pd.Series) -> dict[str, float]:
    """Category proportions as a plain dict, sorted by category."""
    counts = series.value_counts(normalize=True).sort_index()
    return {str(key): float(value) for key, value in counts.items()}


def categorical_psi(
    reference_proportions: dict[str, float], current: pd.Series
) -> float:
    """PSI for a categorical feature, aligning on the union of categories."""
    current_proportions = categorical_proportions(current)
    categories = sorted(set(reference_proportions) | set(current_proportions))
    expected = np.array([reference_proportions.get(c, 0.0) for c in categories])
    actual = np.array([current_proportions.get(c, 0.0) for c in categories])
    return population_stability_index(expected, actual)


def ks_statistic(reference: pd.Series, current: pd.Series) -> dict:
    """Two-sample Kolmogorov-Smirnov statistic and p-value."""
    result = ks_2samp(reference.astype(float), current.astype(float))
    return {"statistic": float(result.statistic), "p_value": float(result.pvalue)}


def psi_verdict(psi: float) -> str:
    """Map a PSI value to the stable / moderate / significant verdict."""
    if psi >= PSI_SIGNIFICANT:
        return "significant"
    if psi >= PSI_MODERATE:
        return "moderate"
    return "stable"
