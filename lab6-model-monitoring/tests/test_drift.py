"""Unit tests for the drift statistics themselves."""

import numpy as np
import pandas as pd

from src import drift


def test_psi_of_identical_distributions_is_zero():
    rng = np.random.default_rng(0)
    values = pd.Series(rng.normal(0, 1, 5000))
    edges = drift.quantile_bin_edges(values)
    psi = drift.numeric_psi(values, values, edges)
    assert psi < 1e-6


def test_psi_detects_a_mean_shift():
    rng = np.random.default_rng(0)
    reference = pd.Series(rng.normal(0, 1, 5000))
    shifted = pd.Series(rng.normal(1.5, 1, 5000))
    edges = drift.quantile_bin_edges(reference)
    psi = drift.numeric_psi(reference, shifted, edges)
    assert psi >= drift.PSI_SIGNIFICANT


def test_psi_small_shift_stays_below_significant():
    rng = np.random.default_rng(1)
    reference = pd.Series(rng.normal(0, 1, 5000))
    slightly = pd.Series(rng.normal(0.15, 1, 5000))
    edges = drift.quantile_bin_edges(reference)
    psi = drift.numeric_psi(reference, slightly, edges)
    assert psi < drift.PSI_SIGNIFICANT


def test_categorical_psi_detects_proportion_change():
    reference = {"1": 0.5, "2": 0.5}
    current = pd.Series(["1"] * 90 + ["2"] * 10)
    assert drift.categorical_psi(reference, current) > 0.25
    same = pd.Series(["1"] * 50 + ["2"] * 50)
    assert drift.categorical_psi(reference, same) < 1e-6


def test_ks_statistic_small_for_same_distribution_large_for_shift():
    rng = np.random.default_rng(2)
    reference = pd.Series(rng.normal(0, 1, 2000))
    same = pd.Series(rng.normal(0, 1, 2000))
    shifted = pd.Series(rng.normal(2.0, 1, 2000))
    assert drift.ks_statistic(reference, same)["statistic"] < 0.05
    result = drift.ks_statistic(reference, shifted)
    assert result["statistic"] > 0.5
    assert result["p_value"] < 0.001


def test_psi_verdict_thresholds():
    assert drift.psi_verdict(0.05) == "stable"
    assert drift.psi_verdict(0.15) == "moderate"
    assert drift.psi_verdict(0.30) == "significant"
