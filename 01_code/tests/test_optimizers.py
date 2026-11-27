"""Tests for optimizers, covariance estimators, and the walk-forward clock.

The walk-forward tests check two separate facts. A weight dated t is computed
from a window that ends on t, and mutating returns after t leaves that weight
unchanged. They also check that the new target earns the following return
rather than the return on the rebalance date itself.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.convex_optimizers import (
    equal_weight,
    global_minimum_variance,
    inverse_volatility,
    maximum_sharpe,
    mean_variance,
    mean_variance_l2,
)
from core.covariance_estimators import (
    denoise_correlation,
    estimate_covariance,
    sample_covariance,
)
from core.data_loader import load_config
from core.hrp_optimizer import (
    cluster_linkage,
    correlation_distance,
    hierarchical_risk_parity,
    quasi_diagonalize,
)
from core.portfolio_metrics import (
    annualized_return,
    effective_number_of_bets,
    herfindahl_hirschman,
    max_drawdown,
)
from core.walk_forward_engine import run_walk_forward, trailing_window
from scipy.cluster.hierarchy import leaves_list

OPTIMIZERS = ("equal_weight", "ivp", "gmv", "mvo", "mvo_l2", "max_sharpe", "hrp")
COVARIANCES = ("sample", "ledoit_wolf", "rmt")


def test_config_declares_the_study_contract() -> None:
    """The yaml, not the Python modules, owns the study parameters."""
    config = load_config()
    assert config["universe"] == [
        "SPY",
        "QQQ",
        "IWM",
        "EFA",
        "EEM",
        "TLT",
        "IEF",
        "LQD",
        "HYG",
        "GLD",
        "DBC",
        "VNQ",
    ]
    assert config["dates"]["start"] == "2015-01-01"
    assert config["dates"]["end"] == "2026-10-31"
    assert config["estimation_window_days"] == 252
    assert config["rebalance_freq"] == "ME"
    assert config["transaction_cost_bps"] == 5.0
    assert config["linkage_method"] in {"single", "ward"}


def test_correlation_distance_endpoints() -> None:
    """Perfect correlation is distance zero and perfect negative is distance one."""
    corr = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, -1.0], [0.0, -1.0, 1.0]])
    distance = correlation_distance(corr)
    assert distance[0, 1] == pytest.approx(0.0)
    assert distance[0, 2] == pytest.approx(np.sqrt(0.5))
    assert distance[1, 2] == pytest.approx(1.0)
    assert np.allclose(np.diag(distance), 0.0)


@pytest.mark.parametrize("method", ["single", "ward"])
def test_quasi_diagonalization_matches_scipy_leaves(method: str) -> None:
    """Seriation recovers the same leaf order scipy uses for the dendrogram."""
    rng = np.random.default_rng(0)
    factor = rng.normal(size=(8, 8))
    cov = factor @ factor.T + np.eye(8)
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)
    tree = cluster_linkage(corr, method)
    assert quasi_diagonalize(tree) == leaves_list(tree).tolist()


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_optimizers_are_long_only_and_fully_invested(optimizer: str) -> None:
    """Every allocator returns a point on the probability simplex."""
    rng = np.random.default_rng(7)
    for n_assets in (2, 5, 12):
        cov = _random_pd(n_assets, rng)
        mean = rng.normal(0.0004, 0.001, size=n_assets)
        weights = _allocate(optimizer, mean, cov)
        assert abs(float(weights.sum()) - 1.0) < 1e-8
        assert np.all(weights >= -1e-12)
        assert np.all(weights <= 1.0 + 1e-12)


def test_inverse_volatility_and_minimum_variance_on_a_diagonal() -> None:
    """Diagonal closed forms: IVP uses 1/sigma and GMV uses 1/variance."""
    cov = np.diag([1.0, 4.0, 16.0])
    volatility = inverse_volatility(cov)
    expected_vol = np.array([1.0, 0.5, 0.25])
    expected_vol /= expected_vol.sum()
    np.testing.assert_allclose(volatility, expected_vol, atol=1e-10)

    minimum = global_minimum_variance(cov)
    expected_var = np.array([1.0, 0.25, 0.0625])
    expected_var /= expected_var.sum()
    np.testing.assert_allclose(minimum, expected_var, atol=1e-6)


def test_maximum_sharpe_on_a_diagonal_and_when_all_premia_are_negative() -> None:
    """Positive premia recover inverse-variance tilt; negative premia fall back to GMV."""
    cov = np.diag([1.0, 4.0, 16.0])
    mean = np.array([0.10, 0.10, 0.10])
    sharpe = maximum_sharpe(mean, cov)
    expected = mean / np.diag(cov)
    expected /= expected.sum()
    np.testing.assert_allclose(sharpe, expected, atol=1e-6)

    fallback = maximum_sharpe(np.array([-0.2, -0.1, -0.05]), cov)
    np.testing.assert_allclose(fallback, global_minimum_variance(cov), atol=1e-6)


def test_large_l2_penalty_collapses_to_equal_weight() -> None:
    """An L2 penalty that dominates mean and variance removes concentration."""
    rng = np.random.default_rng(3)
    cov = _random_pd(6, rng)
    mean = rng.normal(0.001, 0.002, size=6)
    weights = mean_variance_l2(mean, cov, risk_aversion=5.0, l2_penalty=1.0e6, annualization_factor=252)
    np.testing.assert_allclose(weights, equal_weight(6), atol=2.5e-3)


def test_hrp_two_asset_inverse_variance_split() -> None:
    """Two uncorrelated assets are split by inverse variance.

    Variances 1 and 4 give cluster variances 1 and 4, so
    alpha = 1 - 1 / 5 = 0.8 on the lower-variance asset.
    """
    weights = hierarchical_risk_parity(np.diag([1.0, 4.0]), "single")
    np.testing.assert_allclose(weights, np.array([0.8, 0.2]), atol=1e-8)


def test_hrp_recovers_block_diagonal_weights() -> None:
    """Two internally correlated, mutually uncorrelated blocks have a known split.

    Each block has identical variances, so inverse-variance weights inside the
    block are one half. The cluster variances are

        V_A = 0.5^2 * (0.01 + 0.01) + 2 * 0.5 * 0.5 * 0.009 = 0.0095
        V_B = 0.5^2 * (0.04 + 0.04) + 2 * 0.5 * 0.5 * 0.036 = 0.038

    and alpha = 1 - 0.0095 / 0.0475 = 0.8. Assets in A therefore receive 0.4
    and assets in B receive 0.1.
    """
    block_a = 0.01 * np.array([[1.0, 0.9], [0.9, 1.0]])
    block_b = 0.04 * np.array([[1.0, 0.9], [0.9, 1.0]])
    cov = np.zeros((4, 4))
    cov[:2, :2] = block_a
    cov[2:, 2:] = block_b
    weights = hierarchical_risk_parity(cov, "single")
    np.testing.assert_allclose(weights, np.array([0.4, 0.4, 0.1, 0.1]), atol=1e-8)


@pytest.mark.parametrize("method", COVARIANCES)
@pytest.mark.parametrize("shape", [(80, 5), (20, 30), (252, 12)])
def test_covariance_estimators_are_symmetric_and_psd(method: str, shape: tuple[int, int]) -> None:
    """Sample, Ledoit-Wolf, and RMT matrices stay symmetric and PSD, including T < N."""
    rng = np.random.default_rng(11 + shape[0] + shape[1])
    panel = rng.normal(size=shape)
    estimate = estimate_covariance(panel, method)
    np.testing.assert_allclose(estimate.matrix, estimate.matrix.T, atol=1e-10)
    assert estimate.lambda_min >= -1e-8


def test_sample_covariance_matches_numpy() -> None:
    """The sample estimator is the unbiased covariance."""
    rng = np.random.default_rng(5)
    panel = rng.normal(size=(120, 4))
    estimate = estimate_covariance(panel, "sample")
    expected = np.cov(panel, rowvar=False, ddof=1)
    np.testing.assert_allclose(estimate.matrix, expected, atol=1e-8)


def test_ledoit_wolf_matches_sklearn_on_the_unbiased_scale() -> None:
    """Shrinkage matches Ledoit-Wolf (2004) as implemented by scikit-learn.

    scikit-learn returns the maximum-likelihood scale. This study rescales by
    T / (T - 1) so the matrix is comparable to the unbiased sample covariance.
    """
    pytest.importorskip("sklearn")
    from sklearn.covariance import LedoitWolf

    rng = np.random.default_rng(9)
    panel = rng.normal(size=(60, 8))
    estimate = estimate_covariance(panel, "ledoit_wolf")
    reference = LedoitWolf(assume_centered=False, store_precision=False).fit(panel)
    scale = panel.shape[0] / (panel.shape[0] - 1.0)
    np.testing.assert_allclose(estimate.matrix, reference.covariance_ * scale, rtol=1e-6, atol=1e-8)
    assert estimate.shrinkage == pytest.approx(float(reference.shrinkage_), rel=1e-6, abs=1e-8)
    assert 0.0 <= estimate.shrinkage <= 1.0


def test_rmt_leaves_a_perfect_correlation_identity_unchanged() -> None:
    """Eigenvalue 1 lies inside the noise bulk and is replaced by itself."""
    identity = np.eye(6)
    denoised, info = denoise_correlation(identity, n_observations=200)
    np.testing.assert_allclose(denoised, identity, atol=1e-8)
    assert info["sigma2"] == pytest.approx(1.0)
    assert info["lambda_plus"] == pytest.approx((1.0 + np.sqrt(6 / 200)) ** 2)
    assert info["n_signal_eigenvalues"] == 0


def test_rmt_preserves_sample_variances() -> None:
    """Denoising changes correlations and keeps the sample diagonal."""
    rng = np.random.default_rng(13)
    panel = rng.normal(size=(300, 8))
    sample = sample_covariance(panel)
    denoised = estimate_covariance(panel, "rmt").matrix
    np.testing.assert_allclose(np.diag(denoised), np.diag(sample), atol=1e-8)
    np.testing.assert_allclose(np.trace(denoised), np.trace(sample), atol=1e-8)


def test_drawdown_hhi_and_geometric_return() -> None:
    """Hand-computed path statistics."""
    returns = pd.Series([0.10, -0.50, 0.20])
    assert max_drawdown(returns) == pytest.approx(-0.50)
    assert annualized_return(pd.Series(np.zeros(252)), 252) == pytest.approx(0.0)
    weights = pd.DataFrame([[0.5, 0.5], [1.0, 0.0]])
    assert herfindahl_hirschman(weights).tolist() == pytest.approx([0.5, 1.0])
    assert effective_number_of_bets(weights).tolist() == pytest.approx([2.0, 1.0])


def test_estimation_windows_end_on_the_rebalance_date() -> None:
    """The optimizer is shown a trailing window and nothing after its end date."""
    returns = _returns(seed=1)
    seen: list[pd.DataFrame] = []

    def _record(window: pd.DataFrame) -> pd.Series:
        seen.append(window.copy())
        return pd.Series(np.full(window.shape[1], 1.0 / window.shape[1]), index=window.columns)

    result = run_walk_forward(returns, _engine_config(), _record)
    assert len(seen) == len(result.rebalance_dates)
    for window, rebalance in zip(seen, result.rebalance_dates):
        assert window.index.max() == rebalance
        assert len(window) == 40
        expected = trailing_window(returns, pd.Timestamp(rebalance), 40)
        pd.testing.assert_frame_equal(window, expected)


def test_future_returns_do_not_change_weights_already_fixed() -> None:
    """Mutating observations after t leaves the target and applied weights at t unchanged."""
    returns = _returns(seed=2)
    config = _engine_config()

    def _inverse_vol(window: pd.DataFrame) -> pd.Series:
        scale = 1.0 / window.std(ddof=1).to_numpy(dtype=float)
        weights = scale / scale.sum()
        return pd.Series(weights, index=window.columns)

    baseline = run_walk_forward(returns, config, _inverse_vol)
    cut = baseline.rebalance_dates[2]
    corrupted = returns.copy()
    future = corrupted.index > cut
    corrupted.loc[future] = corrupted.loc[future].to_numpy(dtype=float) + 0.05
    replay = run_walk_forward(corrupted, config, _inverse_vol)
    pd.testing.assert_frame_equal(baseline.rebalance_weights.loc[:cut], replay.rebalance_weights.loc[:cut])
    pd.testing.assert_frame_equal(baseline.applied_weights.loc[:cut], replay.applied_weights.loc[:cut])


def test_new_weights_earn_the_next_return_and_costs_match_turnover() -> None:
    """Rebalance-date P&L uses the drifted book; the target starts the next day."""
    returns = _returns(seed=3)
    config = _engine_config(transaction_cost_bps=10.0)
    result = run_walk_forward(returns, config, _equal)
    equal = np.full(returns.shape[1], 0.25)
    rebalance = result.rebalance_dates[1]
    location = result.applied_weights.index.get_loc(rebalance)
    next_day = result.applied_weights.index[int(location) + 1]
    applied = result.applied_weights.loc[rebalance].to_numpy(dtype=float)
    assert not np.allclose(applied, equal, atol=1e-8)
    np.testing.assert_allclose(result.applied_weights.loc[next_day], equal, atol=1e-8)
    np.testing.assert_allclose(result.applied_weights.iloc[0], result.rebalance_weights.iloc[0], atol=1e-12)
    assert result.costs.iloc[0] == pytest.approx(0.0)

    realized = returns.loc[rebalance].to_numpy(dtype=float)
    gross = float(applied @ realized)
    drifted = applied * (1.0 + realized) / (1.0 + gross)
    turnover = float(np.abs(equal - drifted).sum())
    assert result.gross_returns.loc[rebalance] == pytest.approx(gross)
    assert result.turnover.loc[rebalance] == pytest.approx(turnover)
    assert result.costs.loc[rebalance] == pytest.approx(turnover * 10.0 / 10_000.0)
    assert result.net_returns.loc[rebalance] == pytest.approx(gross - result.costs.loc[rebalance])

    for date in result.net_returns.index:
        held = result.applied_weights.loc[date].to_numpy(dtype=float)
        day = returns.loc[date].to_numpy(dtype=float)
        day_gross = float(held @ day)
        assert result.gross_returns.loc[date] == pytest.approx(day_gross)
        assert result.net_returns.loc[date] == pytest.approx(day_gross - float(result.costs.loc[date]))
        assert result.costs.loc[date] == pytest.approx(float(result.turnover.loc[date]) * 10.0 / 10_000.0)


def _allocate(optimizer: str, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Dispatch one optimizer the same way the study does."""
    if optimizer == "equal_weight":
        return equal_weight(cov.shape[0])
    if optimizer == "ivp":
        return inverse_volatility(cov)
    if optimizer == "gmv":
        return global_minimum_variance(cov)
    if optimizer == "mvo":
        return mean_variance(mean, cov, 5.0, 252.0)
    if optimizer == "mvo_l2":
        return mean_variance_l2(mean, cov, 5.0, 0.05, 252.0)
    if optimizer == "max_sharpe":
        return maximum_sharpe(np.abs(mean) + 1.0e-4, cov)
    return hierarchical_risk_parity(cov, "single")


def _random_pd(n_assets: int, rng: np.random.Generator) -> np.ndarray:
    """Draw a dense positive definite covariance."""
    factor = rng.normal(size=(n_assets, n_assets))
    return factor @ factor.T + np.eye(n_assets)


def _returns(seed: int) -> pd.DataFrame:
    """Business-day panel long enough for several month-end rebalances."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2018-01-01", "2019-06-28")
    values = rng.normal(0.0003, 0.01, size=(len(index), 4))
    return pd.DataFrame(values, index=index, columns=list("ABCD"))


def _engine_config(**overrides: object) -> dict[str, object]:
    """Minimal engine configuration. Callers override a key when the test needs to."""
    config: dict[str, object] = {
        "estimation_window_days": 40,
        "rebalance_freq": "ME",
        "transaction_cost_bps": 5.0,
    }
    config.update(overrides)
    return config


def _equal(window: pd.DataFrame) -> pd.Series:
    """Equal-weight target, independent of the window except for its columns."""
    return pd.Series(np.full(window.shape[1], 1.0 / window.shape[1]), index=window.columns)
