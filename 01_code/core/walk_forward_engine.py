"""Out-of-sample walk-forward portfolio engine.

Weights dated ``t`` are estimated on a trailing window that ends at ``t``,
inclusive. They are held from the next observation onward. The return on a
later rebalance date is therefore earned by the drifted book inherited from
the previous target; the newly computed target is traded at that close and
earns subsequent returns only.

Between rebalance dates the holdings drift with asset returns:

.. math::

    w_{d}^- = w_{d-1}^+ \\odot (1 + r_d) / (1 + w_{d-1}^{+\\top} r_d).

Turnover on a rebalance date is the L1 distance between the drifted book and
the new target, ``\\sum_i |\\Delta w_i|``. The configured transaction cost, in
basis points, is charged on that quantity and subtracted from the same day's
simple portfolio return. The book is assumed to be funded at the first target,
so the inception date has no inherited position and no turnover.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from core.convex_optimizers import (
    equal_weight,
    global_minimum_variance,
    inverse_volatility,
    maximum_sharpe,
    mean_variance,
    mean_variance_l2,
)
from core.covariance_estimators import estimate_covariance
from core.hrp_optimizer import hierarchical_risk_parity

logger = logging.getLogger(__name__)

OPTIMIZERS: frozenset[str] = frozenset(
    {"equal_weight", "ivp", "gmv", "mvo", "mvo_l2", "max_sharpe", "hrp"}
)
COVARIANCE_METHODS: frozenset[str] = frozenset({"sample", "ledoit_wolf", "rmt"})

WeightFunction = Callable[[pd.DataFrame], pd.Series]


@dataclass(frozen=True)
class WalkForwardResult:
    """One strategy's out-of-sample path.

    Attributes
    ----------
    rebalance_dates : pandas.DatetimeIndex
        Closes at which a target was computed. The first date funds the book
        and is not itself a P&L date.
    rebalance_weights : pandas.DataFrame
        Targets in original asset order, indexed by ``rebalance_dates``.
    applied_weights : pandas.DataFrame
        Weights that earned each out-of-sample return, before that close's
        trade.
    gross_returns, net_returns, turnover, costs : pandas.Series
        Daily series on the out-of-sample date index. ``net = gross - cost``.
        Turnover and cost are zero on dates that are not rebalances.
    """

    rebalance_dates: pd.DatetimeIndex
    rebalance_weights: pd.DataFrame
    applied_weights: pd.DataFrame
    gross_returns: pd.Series
    net_returns: pd.Series
    turnover: pd.Series
    costs: pd.Series


def rebalance_schedule(
    returns: pd.DataFrame,
    estimation_window_days: int,
    rebalance_freq: str,
) -> pd.DatetimeIndex:
    """Last available observation of each period that can support a window.

    A date is kept only when two conditions hold. The trailing window ending
    on that date is fully inside the sample, and at least one later return
    exists for the new weights to earn. Periods come from ``rebalance_freq``
    via :class:`pandas.Grouper`, so the configured alias is the calendar.

    Parameters
    ----------
    returns : pandas.DataFrame
        Date-indexed return panel.
    estimation_window_days : int
        Trailing window length.
    rebalance_freq : str
        Pandas offset alias, for example ``ME``.

    Returns
    -------
    pandas.DatetimeIndex
        Increasing rebalance closes.

    Raises
    ------
    RuntimeError
        If the sample contains no valid rebalance date.
    """
    frame = _require_return_frame(returns)
    window = int(estimation_window_days)
    if window < 2:
        raise ValueError("estimation_window_days must be at least 2.")
    if window > len(frame):
        raise ValueError("estimation_window_days exceeds the return sample.")

    dates: list[pd.Timestamp] = []
    grouped = frame.groupby(pd.Grouper(freq=str(rebalance_freq)), sort=True)
    for _, block in grouped:
        if block.empty:
            continue
        end = pd.Timestamp(block.index[-1])
        loc = _unique_location(frame.index, end)
        if loc >= window - 1 and loc < len(frame) - 1:
            dates.append(end)
    if not dates:
        raise RuntimeError(
            "No rebalance date has a full trailing window and a following return. "
            "Shorten estimation_window_days or extend the sample."
        )
    return pd.DatetimeIndex(dates, name="date")


def trailing_window(
    returns: pd.DataFrame,
    end: pd.Timestamp,
    window: int,
) -> pd.DataFrame:
    """Return the ``window`` observations ending at ``end``, inclusive.

    Parameters
    ----------
    returns : pandas.DataFrame
        Date-indexed return panel.
    end : pandas.Timestamp
        Last observation the estimator is allowed to see.
    window : int
        Number of rows in the window.

    Returns
    -------
    pandas.DataFrame
        Copy of the trailing window. Rows after ``end`` are not included.
    """
    frame = _require_return_frame(returns)
    loc = _unique_location(frame.index, pd.Timestamp(end))
    start = loc - int(window) + 1
    if start < 0:
        raise ValueError(f"Not enough history for a {window}-day window ending {end}.")
    return frame.iloc[start : loc + 1].copy()


def run_walk_forward(
    returns: pd.DataFrame,
    config: Mapping[str, Any],
    weight_fn: WeightFunction,
) -> WalkForwardResult:
    """Simulate one strategy out of sample.

    Parameters
    ----------
    returns : pandas.DataFrame
        Clean simple returns. The frame must not contain missing values.
        Only the slice passed into ``weight_fn`` is visible to the optimizer.
    config : mapping
        Must contain ``estimation_window_days``, ``rebalance_freq``, and
        ``transaction_cost_bps``.
    weight_fn : callable
        Maps a trailing return window to a weight series indexed by asset.

    Returns
    -------
    WalkForwardResult
        Targets, applied weights, and gross, net, turnover, and cost series.

    Raises
    ------
    RuntimeError
        If portfolio wealth would be wiped out or the weight function returns
        a vector that is not on the simplex.
    """
    frame = _require_return_frame(returns)
    if frame.isna().any().any():
        raise ValueError("Walk-forward returns must not contain missing values.")
    window = int(config["estimation_window_days"])
    freq = str(config["rebalance_freq"])
    cost_bps = float(config["transaction_cost_bps"])
    if cost_bps < 0.0:
        raise ValueError("transaction_cost_bps must be non-negative.")
    cost_rate = cost_bps / 10_000.0

    schedule = rebalance_schedule(frame, window, freq)
    assets = [str(column) for column in frame.columns]
    asset_returns = frame.to_numpy(dtype=float)
    index = frame.index

    targets: list[np.ndarray] = []
    target_dates: list[pd.Timestamp] = []
    applied_rows: list[np.ndarray] = []
    applied_dates: list[pd.Timestamp] = []
    gross_rows: list[float] = []
    net_rows: list[float] = []
    turnover_rows: list[float] = []
    cost_rows: list[float] = []

    first = schedule[0]
    current = _as_weight(weight_fn(trailing_window(frame, first, window)), assets)
    targets.append(current)
    target_dates.append(first)
    rebalance_locs = {int(_unique_location(index, date)) for date in schedule[1:]}

    for loc in range(int(_unique_location(index, first)) + 1, len(frame)):
        applied = current
        realized = asset_returns[loc]
        gross = float(applied @ realized)
        if 1.0 + gross <= 0.0:
            raise RuntimeError(f"Portfolio wealth was wiped out on {index[loc].date()}.")
        drifted = applied * (1.0 + realized) / (1.0 + gross)
        turnover = 0.0
        if loc in rebalance_locs:
            date = pd.Timestamp(index[loc])
            target = _as_weight(weight_fn(trailing_window(frame, date, window)), assets)
            turnover = float(np.abs(target - drifted).sum())
            current = target
            targets.append(target)
            target_dates.append(date)
        else:
            current = drifted
        cost = turnover * cost_rate
        applied_rows.append(applied)
        applied_dates.append(pd.Timestamp(index[loc]))
        gross_rows.append(gross)
        net_rows.append(gross - cost)
        turnover_rows.append(turnover)
        cost_rows.append(cost)

    applied_weights = pd.DataFrame(np.vstack(applied_rows), index=pd.DatetimeIndex(applied_dates, name="date"), columns=assets)
    rebalance_weights = pd.DataFrame(np.vstack(targets), index=pd.DatetimeIndex(target_dates, name="date"), columns=assets)
    out_index = applied_weights.index

    def _series(values: list[float], name: str) -> pd.Series:
        return pd.Series(values, index=out_index, name=name, dtype=float)

    return WalkForwardResult(
        rebalance_dates=pd.DatetimeIndex(target_dates, name="date"),
        rebalance_weights=rebalance_weights,
        applied_weights=applied_weights,
        gross_returns=_series(gross_rows, "gross_return"),
        net_returns=_series(net_rows, "net_return"),
        turnover=_series(turnover_rows, "turnover"),
        costs=_series(cost_rows, "cost"),
    )


def make_weight_function(
    strategy: Mapping[str, Any],
    config: Mapping[str, Any],
) -> WeightFunction:
    """Build an optimizer closure for one configured strategy.

    The closure reads the covariance method, linkage, risk aversion, L2
    penalty, risk-free rate, and annualization factor from ``config``. It
    does not read any return outside the window it is given.

    Parameters
    ----------
    strategy : mapping
        ``name``, ``optimizer``, and ``covariance`` entries.
    config : mapping
        Study configuration.

    Returns
    -------
    callable
        ``weight_fn(window) -> Series`` aligned to the window columns.
    """
    optimizer = str(strategy["optimizer"])
    covariance_method = str(strategy["covariance"])
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer '{optimizer}'.")
    if covariance_method not in COVARIANCE_METHODS:
        raise ValueError(f"Unknown covariance method '{covariance_method}'.")
    linkage = str(config["linkage_method"])
    risk_aversion = float(config["risk_aversion"])
    l2_penalty = float(config["l2_penalty"])
    risk_free = float(config["risk_free_rate"])
    annualization = float(config["annualization_factor"])

    def weight_function(window: pd.DataFrame) -> pd.Series:
        assets = [str(column) for column in window.columns]
        values = window.to_numpy(dtype=float)
        if optimizer == "equal_weight":
            weights = equal_weight(len(assets))
        else:
            covariance = estimate_covariance(values, covariance_method).matrix
            if optimizer == "ivp":
                weights = inverse_volatility(covariance)
            elif optimizer == "gmv":
                weights = global_minimum_variance(covariance)
            elif optimizer == "mvo":
                weights = mean_variance(
                    values.mean(axis=0),
                    covariance,
                    risk_aversion,
                    annualization,
                )
            elif optimizer == "mvo_l2":
                weights = mean_variance_l2(
                    values.mean(axis=0),
                    covariance,
                    risk_aversion,
                    l2_penalty,
                    annualization,
                )
            elif optimizer == "max_sharpe":
                excess = values.mean(axis=0) - risk_free / annualization
                weights = maximum_sharpe(excess, covariance)
            else:
                weights = hierarchical_risk_parity(covariance, linkage)
        return pd.Series(weights, index=assets, name="weight")

    return weight_function


def run_study(
    returns: pd.DataFrame,
    config: Mapping[str, Any],
) -> dict[str, WalkForwardResult]:
    """Run every strategy declared in the configuration.

    Parameters
    ----------
    returns : pandas.DataFrame
        Aligned simple returns.
    config : mapping
        Study configuration, including ``strategies``.

    Returns
    -------
    dict of str to WalkForwardResult
        Results keyed by strategy name, in configuration order.
    """
    results: dict[str, WalkForwardResult] = {}
    for strategy in config["strategies"]:
        name = str(strategy["name"])
        logger.info(
            "Walk-forward %s (%s, %s covariance).",
            name,
            strategy["optimizer"],
            strategy["covariance"],
        )
        weight_fn = make_weight_function(strategy, config)
        results[name] = run_walk_forward(returns, config, weight_fn)
    return results


def _require_return_frame(returns: pd.DataFrame) -> pd.DataFrame:
    """Validate the panel used by the scheduler and the engine."""
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame.")
    if returns.empty:
        raise ValueError("returns are empty.")
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise TypeError("Return index must be a DatetimeIndex.")
    if not returns.index.is_monotonic_increasing:
        raise ValueError("Return index must be sorted ascending.")
    if returns.index.has_duplicates:
        raise ValueError("Return index has duplicate dates.")
    if returns.columns.duplicated().any():
        raise ValueError("Return columns must be unique.")
    return returns


def _unique_location(index: pd.DatetimeIndex, date: pd.Timestamp) -> int:
    """Integer location of one timestamp."""
    loc = index.get_loc(pd.Timestamp(date))
    if isinstance(loc, (int, np.integer)):
        return int(loc)
    raise KeyError(f"{date} is not a unique label of the return index.")


def _as_weight(weights: pd.Series | np.ndarray, assets: list[str]) -> np.ndarray:
    """Coerce an optimizer result onto the configured asset order."""
    if isinstance(weights, pd.Series):
        aligned = weights.reindex(assets)
        if aligned.isna().any():
            raise RuntimeError("Weight function did not return every asset.")
        vector = aligned.to_numpy(dtype=float)
    else:
        vector = np.asarray(weights, dtype=float).ravel()
    if vector.shape != (len(assets),):
        raise RuntimeError(
            f"Weight function returned shape {vector.shape}, expected {(len(assets),)}."
        )
    if not np.all(np.isfinite(vector)):
        raise RuntimeError("Weight function returned non-finite weights.")
    if np.any(vector < -1e-8) or np.any(vector > 1.0 + 1e-8):
        raise RuntimeError("Weight function returned weights outside [0, 1].")
    vector = np.clip(vector, 0.0, None)
    total = float(vector.sum())
    if abs(total - 1.0) > 1e-6:
        raise RuntimeError(f"Weights sum to {total}, not 1.")
    if abs(total - 1.0) > 0.0:
        vector = vector / total
    return vector
