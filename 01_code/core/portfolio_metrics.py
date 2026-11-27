"""Performance, tail-risk, turnover, and concentration statistics.

Annualized return is geometric. Volatility, Sharpe, and Sortino use the
arithmetic mean and the sample standard deviation (``ddof=1``), scaled by the
square root of the configured annualization factor. Historical CVaR is the
mean loss beyond the empirical quantile, reported as a positive number.
The effective number of bets is the inverse Herfindahl of the holdings,

.. math::

    \\mathrm{HHI}_t = \\sum_i w_{i,t}^2, \\qquad N_{\\mathrm{eff}, t} = 1 / \\mathrm{HHI}_t.

This is a concentration measure. It is not the eigenvalue effective-number
statistic sometimes attached to the same name.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def wealth_index(returns: pd.Series) -> pd.Series:
    """Compound simple returns into a wealth index starting at one.

    Parameters
    ----------
    returns : pandas.Series
        Simple returns.

    Returns
    -------
    pandas.Series
        ``\\prod (1 + r)``.
    """
    values = 1.0 + returns.to_numpy(dtype=float)
    return pd.Series(np.cumprod(values), index=returns.index, name="wealth")


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Return the drawdown path of a simple-return series.

    Parameters
    ----------
    returns : pandas.Series
        Simple returns.

    Returns
    -------
    pandas.Series
        Wealth relative to its running peak, minus one. Values are in
        ``(-inf, 0]``.
    """
    wealth = wealth_index(returns).to_numpy(dtype=float)
    peak = np.maximum.accumulate(wealth)
    drawdown = wealth / peak - 1.0
    return pd.Series(drawdown, index=returns.index, name="drawdown")


def annualized_return(returns: pd.Series, annualization_factor: float) -> float:
    """Geometric annualized return.

    Parameters
    ----------
    returns : pandas.Series
        Simple returns.
    annualization_factor : float
        Periods per year, for example 252.

    Returns
    -------
    float
        ``W^{k / T} - 1``, where ``W`` is terminal wealth and ``T`` is the
        number of observations. ``nan`` if wealth is not positive.
    """
    wealth = float(np.prod(1.0 + returns.to_numpy(dtype=float)))
    periods = int(returns.shape[0])
    if periods == 0 or wealth <= 0.0:
        return float("nan")
    return float(wealth ** (float(annualization_factor) / periods) - 1.0)


def annualized_volatility(returns: pd.Series, annualization_factor: float) -> float:
    """Sample volatility scaled by ``sqrt(k)``.

    Parameters
    ----------
    returns : pandas.Series
        Simple returns.
    annualization_factor : float
        Periods per year.

    Returns
    -------
    float
        Annualized standard deviation with ``ddof=1``.
    """
    return float(returns.std(ddof=1) * np.sqrt(float(annualization_factor)))


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float,
    annualization_factor: float,
) -> float:
    """Annualized Sharpe ratio.

    Parameters
    ----------
    returns : pandas.Series
        Simple returns.
    risk_free_rate : float
        Annualized risk-free rate. It is converted to a per-period rate by
        dividing by ``annualization_factor``.
    annualization_factor : float
        Periods per year.

    Returns
    -------
    float
        ``mean(r - r_f) / std(r) * sqrt(k)``. ``nan`` when volatility is zero.
    """
    excess = returns.to_numpy(dtype=float) - float(risk_free_rate) / float(annualization_factor)
    volatility = float(np.std(excess, ddof=1))
    if volatility == 0.0:
        return float("nan")
    return float(np.mean(excess) / volatility * np.sqrt(float(annualization_factor)))


def sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float,
    annualization_factor: float,
) -> float:
    """Annualized Sortino ratio against a constant per-period target.

    Downside deviation uses every observation. Positive excesses contribute
    zero, and the denominator is the full sample count, not the count of
    negative days.

    Parameters
    ----------
    returns : pandas.Series
        Simple returns.
    risk_free_rate : float
        Annualized risk-free rate.
    annualization_factor : float
        Periods per year.

    Returns
    -------
    float
        Annualized Sortino ratio. ``nan`` when downside deviation is zero.
    """
    factor = float(annualization_factor)
    excess = returns.to_numpy(dtype=float) - float(risk_free_rate) / factor
    downside = np.minimum(excess, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)))
    if downside_dev == 0.0:
        return float("nan")
    return float(np.mean(excess) / downside_dev * np.sqrt(factor))


def max_drawdown(returns: pd.Series) -> float:
    """Most negative drawdown of the wealth path.

    Parameters
    ----------
    returns : pandas.Series
        Simple returns.

    Returns
    -------
    float
        Minimum of the drawdown series, for example ``-0.25``.
    """
    return float(drawdown_series(returns).min())


def calmar_ratio(returns: pd.Series, annualization_factor: float) -> float:
    """Geometric annualized return divided by the absolute maximum drawdown.

    Parameters
    ----------
    returns : pandas.Series
        Simple returns.
    annualization_factor : float
        Periods per year.

    Returns
    -------
    float
        Calmar ratio. Infinite when the path never draws down and the return
        is nonzero; ``nan`` when both are zero.
    """
    growth = annualized_return(returns, annualization_factor)
    depth = abs(max_drawdown(returns))
    if depth == 0.0:
        return float("nan") if growth == 0.0 else float("inf")
    return float(growth / depth)


def historical_cvar(returns: pd.Series, level: float) -> float:
    """Historical expected shortfall, reported as a positive loss.

    Parameters
    ----------
    returns : pandas.Series
        Simple returns.
    level : float
        Confidence level in ``(0, 1)``. ``0.95`` uses the worst 5 percent.

    Returns
    -------
    float
        ``-mean(r | r <= q)``, where ``q`` is the empirical ``1 - level``
        quantile.
    """
    if not 0.0 < float(level) < 1.0:
        raise ValueError("cvar level must lie strictly between 0 and 1.")
    values = returns.to_numpy(dtype=float)
    quantile = float(np.quantile(values, 1.0 - float(level)))
    tail = values[values <= quantile]
    if tail.size == 0:
        tail = np.array([float(np.min(values))])
    return float(-np.mean(tail))


def herfindahl_hirschman(weights: pd.DataFrame) -> pd.Series:
    """Row-wise Herfindahl-Hirschman index.

    Parameters
    ----------
    weights : pandas.DataFrame
        Portfolio weights, one date per row.

    Returns
    -------
    pandas.Series
        ``sum_i w_i^2`` on each date.
    """
    return pd.Series(np.sum(weights.to_numpy(dtype=float) ** 2, axis=1), index=weights.index, name="hhi")


def effective_number_of_bets(weights: pd.DataFrame) -> pd.Series:
    """Inverse-Herfindahl effective number of holdings.

    Parameters
    ----------
    weights : pandas.DataFrame
        Portfolio weights, one date per row.

    Returns
    -------
    pandas.Series
        ``1 / HHI`` on each date.
    """
    return 1.0 / herfindahl_hirschman(weights)


def average_rebalance_turnover(
    turnover: pd.Series,
    rebalance_dates: pd.DatetimeIndex,
) -> float:
    """Mean L1 turnover on rebalance dates that fall inside the P&L sample.

    The inception funding date is outside ``turnover``'s index, so it does not
    enter the average. Dates that are not rebalances are ignored, including
    the zeros stored there.

    Parameters
    ----------
    turnover : pandas.Series
        Daily L1 turnover, zero when the book is not traded.
    rebalance_dates : pandas.DatetimeIndex
        Dates on which a target was computed.

    Returns
    -------
    float
        Average rebalance turnover.
    """
    traded = turnover.index.intersection(pd.DatetimeIndex(rebalance_dates))
    if len(traded) == 0:
        return float("nan")
    return float(turnover.loc[traded].mean())


def summarize_performance(
    net_returns: pd.Series,
    applied_weights: pd.DataFrame,
    turnover: pd.Series,
    rebalance_dates: pd.DatetimeIndex,
    annualization_factor: float,
    risk_free_rate: float,
    cvar_level: float,
) -> dict[str, float]:
    """Summarize one out-of-sample net-of-cost path.

    Parameters
    ----------
    net_returns : pandas.Series
        Simple returns after transaction costs.
    applied_weights : pandas.DataFrame
        Weights that earned ``net_returns``.
    turnover : pandas.Series
        Daily L1 turnover aligned with ``net_returns``.
    rebalance_dates : pandas.DatetimeIndex
        Target dates, including the inception funding date.
    annualization_factor : float
        Periods per year.
    risk_free_rate : float
        Annualized risk-free rate.
    cvar_level : float
        Historical CVaR confidence level.

    Returns
    -------
    dict
        Annualized return and volatility, Sharpe, Sortino, Calmar, maximum
        drawdown, historical CVaR, average rebalance turnover, average HHI,
        and average effective number of bets.
    """
    hhi = herfindahl_hirschman(applied_weights)
    effective = 1.0 / hhi
    return {
        "ann_return": annualized_return(net_returns, annualization_factor),
        "ann_volatility": annualized_volatility(net_returns, annualization_factor),
        "sharpe": sharpe_ratio(net_returns, risk_free_rate, annualization_factor),
        "sortino": sortino_ratio(net_returns, risk_free_rate, annualization_factor),
        "calmar": calmar_ratio(net_returns, annualization_factor),
        "max_drawdown": max_drawdown(net_returns),
        "cvar": historical_cvar(net_returns, cvar_level),
        "avg_turnover": average_rebalance_turnover(turnover, rebalance_dates),
        "avg_hhi": float(hhi.mean()),
        "avg_effective_n": float(effective.mean()),
    }


def performance_table(
    rows: dict[str, dict[str, float]],
    labels: dict[str, str],
) -> pd.DataFrame:
    """Stack strategy summaries into a display table.

    Parameters
    ----------
    rows : dict
        Strategy name to the dictionary returned by :func:`summarize_performance`.
    labels : dict
        Strategy name to the label printed in the table.

    Returns
    -------
    pandas.DataFrame
        One row per strategy, in insertion order.
    """
    columns = [
        ("ann_return", "Ann. Return"),
        ("ann_volatility", "Ann. Volatility"),
        ("sharpe", "Sharpe"),
        ("sortino", "Sortino"),
        ("calmar", "Calmar"),
        ("max_drawdown", "Max Drawdown"),
        ("cvar", "CVaR 95%"),
        ("avg_turnover", "Avg. Turnover"),
        ("avg_hhi", "HHI"),
        ("avg_effective_n", "Eff. N"),
    ]
    records = []
    for name, metrics in rows.items():
        record: dict[str, str | float] = {"Strategy": labels.get(name, name)}
        for key, label in columns:
            record[label] = metrics[key]
        records.append(record)
    return pd.DataFrame.from_records(records).set_index("Strategy")


def write_booktabs_table(
    frame: pd.DataFrame,
    path: Path,
    caption: str,
    label: str,
) -> None:
    """Write a DataFrame as a ``booktabs`` table that ``\\input`` can include.

    Numeric cells use general format. Non-finite values are rendered as
    ``$\\infty$`` or an em dash. The table is wrapped in ``\\resizebox`` so a
    wide performance table stays inside the text width.

    Parameters
    ----------
    frame : pandas.DataFrame
        Table body. The index is the first column.
    path : pathlib.Path
        Destination ``.tex`` file. Parent directories are created.
    caption, label : str
        LaTeX caption and ``\\label`` key. Captions may contain math.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [frame.index.name or ""] + [str(column) for column in frame.columns]
    align = "l" + "r" * len(frame.columns)
    body = ["\\begin{table}[htbp]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\resizebox{\\textwidth}{!}{%", f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(_tex_escape(column) for column in columns) + " \\\\", "\\midrule"]
    for index, row in frame.iterrows():
        cells = [_tex_escape(str(index))]
        cells.extend(_format_cell(value) for value in row.tolist())
        body.append(" & ".join(cells) + " \\\\")
    body.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""])
    path.write_text("\n".join(body), encoding="utf-8")


def _format_cell(value: object) -> str:
    """Format one numeric or textual table cell."""
    if isinstance(value, str):
        return _tex_escape(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "---"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if np.isposinf(number):
            return "$\\infty$"
        if np.isneginf(number):
            return "$-\\infty$"
        return f"{number:.4g}"
    return _tex_escape(str(value))


def _tex_escape(text: str) -> str:
    """Escape characters that would break a LaTeX tabular cell."""
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
        .replace("#", "\\#")
    )
