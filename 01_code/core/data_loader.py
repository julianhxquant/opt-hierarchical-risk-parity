"""Load adjusted prices and build a clean simple-return panel.

Prices are downloaded with ``yfinance`` (auto-adjusted closes), cached under
``00_data/raw``, and converted to aligned simple returns under
``00_data/processed``. Paths and the asset universe come from ``config.yaml``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

_REQUIRED_KEYS: tuple[str, ...] = (
    "universe",
    "dates",
    "estimation_window_days",
    "rebalance_freq",
    "transaction_cost_bps",
    "linkage_method",
    "annualization_factor",
    "risk_free_rate",
    "risk_aversion",
    "l2_penalty",
    "cvar_level",
    "refresh_data",
    "strategies",
    "plot_strategies",
    "weight_stack_strategies",
    "paths",
)


def get_repo_root() -> Path:
    """Return the repository root.

    This module lives at ``01_code/core/data_loader.py``, so the root is two
    parents above the code directory.

    Returns
    -------
    pathlib.Path
        Absolute path of the repository root.
    """
    return Path(__file__).resolve().parents[2]


def resolve_path(root: Path, relative: str) -> Path:
    """Resolve a config path against the repository root.

    Parameters
    ----------
    root : pathlib.Path
        Repository root.
    relative : str
        Absolute path, or path relative to ``root``.

    Returns
    -------
    pathlib.Path
        Absolute path.
    """
    path = Path(relative)
    if path.is_absolute():
        return path
    return (root / path).resolve()


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load and structurally validate ``01_code/config.yaml``.

    Parameters
    ----------
    config_path : pathlib.Path, optional
        Explicit config location. Defaults to ``01_code/config.yaml`` under
        the repository root.

    Returns
    -------
    dict
        Parsed configuration. Economic parameters are not given defaults
        here; a missing key is an error.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    KeyError
        If a required key is missing.
    ValueError
        If a parameter is present but invalid.
    """
    root = get_repo_root()
    path = config_path or (root / "01_code" / "config.yaml")
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Config file did not parse to a mapping: {path}")
    missing = [key for key in _REQUIRED_KEYS if key not in config]
    if missing:
        raise KeyError(f"config.yaml is missing required keys: {missing}")
    _validate_config(config)
    return config


def _validate_config(config: dict[str, Any]) -> None:
    """Raise if the loaded study configuration is internally inconsistent."""
    universe = config["universe"]
    if not isinstance(universe, list) or len(universe) < 2:
        raise ValueError("universe must list at least two tickers.")
    if len(set(universe)) != len(universe):
        raise ValueError("universe contains duplicate tickers.")

    dates = config["dates"]
    if not isinstance(dates, dict) or "start" not in dates or "end" not in dates:
        raise KeyError("dates must contain 'start' and 'end'.")
    start = pd.Timestamp(dates["start"])
    end = pd.Timestamp(dates["end"])
    if start >= end:
        raise ValueError("dates.start must be strictly earlier than dates.end.")

    window = int(config["estimation_window_days"])
    if window < 2:
        raise ValueError("estimation_window_days must be at least 2.")
    if float(config["transaction_cost_bps"]) < 0:
        raise ValueError("transaction_cost_bps must be non-negative.")
    if str(config["linkage_method"]) not in {"single", "ward"}:
        raise ValueError("linkage_method must be 'single' or 'ward'.")
    if float(config["annualization_factor"]) <= 0:
        raise ValueError("annualization_factor must be positive.")
    if float(config["risk_aversion"]) <= 0:
        raise ValueError("risk_aversion must be positive.")
    if float(config["l2_penalty"]) < 0:
        raise ValueError("l2_penalty must be non-negative.")
    level = float(config["cvar_level"])
    if not 0.0 < level < 1.0:
        raise ValueError("cvar_level must lie strictly between 0 and 1.")

    paths = config["paths"]
    for key in ("raw_prices", "processed_returns", "tables_dir", "figures_dir"):
        if key not in paths:
            raise KeyError(f"paths.{key} is required.")

    names: list[str] = []
    for strategy in config["strategies"]:
        for key in ("name", "label", "optimizer", "covariance"):
            if key not in strategy:
                raise KeyError(f"Each strategy needs '{key}'.")
        names.append(str(strategy["name"]))
    if len(set(names)) != len(names):
        raise ValueError("strategy names must be unique.")
    known = set(names)
    for key in ("plot_strategies", "weight_stack_strategies"):
        unknown = [name for name in config[key] if name not in known]
        if unknown:
            raise ValueError(f"{key} refers to unknown strategies: {unknown}")


def load_return_panel(config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Return the aligned simple-return panel for the configured universe.

    Prices are read from the raw cache when it already covers the requested
    tickers and date range and ``refresh_data`` is false. Returns are always
    recomputed from those prices and written to the processed path.

    Parameters
    ----------
    config : dict, optional
        Study configuration. Loaded from disk when omitted.

    Returns
    -------
    pandas.DataFrame
        Simple returns indexed by date, with one column per configured ticker.
        Rows with any missing asset are dropped. There is no forward fill.
    """
    if config is None:
        config = load_config()
    root = get_repo_root()
    prices = _load_prices(config, root)
    returns = prices_to_simple_returns(prices)
    _save_frame(
        returns,
        resolve_path(root, config["paths"]["processed_returns"]),
    )
    logger.info(
        "Return panel: %d days x %d assets, %s to %s.",
        len(returns),
        returns.shape[1],
        returns.index.min().date(),
        returns.index.max().date(),
    )
    return returns


def prices_to_simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Convert positive adjusted prices to aligned simple returns.

    Parameters
    ----------
    prices : pandas.DataFrame
        Adjusted close prices, date index, one column per asset.

    Returns
    -------
    pandas.DataFrame
        Simple returns ``P_t / P_{t-1} - 1``, with the first row and any row
        containing a missing value removed.

    Raises
    ------
    ValueError
        If prices are empty or no complete return row remains.
    """
    if prices.empty:
        raise ValueError("Price panel is empty.")
    clean = prices.apply(pd.to_numeric, errors="coerce").sort_index()
    clean = clean.where(clean > 0.0)
    returns = clean.pct_change()
    returns = returns.replace([np.inf, -np.inf], np.nan)
    before = int(returns.shape[0])
    returns = returns.dropna(how="any")
    dropped = before - int(returns.shape[0])
    if dropped:
        logger.info("Dropped %d return rows with missing or invalid prices.", dropped)
    if returns.empty:
        raise ValueError("No aligned returns remain after cleaning prices.")
    returns.index = pd.DatetimeIndex(pd.to_datetime(returns.index)).tz_localize(None)
    returns.index.name = "date"
    returns.columns = [str(column) for column in returns.columns]
    return returns.astype(float)


def _load_prices(config: dict[str, Any], root: Path) -> pd.DataFrame:
    """Load the adjusted-close cache or download it."""
    path = resolve_path(root, config["paths"]["raw_prices"])
    tickers = [str(ticker) for ticker in config["universe"]]
    start = pd.Timestamp(config["dates"]["start"])
    end = pd.Timestamp(config["dates"]["end"])
    if path.is_file() and not bool(config["refresh_data"]):
        cached = _read_price_cache(path)
        if _cache_covers(cached, tickers, start, end):
            logger.info("Using cached adjusted closes from %s.", path)
            return _trim_prices(cached, tickers, start, end)
        logger.info("Price cache does not cover the configured study; downloading.")
    prices = download_adjusted_closes(tickers, start, end)
    _save_frame(prices, path)
    return prices


def _cache_covers(
    prices: pd.DataFrame,
    tickers: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> bool:
    """Return whether a cached panel can support the requested study."""
    if list(prices.columns) != tickers:
        return False
    if prices.empty:
        return False
    # A short listing lag is tolerated; a missing asset or a stale file is not.
    return bool(prices.index.min() <= start + pd.Timedelta(days=10) and prices.index.max() >= end - pd.Timedelta(days=7))


def _trim_prices(
    prices: pd.DataFrame,
    tickers: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Keep the configured columns and inclusive date range."""
    trimmed = prices.loc[:, tickers].sort_index()
    trimmed = trimmed.loc[(trimmed.index >= start) & (trimmed.index <= end)]
    if trimmed.empty:
        raise ValueError("Cached prices do not overlap the configured date range.")
    return trimmed


def _read_price_cache(path: Path) -> pd.DataFrame:
    """Read a cached adjusted-close CSV."""
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    prices.index = pd.DatetimeIndex(pd.to_datetime(prices.index)).tz_localize(None)
    prices.index.name = "date"
    prices.columns = [str(column) for column in prices.columns]
    return prices.sort_index().astype(float)


def _save_frame(frame: pd.DataFrame, path: Path) -> None:
    """Write a date-indexed frame, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=True)
    logger.info("Wrote %s.", path)


def download_adjusted_closes(
    tickers: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Download auto-adjusted close prices.

    ``yfinance`` treats ``end`` as exclusive, so the request runs through the
    calendar day after the configured inclusive end date. The returned frame
    is then filtered to ``start <= date <= end``.

    Parameters
    ----------
    tickers : list of str
        Yahoo Finance tickers.
    start, end : pandas.Timestamp
        Inclusive date range.

    Returns
    -------
    pandas.DataFrame
        Adjusted closes. The index is timezone-naive and named ``date``.

    Raises
    ------
    RuntimeError
        If the download is empty or a configured ticker is missing.
    """
    import yfinance as yf

    download_end = (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    logger.info(
        "Downloading adjusted closes for %s from %s to %s.",
        ", ".join(tickers),
        start.date(),
        end.date(),
    )
    raw = yf.download(
        tickers=tickers,
        start=start.strftime("%Y-%m-%d"),
        end=download_end,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    prices = _extract_adjusted_close(raw, tickers)
    prices = prices.loc[(prices.index >= start) & (prices.index <= end)]
    if prices.empty:
        raise RuntimeError("Adjusted-close download produced no rows in the date range.")
    return prices


def _extract_adjusted_close(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Pull the adjusted close field out of a yfinance frame.

    Current ``yfinance`` builds return a ``MultiIndex`` of price field and
    ticker. Older builds use flat columns. Auto-adjusted downloads expose the
    adjusted series as ``Close``.
    """
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned an empty price frame.")
    frame = raw.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        prices = None
        for level in range(frame.columns.nlevels):
            labels = {str(value).lower(): value for value in frame.columns.get_level_values(level)}
            for key in ("close", "adj close"):
                if key in labels:
                    prices = frame.xs(labels[key], axis=1, level=level)
                    break
            if prices is not None:
                break
        if prices is None:
            raise RuntimeError("Could not find adjusted close columns in the download.")
    else:
        labels = {str(column).lower(): column for column in frame.columns}
        if len(tickers) == 1 and "close" in labels:
            prices = frame[[labels["close"]]].copy()
            prices.columns = tickers
        elif "adj close" in labels:
            prices = frame[[labels["adj close"]]].copy()
        elif "close" in labels:
            prices = frame[[labels["close"]]].copy()
        else:
            raise RuntimeError("Could not find a close column in the download.")

    prices.columns = [str(column) for column in prices.columns]
    missing = [ticker for ticker in tickers if ticker not in prices.columns]
    if missing:
        raise RuntimeError(f"Download is missing tickers: {missing}")
    prices = prices.loc[:, tickers].apply(pd.to_numeric, errors="coerce")
    prices.index = pd.DatetimeIndex(pd.to_datetime(prices.index)).tz_localize(None)
    prices.index.name = "date"
    prices = prices.sort_index()
    prices = prices.loc[~prices.index.duplicated(keep="last")]
    return prices.astype(float)
