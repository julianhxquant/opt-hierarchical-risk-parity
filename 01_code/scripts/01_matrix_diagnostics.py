"""Condition numbers and Marchenko-Pastur diagnostics for the three estimators.

Running this file from the repository root writes the rebalance-by-rebalance
panel and the summary tables:

    python 01_code/scripts/01_matrix_diagnostics.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from core.covariance_estimators import estimate_covariance
from core.data_loader import get_repo_root, load_config, load_return_panel, resolve_path
from core.portfolio_metrics import write_booktabs_table
from core.walk_forward_engine import rebalance_schedule, trailing_window

logger = logging.getLogger(__name__)

ESTIMATORS: tuple[str, ...] = ("sample", "ledoit_wolf", "rmt")
ESTIMATOR_LABELS: dict[str, str] = {
    "sample": "Sample",
    "ledoit_wolf": "Ledoit-Wolf",
    "rmt": "RMT denoised",
}


def run_matrix_diagnostics(
    returns: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    """Evaluate every estimator on each trailing rebalance window.

    Parameters
    ----------
    returns : pandas.DataFrame
        Aligned simple returns.
    config : dict
        Study configuration. The window and rebalance frequency are read
        from it, and they match the dates used by the backtest.

    Returns
    -------
    dict
        ``panel`` is one row per rebalance date and estimator. ``summary``
        aggregates the panel. ``snapshot`` compares the full sample with the
        last estimation window. The full-sample rows are descriptive; they
        are not used to form out-of-sample weights.
    """
    window = int(config["estimation_window_days"])
    schedule = rebalance_schedule(returns, window, str(config["rebalance_freq"]))
    panel_rows: list[dict[str, Any]] = []
    for date in schedule:
        sample = trailing_window(returns, pd.Timestamp(date), window)
        panel_rows.extend(_rows_for_sample(sample.to_numpy(dtype=float), scope="rebalance", as_of=pd.Timestamp(date)))
    panel = pd.DataFrame(panel_rows)

    snapshot_rows = _rows_for_sample(returns.to_numpy(dtype=float), scope="full_sample", as_of=pd.Timestamp(returns.index.max()))
    last = trailing_window(returns, pd.Timestamp(schedule[-1]), window)
    snapshot_rows.extend(_rows_for_sample(last.to_numpy(dtype=float), scope="last_window", as_of=pd.Timestamp(schedule[-1])))
    snapshot = pd.DataFrame(snapshot_rows)
    summary = _summarize(panel)
    return {"panel": panel, "summary": summary, "snapshot": snapshot}


def write_diagnostics(
    diagnostics: dict[str, pd.DataFrame],
    config: dict[str, Any],
) -> list[Path]:
    """Write diagnostic CSV files and the two LaTeX summary tables.

    Parameters
    ----------
    diagnostics : dict
        Output of :func:`run_matrix_diagnostics`.
    config : dict
        Study configuration. ``paths.tables_dir`` is the destination.

    Returns
    -------
    list of pathlib.Path
        Files written.
    """
    root = get_repo_root()
    directory = resolve_path(root, config["paths"]["tables_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    targets = {
        "matrix_diagnostics.csv": diagnostics["panel"],
        "matrix_diagnostics_summary.csv": diagnostics["summary"],
        "matrix_diagnostics_snapshot.csv": diagnostics["snapshot"],
    }
    written: list[Path] = []
    for name, frame in targets.items():
        path = directory / name
        frame.to_csv(path, index=False)
        written.append(path)

    summary = diagnostics["summary"].set_index("Estimator")
    summary_tex = directory / "matrix_diagnostics_summary.tex"
    write_booktabs_table(
        summary,
        summary_tex,
        caption=(
            "Covariance conditioning across out-of-sample rebalance windows. "
            r"$\kappa = \lambda_{\max} / \lambda_{\min}$. "
            "Signal counts and $\\lambda_+$ refer to the correlation matrix "
            "under the Marchenko-Pastur bound. Shrinkage is the Ledoit-Wolf intensity."
        ),
        label="tab:condition-summary",
    )
    written.append(summary_tex)

    snapshot = _snapshot_display(diagnostics["snapshot"]).set_index("Window")
    snapshot_tex = directory / "matrix_diagnostics_snapshot.tex"
    write_booktabs_table(
        snapshot,
        snapshot_tex,
        caption=(
            "Condition number of each estimator on the full history and on the "
            "last trailing estimation window. The full-sample matrix is descriptive "
            "and is not inverted to form portfolio weights."
        ),
        label="tab:condition-snapshot",
    )
    written.append(snapshot_tex)
    logger.info("Wrote matrix diagnostics to %s.", directory)
    return written


def _rows_for_sample(
    values: np.ndarray,
    scope: str,
    as_of: pd.Timestamp,
) -> list[dict[str, Any]]:
    """Spectral diagnostics of all three estimators on one return matrix."""
    rows: list[dict[str, Any]] = []
    for method in ESTIMATORS:
        estimate = estimate_covariance(values, method)
        rows.append(
            {
                "as_of": as_of,
                "scope": scope,
                "estimator": method,
                "n_observations": estimate.n_observations,
                "n_assets": estimate.n_assets,
                "lambda_min": estimate.lambda_min,
                "lambda_max": estimate.lambda_max,
                "condition_number": estimate.condition_number,
                "trace": float(np.trace(estimate.matrix)),
                "shrinkage": estimate.shrinkage,
                "sigma2": estimate.sigma2,
                "lambda_plus": estimate.lambda_plus,
                "lambda_minus": estimate.lambda_minus,
                "n_signal_eigenvalues": estimate.n_signal_eigenvalues,
                "is_psd": bool(estimate.lambda_min >= -1e-10),
            }
        )
    return rows


def _summarize(panel: pd.DataFrame) -> pd.DataFrame:
    """Median and tail condition numbers by estimator, in study order."""
    rows: list[dict[str, Any]] = []
    for method in ESTIMATORS:
        block = panel.loc[panel["estimator"] == method]
        kappa = block["condition_number"].to_numpy(dtype=float)
        finite = kappa[np.isfinite(kappa)]
        rows.append(
            {
                "Estimator": ESTIMATOR_LABELS[method],
                "Median kappa": float(np.median(finite)) if finite.size else float("inf"),
                "Mean kappa": float(np.mean(finite)) if finite.size else float("inf"),
                "Max kappa": float(np.max(kappa)) if kappa.size else float("nan"),
                "Median shrinkage": _median_optional(block["shrinkage"]),
                "Median lambda+": _median_optional(block["lambda_plus"]),
                "Median n signal": _median_optional(block["n_signal_eigenvalues"]),
            }
        )
    return pd.DataFrame(rows)


def _snapshot_display(snapshot: pd.DataFrame) -> pd.DataFrame:
    """Wide condition-number snapshot for the research note."""
    order = {"full_sample": "Full sample", "last_window": "Last window"}
    rows: list[dict[str, Any]] = []
    for scope, label in order.items():
        block = snapshot.loc[snapshot["scope"] == scope].set_index("estimator")
        rows.append(
            {
                "Window": label,
                "T": int(block.loc["sample", "n_observations"]),
                "N": int(block.loc["sample", "n_assets"]),
                "Sample kappa": float(block.loc["sample", "condition_number"]),
                "Ledoit-Wolf kappa": float(block.loc["ledoit_wolf", "condition_number"]),
                "RMT kappa": float(block.loc["rmt", "condition_number"]),
                "RMT lambda+": float(block.loc["rmt", "lambda_plus"]),
                "RMT signals": int(block.loc["rmt", "n_signal_eigenvalues"]),
            }
        )
    return pd.DataFrame(rows)


def _median_optional(values: pd.Series) -> float:
    """Median of a column that is empty for estimators without that statistic."""
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return float("nan")
    return float(numeric.median())


def main() -> None:
    """Load the study data and write the diagnostic tables."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    config = load_config()
    returns = load_return_panel(config)
    diagnostics = run_matrix_diagnostics(returns, config)
    write_diagnostics(diagnostics, config)


if __name__ == "__main__":
    main()
