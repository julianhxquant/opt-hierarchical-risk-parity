"""End-to-end out-of-sample hierarchical risk parity study.

Run from the repository root:

    python 01_code/main.py

The script reads ``01_code/config.yaml``, builds the return panel, writes
covariance diagnostics, walks every configured strategy forward without using
data past the rebalance date, and saves performance tables and figures.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from core.data_loader import get_repo_root, load_config, load_return_panel, resolve_path
from core.portfolio_metrics import performance_table, summarize_performance, write_booktabs_table
from core.walk_forward_engine import WalkForwardResult, run_study

logger = logging.getLogger(__name__)


def main() -> None:
    """Run the study declared in ``01_code/config.yaml``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    config = load_config()
    returns = load_return_panel(config)
    diagnostics = _load_script("matrix_diagnostics", "01_matrix_diagnostics.py")
    plots = _load_script("generate_plots", "02_generate_plots.py")

    tables = diagnostics.write_diagnostics(diagnostics.run_matrix_diagnostics(returns, config), config)
    results = run_study(returns, config)
    metrics = _write_performance(results, config)
    figures = plots.generate_all_plots(returns, results, config)

    logger.info("Performance, net of transaction costs:\n%s", metrics.to_string(float_format=lambda value: f"{value: .4f}"))
    logger.info("Tables: %s", ", ".join(str(path.name) for path in tables))
    logger.info("Figures: %s", ", ".join(str(path.name) for path in figures))


def _write_performance(
    results: dict[str, WalkForwardResult],
    config: dict[str, Any],
) -> pd.DataFrame:
    """Save net-return, weight, turnover, and performance artifacts."""
    root = get_repo_root()
    directory = resolve_path(root, config["paths"]["tables_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    labels = {str(item["name"]): str(item["label"]) for item in config["strategies"]}
    rows = {
        name: summarize_performance(
            result.net_returns,
            result.applied_weights,
            result.turnover,
            result.rebalance_dates,
            float(config["annualization_factor"]),
            float(config["risk_free_rate"]),
            float(config["cvar_level"]),
        )
        for name, result in results.items()
    }
    metrics = performance_table(rows, labels)
    metrics.to_csv(directory / "performance_metrics.csv")
    display = _percent_display(metrics)
    write_booktabs_table(
        display,
        directory / "performance_metrics.tex",
        caption=(
            "Out-of-sample performance net of transaction costs. "
            "Return, volatility, maximum drawdown, daily historical CVaR, "
            "and average rebalance turnover are in percent. "
            "Turnover is $\\sum_i |\\Delta w_i|$ at each rebalance after inception. "
            "Eff.\\ N is the average inverse Herfindahl of the drifted holdings."
        ),
        label="tab:performance",
    )

    net = pd.DataFrame({name: result.net_returns for name, result in results.items()})
    net.index.name = "date"
    net.to_csv(directory / "strategy_net_returns.csv")
    turnover = pd.DataFrame({name: result.turnover for name, result in results.items()})
    turnover.index.name = "date"
    turnover.to_csv(directory / "strategy_turnover.csv")

    weight_frames = []
    for name, result in results.items():
        frame = result.applied_weights.copy()
        frame.columns = pd.MultiIndex.from_product([[name], frame.columns])
        weight_frames.append(frame)
    weights = pd.concat(weight_frames, axis=1)
    weights.to_csv(directory / "daily_weights.csv")

    targets = pd.concat(
        {name: result.rebalance_weights for name, result in results.items()},
        names=["strategy", "date"],
    )
    targets.to_csv(directory / "rebalance_weights.csv")
    logger.info("Wrote performance artifacts to %s.", directory)
    return metrics


def _percent_display(metrics: pd.DataFrame) -> pd.DataFrame:
    """Scale ratio statistics to percent for the LaTeX table."""
    display = metrics.copy()
    percent_columns = [
        "Ann. Return",
        "Ann. Volatility",
        "Max Drawdown",
        "CVaR 95%",
        "Avg. Turnover",
    ]
    for column in percent_columns:
        display[column] = display[column] * 100.0
    return display.rename(
        columns={
            "Ann. Return": "Ann. Return (%)",
            "Ann. Volatility": "Ann. Volatility (%)",
            "Max Drawdown": "Max Drawdown (%)",
            "CVaR 95%": "Daily CVaR 95% (%)",
            "Avg. Turnover": "Avg. Turnover (%)",
        }
    )


def _load_script(module_name: str, filename: str) -> Any:
    """Load a numbered script that is not a legal import identifier."""
    path = _CODE_DIR / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    main()
