"""Publication figures for the hierarchical risk parity study.

Figures, written to ``02_output/figures`` as PNG and PDF:

1. hierarchical clustering dendrogram;
2. raw and quasi-diagonal correlation heatmaps;
3. out-of-sample wealth and drawdown;
4. stacked weights and the Herfindahl path.

    python 01_code/scripts/02_generate_plots.py

The standalone entry point runs the full pipeline, which also refreshes the
tables consumed by the research note.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from core.covariance_estimators import sample_covariance
from core.data_loader import get_repo_root, resolve_path
from core.hrp_optimizer import cluster_linkage, quasi_diagonalize
from core.walk_forward_engine import WalkForwardResult, rebalance_schedule, trailing_window
from scipy.cluster.hierarchy import dendrogram

_ASSET_COLORS: tuple[str, ...] = (
    "#4C78A8",
    "#F58518",
    "#E45756",
    "#72B7B2",
    "#54A24B",
    "#EECA3B",
    "#B279A2",
    "#FF9DA6",
    "#9D755D",
    "#BAB0AC",
    "#1F4E79",
    "#86BCB6",
)
_LINE_COLORS: tuple[str, ...] = (
    "#D55E00",
    "#0072B2",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#000000",
)


def generate_all_plots(
    returns: pd.DataFrame,
    results: dict[str, WalkForwardResult],
    config: dict,
) -> list[Path]:
    """Build the four study figures from a completed walk-forward run.

    Parameters
    ----------
    returns : pandas.DataFrame
        Aligned simple returns.
    results : dict
        Strategy name to walk-forward result. Every name listed under
        ``plot_strategies`` and ``weight_stack_strategies`` must be present.
    config : dict
        Study configuration. Linkage, the estimation window, and the output
        directory are read from it.

    Returns
    -------
    list of pathlib.Path
        PNG and PDF files written.
    """
    _apply_style()
    window = trailing_window(
        returns,
        pd.Timestamp(
            rebalance_schedule(
                returns,
                int(config["estimation_window_days"]),
                str(config["rebalance_freq"]),
            )[-1]
        ),
        int(config["estimation_window_days"]),
    )
    labels = {str(item["name"]): str(item["label"]) for item in config["strategies"]}
    directory = resolve_path(get_repo_root(), config["paths"]["figures_dir"])
    written: list[Path] = []
    written.extend(_save(_dendrogram(window, str(config["linkage_method"])), directory, "01_dendrogram"))
    written.extend(_save(_correlation_heatmaps(window, str(config["linkage_method"])), directory, "02_correlation_heatmaps"))
    written.extend(
        _save(
            _wealth_and_drawdown(results, list(config["plot_strategies"]), labels),
            directory,
            "03_cumulative_wealth_drawdown",
        )
    )
    written.extend(
        _save(
            _weights_and_hhi(
                results,
                list(config["weight_stack_strategies"]),
                list(config["plot_strategies"]),
                labels,
            ),
            directory,
            "04_weight_stability_hhi",
        )
    )
    return written


def _dendrogram(window: pd.DataFrame, linkage_method: str) -> Figure:
    """Hierarchical clustering of the last estimation window."""
    correlation = _correlation(window)
    tree = cluster_linkage(correlation, linkage_method)
    figure, axis = plt.subplots(figsize=(10.5, 5.2))
    dendrogram(
        tree,
        labels=[str(column) for column in window.columns],
        leaf_rotation=90,
        leaf_font_size=9,
        color_threshold=0,
        above_threshold_color="#1F4E79",
        ax=axis,
    )
    end = pd.Timestamp(window.index.max()).date()
    start = pd.Timestamp(window.index.min()).date()
    axis.set_title(f"Hierarchical clustering, {start} to {end}")
    axis.set_ylabel("Euclidean distance between correlation-distance profiles")
    axis.set_xlabel("")
    figure.tight_layout()
    return figure


def _correlation_heatmaps(window: pd.DataFrame, linkage_method: str) -> Figure:
    """Raw correlation beside the same matrix in quasi-diagonal order."""
    assets = [str(column) for column in window.columns]
    correlation = _correlation(window)
    order = quasi_diagonalize(cluster_linkage(correlation, linkage_method))
    ordered = correlation[np.ix_(order, order)]
    ordered_labels = [assets[position] for position in order]
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 5.4), constrained_layout=True)
    image = _heatmap(axes[0], correlation, assets, "Original order")
    _heatmap(axes[1], ordered, ordered_labels, "Quasi-diagonal order")
    colorbar = figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04)
    colorbar.set_label("Correlation")
    end = pd.Timestamp(window.index.max()).date()
    figure.suptitle(f"Correlation structure, estimation window ending {end}", fontsize=12)
    return figure


def _heatmap(axis: Axes, values: np.ndarray, labels: list[str], title: str):
    """Draw one correlation matrix on a diverging scale."""
    image = axis.imshow(values, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="equal")
    axis.set_xticks(np.arange(len(labels)))
    axis.set_yticks(np.arange(len(labels)))
    axis.set_xticklabels(labels, rotation=90)
    axis.set_yticklabels(labels)
    axis.set_title(title)
    axis.tick_params(length=0)
    return image


def _wealth_and_drawdown(
    results: dict[str, WalkForwardResult],
    names: list[str],
    labels: dict[str, str],
) -> Figure:
    """Growth of one unit and the drawdown of the same net-of-cost paths."""
    figure, axes = plt.subplots(2, 1, figsize=(10.4, 7.2), sharex=True, constrained_layout=True)
    colors = _line_colors(names)
    for name in names:
        result = results[name]
        wealth = np.cumprod(1.0 + result.net_returns.to_numpy(dtype=float))
        peak = np.maximum.accumulate(wealth)
        drawdown = wealth / peak - 1.0
        axes[0].plot(result.net_returns.index, wealth, color=colors[name], lw=1.6, label=labels[name])
        axes[1].plot(result.net_returns.index, drawdown, color=colors[name], lw=1.4, label=labels[name])
    axes[0].set_ylabel("Growth of 1")
    axes[0].set_title("Out-of-sample wealth, net of transaction costs")
    axes[1].set_ylabel("Drawdown")
    axes[1].set_title("Drawdown of the same paths")
    axes[1].axhline(0.0, color="#666666", lw=0.6)
    for axis in axes:
        axis.legend(frameon=False, ncol=2)
        axis.xaxis.set_major_locator(mdates.YearLocator())
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    return figure


def _weights_and_hhi(
    results: dict[str, WalkForwardResult],
    stack_names: list[str],
    hhi_names: list[str],
    labels: dict[str, str],
) -> Figure:
    """Stacked holdings for the configured books and the HHI of the comparison set."""
    n_stacks = len(stack_names)
    figure, axes = plt.subplots(
        n_stacks + 1,
        1,
        figsize=(10.6, 3.1 * (n_stacks + 1)),
        sharex=True,
        constrained_layout=True,
    )
    if n_stacks + 1 == 1:
        axes = np.array([axes])
    asset_labels: list[str] | None = None
    for axis, name in zip(axes[:-1], stack_names):
        weights = results[name].applied_weights
        asset_labels = [str(column) for column in weights.columns]
        axis.stackplot(
            weights.index,
            weights.to_numpy(dtype=float).T,
            colors=_ASSET_COLORS[: weights.shape[1]],
            labels=asset_labels,
            linewidth=0.0,
        )
        axis.set_ylim(0.0, 1.0)
        axis.set_ylabel("Weight")
        axis.set_title(f"{labels[name]} holdings")
    axes[0].legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        fontsize=8,
        ncol=1,
    )
    colors = _line_colors(hhi_names)
    hhi_axis = axes[-1]
    for name in hhi_names:
        weights = results[name].applied_weights
        hhi = np.sum(weights.to_numpy(dtype=float) ** 2, axis=1)
        hhi_axis.plot(weights.index, hhi, color=colors[name], lw=1.5, label=labels[name])
    hhi_axis.set_ylabel("HHI")
    hhi_axis.set_title(r"Concentration, $\mathrm{HHI}_t = \sum_i w_{i,t}^2$")
    hhi_axis.legend(frameon=False, ncol=2)
    hhi_axis.xaxis.set_major_locator(mdates.YearLocator())
    hhi_axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    return figure


def _correlation(window: pd.DataFrame) -> np.ndarray:
    """Sample correlation of a return window, with a unit diagonal."""
    covariance = sample_covariance(window.to_numpy(dtype=float))
    std = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    corr = covariance / np.outer(std, std)
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -1.0, 1.0)


def _line_colors(names: list[str]) -> dict[str, str]:
    """Assign a stable color to each series in list order."""
    return {name: _LINE_COLORS[position % len(_LINE_COLORS)] for position, name in enumerate(names)}


def _apply_style() -> None:
    """Matplotlib defaults for the saved figures."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _save(figure: Figure, directory: Path, stem: str) -> list[Path]:
    """Write one figure as PNG and PDF, then close it."""
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for extension in ("png", "pdf"):
        path = directory / f"{stem}.{extension}"
        figure.savefig(path)
        written.append(path)
    plt.close(figure)
    return written


def main() -> None:
    """Run the full study so the figures match the saved tables."""
    _CODE_MAIN = _CODE_DIR / "main.py"
    spec_name = "hrp_study_main"
    import importlib.util

    spec = importlib.util.spec_from_file_location(spec_name, _CODE_MAIN)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {_CODE_MAIN}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec_name] = module
    spec.loader.exec_module(module)
    module.main()


if __name__ == "__main__":
    main()
