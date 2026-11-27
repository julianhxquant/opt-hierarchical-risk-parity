# Usage guide

All commands assume the repository root is the working directory. Paths inside the code are resolved from the file locations with `pathlib`, so the process does not depend on the shell starting in a particular folder, but the commands below are written from the root.

The study is pure Python. There are no notebooks.

## What each directory holds

| Path | Role |
| --- | --- |
| `00_data/raw/` | Auto-adjusted close prices, `adj_close_prices.csv`. |
| `00_data/processed/` | Aligned simple returns, `simple_returns.csv`. Rows with any missing price are dropped. Prices are not forward-filled. |
| `01_code/config.yaml` | Universe, dates, estimation window, rebalance frequency, transaction costs, linkage, risk aversion, L2 penalty, strategy list, and output paths. |
| `01_code/core/` | Data loader, covariance estimators, HRP, convex benchmarks, walk-forward engine, and performance statistics. |
| `01_code/scripts/` | Matrix diagnostics and figure generation. |
| `01_code/tests/` | Pytest suite for the simplex, positive semidefinite covariances, HRP algebra, and the no-look-ahead clock. |
| `01_code/main.py` | End-to-end pipeline. |
| `02_output/tables/` | CSV and LaTeX tables. |
| `02_output/figures/` | PNG and PDF figures. |
| `03_temp/` | Empty scratch directory. Its contents are gitignored; `.gitkeep` is not. |
| `04_guide/` | This guide, `research_note.tex`, and `references.bib`. |

## Install and run

```bash
pip install -r requirements.txt
python 01_code/main.py
```

`main.py` downloads adjusted closes with `yfinance` when the raw cache is missing or does not cover the configured universe and dates. Set `refresh_data: true` in `01_code/config.yaml` to force a new download. The pipeline then:

1. writes simple returns to `00_data/processed/simple_returns.csv`;
2. writes condition-number diagnostics to `02_output/tables/`;
3. walks every strategy in `strategies` forward;
4. writes performance, weights, and turnover tables;
5. writes the four figures to `02_output/figures/`.

The individual stages can also be launched on their own. The figure script calls the same pipeline so its charts match the tables.

```bash
python 01_code/scripts/01_matrix_diagnostics.py
python 01_code/scripts/02_generate_plots.py
```

## Tests

```bash
python -m pytest 01_code/tests -q
```

The tests do not download market data. They check four contracts:

- every optimizer returns weights that sum to one and lie in `[0, 1]`;
- sample, Ledoit-Wolf, and Marchenko-Pastur covariances are symmetric and positive semidefinite, including when `T < N`;
- HRP recovers the inverse-variance split on a two-asset diagonal covariance and the closed-form cluster split on a block-diagonal correlation;
- a weight at date `t` is computed from returns through `t` only. Changing returns after `t` does not change it, and the new target is applied to returns after the rebalance close.

## No-look-ahead clock

On a month-end close `t` that has a full trailing window of `estimation_window_days`:

- the estimator sees returns on `(t - window + 1, ..., t)` and no later row;
- the return realized on `t` was earned by the book drifted forward from the previous target;
- turnover is `sum_i |w_new - w_drifted|`;
- the cost is `turnover * transaction_cost_bps / 10000`, subtracted from that day's simple portfolio return;
- `w_new` earns the return on the next session.

The first target funds the book. It has no inherited position, so it does not contribute a turnover observation. Between rebalances, weights drift with asset total returns and are renormalized by the gross portfolio return.

HRP's internal cluster weights are inverse variance (`1 / sigma^2`). The IVP benchmark is inverse volatility (`1 / sigma`). Mean-variance and its L2 variant scale the daily mean and covariance by `annualization_factor` before applying `risk_aversion` and `l2_penalty`, so those two coefficients are in annual units.

## Research note

The note reads the tables and figures produced by the pipeline. From `04_guide/`:

```bash
pdflatex research_note
bibtex research_note
pdflatex research_note
pdflatex research_note
```

`research_note.tex` inputs `../02_output/tables/matrix_diagnostics_summary.tex`, `../02_output/tables/matrix_diagnostics_snapshot.tex`, and `../02_output/tables/performance_metrics.tex`, and includes the PDFs in `../02_output/figures/`. Run `python 01_code/main.py` before compiling, or those inputs will be missing.

## Changing the study

Edit `01_code/config.yaml` only. The Python modules do not carry a second copy of the universe, the date range, the window, the rebalance frequency, or the transaction cost. `linkage_method` accepts `single` or `ward`. A strategy row selects an `optimizer` (`equal_weight`, `ivp`, `gmv`, `mvo`, `mvo_l2`, `max_sharpe`, `hrp`) and a `covariance` (`sample`, `ledoit_wolf`, `rmt`). `plot_strategies` is the wealth, drawdown, and HHI set. `weight_stack_strategies` is the set of stacked-weight panels.
