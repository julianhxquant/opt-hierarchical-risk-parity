# Hierarchical Risk Parity

Out-of-sample study of Marcos López de Prado's hierarchical risk parity (HRP) on a diversified ETF universe. The repository compares HRP, under three covariance estimators, with long-only equal weight, inverse volatility, global minimum variance, mean-variance, L2-regularized mean-variance, and maximum Sharpe.

Weights on a rebalance date use only the trailing estimation window. They earn subsequent returns. Transaction costs are charged on the L1 turnover between the drifted book and the new target.

This is research code, not an investment recommendation.

## Layout

```text
00_data/        raw adjusted closes and processed simple returns
01_code/        configuration, library, scripts, and tests
02_output/      tables and figures
03_temp/        scratch space (contents are gitignored)
04_guide/       usage guide and LaTeX research note
```

## Run

From the repository root, with the dependencies in `requirements.txt`:

```bash
pip install -r requirements.txt
python 01_code/main.py
python -m pytest 01_code/tests -q
```

`01_code/config.yaml` holds the universe, dates, 252-day window, month-end rebalance, 5 bp transaction cost, and linkage method. The commands, the no-look-ahead clock, and the research-note build are documented in [`04_guide/usage_guide.md`](04_guide/usage_guide.md). The write-up is [`04_guide/research_note.tex`](04_guide/research_note.tex).
