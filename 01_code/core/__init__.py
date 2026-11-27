"""Core library for the hierarchical risk parity study.

Modules
-------
data_loader
    Adjusted-price download and simple-return construction.
covariance_estimators
    Sample, Ledoit-Wolf, and Marchenko-Pastur denoised covariances.
hrp_optimizer
    López de Prado hierarchical risk parity.
convex_optimizers
    Equal weight, inverse volatility, and convex mean-variance benchmarks.
walk_forward_engine
    Out-of-sample rebalancing with drifted weights and transaction costs.
portfolio_metrics
    Performance, tail-risk, turnover, and concentration statistics.
"""
