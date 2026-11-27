"""Long-only benchmark portfolios.

Equal weight and inverse volatility are closed form. Global minimum variance,
mean-variance, L2-regularized mean-variance, and maximum Sharpe are convex
programs solved with CVXPY. Every optimizer returns a weight vector on the
probability simplex: weights are non-negative and sum to one.

Mean-variance uses the utility

.. math::

    \\mu_a^\\top w - \\frac{\\gamma}{2} w^\\top \\Sigma_a w
    - \\frac{\\lambda}{2} \\|w\\|_2^2

where ``(μ_a, Σ_a)`` are the daily moments scaled by the configured
annualization factor and ``λ = 0`` unless L2 regularization is requested.
Scaling the mean and the covariance by the same constant does not change the
argmax when ``λ = 0``. It puts a nonzero L2 penalty in annual units.
"""

from __future__ import annotations

import inspect

import cvxpy as cp
import numpy as np

_SOLVERS: tuple[str, ...] = ("CLARABEL", "OSQP", "SCS")
_QUAD_KW: dict[str, bool] = {}
if "assume_PSD" in inspect.signature(cp.quad_form).parameters:
    _QUAD_KW["assume_PSD"] = True


def equal_weight(n_assets: int) -> np.ndarray:
    """Return the ``1 / N`` portfolio.

    Parameters
    ----------
    n_assets : int
        Number of assets. Must be at least one.

    Returns
    -------
    ndarray of shape (n_assets,)
        Equal weights.
    """
    if n_assets < 1:
        raise ValueError("n_assets must be at least 1.")
    return np.full(n_assets, 1.0 / n_assets, dtype=float)


def inverse_volatility(cov: np.ndarray) -> np.ndarray:
    """Return weights proportional to inverse volatility.

    This benchmark uses ``1 / σ_i``. It is not the inverse-variance portfolio
    used inside hierarchical risk parity, which uses ``1 / σ_i²``.

    Parameters
    ----------
    cov : ndarray of shape (n_assets, n_assets)
        Covariance. Only the diagonal is used.

    Returns
    -------
    ndarray of shape (n_assets,)
        Long-only weights summing to one.

    Raises
    ------
    ValueError
        If any variance is not strictly positive.
    """
    variance = np.diag(_as_square(cov))
    if np.any(variance <= 0.0):
        raise ValueError("Inverse volatility requires strictly positive variances.")
    raw = 1.0 / np.sqrt(variance)
    return raw / raw.sum()


def global_minimum_variance(cov: np.ndarray) -> np.ndarray:
    """Solve the long-only global minimum-variance problem.

    .. math::

        \\min_w w^\\top \\Sigma w
        \\quad \\text{s.t.} \\quad \\mathbf{1}^\\top w = 1,\\ w \\ge 0.

    Parameters
    ----------
    cov : ndarray of shape (n_assets, n_assets)
        Covariance matrix.

    Returns
    -------
    ndarray of shape (n_assets,)
        Long-only weights summing to one.
    """
    matrix = _solver_covariance(cov)
    n_assets = matrix.shape[0]
    weights = cp.Variable(n_assets)
    objective = cp.Minimize(_quad(weights, matrix))
    problem = cp.Problem(objective, [cp.sum(weights) == 1, weights >= 0])
    _solve(problem)
    return _long_only_normalized(weights.value)


def mean_variance(
    mean: np.ndarray,
    cov: np.ndarray,
    risk_aversion: float,
    annualization_factor: float,
) -> np.ndarray:
    """Solve long-only mean-variance utility maximization.

    Parameters
    ----------
    mean : ndarray of shape (n_assets,)
        Mean simple return in the same units as ``cov`` (daily in this study).
    cov : ndarray of shape (n_assets, n_assets)
        Covariance in those same units.
    risk_aversion : float
        Positive risk aversion ``γ`` applied after annualization.
    annualization_factor : float
        Positive factor applied to both the mean and the covariance.

    Returns
    -------
    ndarray of shape (n_assets,)
        Long-only weights summing to one.
    """
    return _mean_variance(
        mean=mean,
        cov=cov,
        risk_aversion=risk_aversion,
        annualization_factor=annualization_factor,
        l2_penalty=0.0,
    )


def mean_variance_l2(
    mean: np.ndarray,
    cov: np.ndarray,
    risk_aversion: float,
    l2_penalty: float,
    annualization_factor: float,
) -> np.ndarray:
    """Solve long-only mean-variance with an L2 penalty on weights.

    Parameters
    ----------
    mean : ndarray of shape (n_assets,)
        Mean simple return.
    cov : ndarray of shape (n_assets, n_assets)
        Covariance.
    risk_aversion : float
        Positive risk aversion applied to the annualized covariance.
    l2_penalty : float
        Non-negative penalty ``λ`` on ``0.5 ||w||²``. A very large value
        collapses the solution to equal weight.
    annualization_factor : float
        Positive factor applied to the mean and the covariance.

    Returns
    -------
    ndarray of shape (n_assets,)
        Long-only weights summing to one.
    """
    return _mean_variance(
        mean=mean,
        cov=cov,
        risk_aversion=risk_aversion,
        annualization_factor=annualization_factor,
        l2_penalty=l2_penalty,
    )


def maximum_sharpe(excess_mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Solve the long-only maximum-Sharpe portfolio.

    The quasi-convex Sharpe ratio is solved through the equivalent program

    .. math::

        \\min_w w^\\top \\Sigma w
        \\quad \\text{s.t.} \\quad \\mu_e^\\top w = 1,\\ w \\ge 0,

    and the solution is normalized onto the simplex. If every excess mean is
    non-positive, no long-only portfolio has a positive excess return and the
    function falls back to global minimum variance.

    Parameters
    ----------
    excess_mean : ndarray of shape (n_assets,)
        Mean return in excess of the risk-free rate, in the same units as
        ``cov``.
    cov : ndarray of shape (n_assets, n_assets)
        Covariance.

    Returns
    -------
    ndarray of shape (n_assets,)
        Long-only weights summing to one.
    """
    excess = np.asarray(excess_mean, dtype=float).ravel()
    matrix = _solver_covariance(cov)
    if excess.shape != (matrix.shape[0],):
        raise ValueError("excess_mean length must match the covariance dimension.")
    if not np.isfinite(excess).all():
        raise ValueError("excess_mean contains non-finite values.")
    if np.all(excess <= 0.0):
        return global_minimum_variance(matrix)

    weights = cp.Variable(matrix.shape[0])
    objective = cp.Minimize(_quad(weights, matrix))
    problem = cp.Problem(objective, [excess @ weights == 1, weights >= 0])
    try:
        _solve(problem)
        raw = np.asarray(weights.value, dtype=float).ravel()
    except RuntimeError:
        return global_minimum_variance(matrix)
    if not np.all(np.isfinite(raw)) or float(np.sum(np.clip(raw, 0.0, None))) <= 0.0:
        return global_minimum_variance(matrix)
    return _long_only_normalized(raw)


def _mean_variance(
    mean: np.ndarray,
    cov: np.ndarray,
    risk_aversion: float,
    annualization_factor: float,
    l2_penalty: float,
) -> np.ndarray:
    """Shared long-only mean-variance solver."""
    if risk_aversion <= 0.0:
        raise ValueError("risk_aversion must be positive.")
    if l2_penalty < 0.0:
        raise ValueError("l2_penalty must be non-negative.")
    if annualization_factor <= 0.0:
        raise ValueError("annualization_factor must be positive.")
    mu = np.asarray(mean, dtype=float).ravel() * float(annualization_factor)
    matrix = _solver_covariance(cov) * float(annualization_factor)
    if mu.shape != (matrix.shape[0],):
        raise ValueError("mean length must match the covariance dimension.")
    if not np.isfinite(mu).all():
        raise ValueError("mean contains non-finite values.")

    weights = cp.Variable(matrix.shape[0])
    utility = mu @ weights - 0.5 * float(risk_aversion) * _quad(weights, matrix)
    if l2_penalty > 0.0:
        utility -= 0.5 * float(l2_penalty) * cp.sum_squares(weights)
    problem = cp.Problem(cp.Maximize(utility), [cp.sum(weights) == 1, weights >= 0])
    _solve(problem)
    return _long_only_normalized(weights.value)


def _quad(weights: cp.Variable, cov: np.ndarray) -> cp.Expression:
    """Quadratic form, marked PSD when this CVXPY build allows it."""
    return cp.quad_form(weights, cov, **_QUAD_KW)


def _solve(problem: cp.Problem) -> None:
    """Solve a small QP, trying the bundled solvers in order."""
    last_status: str | None = None
    for name in _SOLVERS:
        solver = getattr(cp, name, None)
        if solver is None:
            continue
        try:
            problem.solve(solver=solver, verbose=False)
        except (cp.SolverError, ValueError) as exc:
            last_status = str(exc)
            continue
        if problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
            return
        last_status = str(problem.status)
    raise RuntimeError(f"No convex solver returned an optimal portfolio ({last_status}).")


def _solver_covariance(cov: np.ndarray) -> np.ndarray:
    """Symmetrize a covariance and add a negligible ridge for the QP Hessian.

    The ridge is ``1e-10 I``. It keeps a semidefinite sample matrix inside the
    solver's floating-point domain. It is not an economic shrinkage parameter;
    L2 regularization is a separate, configured penalty.
    """
    matrix = _as_square(cov)
    return matrix + 1e-10 * np.eye(matrix.shape[0])


def _as_square(cov: np.ndarray) -> np.ndarray:
    """Validate a finite square matrix and return its symmetric part."""
    matrix = np.asarray(cov, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Covariance must be a square matrix.")
    if matrix.shape[0] < 1:
        raise ValueError("Covariance must have at least one asset.")
    if not np.isfinite(matrix).all():
        raise ValueError("Covariance contains non-finite values.")
    return 0.5 * (matrix + matrix.T)


def _long_only_normalized(weights: np.ndarray | None) -> np.ndarray:
    """Project a solver vector onto the long-only simplex.

    Materially negative weights are rejected. Values inside ``1e-8`` of zero
    are numerical dust and are clipped before renormalizing.
    """
    if weights is None:
        raise RuntimeError("Solver did not return a weight vector.")
    raw = np.asarray(weights, dtype=float).ravel()
    if not np.all(np.isfinite(raw)):
        raise RuntimeError("Solver returned non-finite weights.")
    if np.any(raw < -1e-6):
        raise RuntimeError("Solver returned materially negative weights.")
    clipped = np.clip(raw, 0.0, None)
    total = float(clipped.sum())
    if total <= 0.0:
        raise RuntimeError("Solver returned an empty portfolio.")
    return clipped / total
