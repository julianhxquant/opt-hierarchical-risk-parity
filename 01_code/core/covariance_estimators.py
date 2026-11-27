"""Covariance estimators used by the portfolio construction study.

Three estimators are implemented, each returned as a symmetric positive
semidefinite matrix:

1. the unbiased sample covariance;
2. the Ledoit-Wolf (2004) analytical shrinkage estimator toward a scaled
   identity;
3. a Marchenko-Pastur denoised covariance that replaces noise eigenvalues of
   the correlation matrix below ``λ+ = σ² (1 + sqrt(N / T))²`` and maps the
   result back to the sample variances, preserving their trace.

A numerical eigenvalue below zero is removed by adding ``|λ_min| I``. That
step only corrects floating-point indefiniteness. It is not a shrinkage knob.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_METHODS: frozenset[str] = frozenset({"sample", "ledoit_wolf", "rmt"})


@dataclass(frozen=True)
class CovarianceEstimate:
    """Covariance matrix together with the spectral facts used in diagnostics.

    Attributes
    ----------
    matrix : ndarray of shape (n_assets, n_assets)
        Symmetric positive semidefinite covariance.
    method : str
        ``sample``, ``ledoit_wolf``, or ``rmt``.
    n_observations, n_assets : int
        Sample size and cross-section used in the estimate.
    shrinkage : float or None
        Ledoit-Wolf intensity in ``[0, 1]``. ``None`` for other methods.
    sigma2, lambda_plus, lambda_minus : float or None
        Marchenko-Pastur parameters. ``None`` when the method is not RMT.
    n_signal_eigenvalues : int or None
        Count of correlation eigenvalues strictly above ``lambda_plus``.
    eigenvalues : ndarray of shape (n_assets,)
        Eigenvalues of ``matrix``, sorted ascending.
    """

    matrix: np.ndarray
    method: str
    n_observations: int
    n_assets: int
    shrinkage: float | None
    sigma2: float | None
    lambda_plus: float | None
    lambda_minus: float | None
    n_signal_eigenvalues: int | None
    eigenvalues: np.ndarray

    @property
    def lambda_min(self) -> float:
        """Smallest eigenvalue of the covariance."""
        return float(self.eigenvalues[0])

    @property
    def lambda_max(self) -> float:
        """Largest eigenvalue of the covariance."""
        return float(self.eigenvalues[-1])

    @property
    def condition_number(self) -> float:
        """Condition number ``λ_max / λ_min``.

        A singular matrix has an infinite condition number.
        """
        if self.lambda_min <= 0.0:
            return float("inf")
        return float(self.lambda_max / self.lambda_min)


def estimate_covariance(returns: np.ndarray, method: str) -> CovarianceEstimate:
    """Estimate a covariance from a return panel.

    Parameters
    ----------
    returns : ndarray of shape (n_observations, n_assets)
        Simple returns. Each column is an asset and each row is a date.
        The panel must be finite and contain at least two observations.
    method : {'sample', 'ledoit_wolf', 'rmt'}
        Estimator name.

    Returns
    -------
    CovarianceEstimate
        Symmetric positive semidefinite estimate and spectral diagnostics.

    Raises
    ------
    ValueError
        If the method name or the return panel is invalid.
    """
    if method not in _METHODS:
        known = ", ".join(sorted(_METHODS))
        raise ValueError(f"Unknown covariance method '{method}'. Expected one of: {known}.")
    panel = _as_return_matrix(returns)
    if method == "sample":
        matrix = sample_covariance(panel)
        shrinkage = None
        sigma2 = None
        lambda_plus = None
        lambda_minus = None
        n_signal = None
    elif method == "ledoit_wolf":
        matrix, shrinkage = ledoit_wolf_covariance(panel)
        sigma2 = None
        lambda_plus = None
        lambda_minus = None
        n_signal = None
    else:
        matrix, info = rmt_denoised_covariance(panel)
        shrinkage = None
        sigma2 = info["sigma2"]
        lambda_plus = info["lambda_plus"]
        lambda_minus = info["lambda_minus"]
        n_signal = info["n_signal_eigenvalues"]

    matrix = _make_psd(matrix)
    eigenvalues = np.linalg.eigvalsh(matrix)
    return CovarianceEstimate(
        matrix=matrix,
        method=method,
        n_observations=int(panel.shape[0]),
        n_assets=int(panel.shape[1]),
        shrinkage=shrinkage,
        sigma2=sigma2,
        lambda_plus=lambda_plus,
        lambda_minus=lambda_minus,
        n_signal_eigenvalues=n_signal,
        eigenvalues=eigenvalues,
    )


def sample_covariance(returns: np.ndarray) -> np.ndarray:
    """Unbiased sample covariance.

    Parameters
    ----------
    returns : ndarray of shape (n_observations, n_assets)
        Rows are observations. The sample mean is removed.

    Returns
    -------
    ndarray of shape (n_assets, n_assets)
        ``X_c^T X_c / (T - 1)``.
    """
    panel = _as_return_matrix(returns)
    centered = panel - panel.mean(axis=0, keepdims=True)
    scale = panel.shape[0] - 1
    return _symmetrize((centered.T @ centered) / scale)


def ledoit_wolf_covariance(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Analytical Ledoit-Wolf shrinkage toward a scaled identity.

    The intensity matches the block-free form of Ledoit and Wolf (2004) used
    by scikit-learn: with ``S`` the maximum-likelihood covariance (divisor
    ``T``) and ``μ = tr(S) / N``,

    .. math::

        \\hat\\Sigma = (1 - \\delta) S + \\delta \\mu I, \\qquad \\delta \\in [0, 1].

    The matrix is then multiplied by ``T / (T - 1)`` so its level matches the
    unbiased sample covariance. Hierarchical risk parity and minimum-variance
    weights are invariant to that rescaling; mean-variance utilities are not,
    so the estimators need a common scale.

    Parameters
    ----------
    returns : ndarray of shape (n_observations, n_assets)
        Return panel.

    Returns
    -------
    covariance : ndarray of shape (n_assets, n_assets)
        Shrunk covariance on the unbiased scale.
    shrinkage : float
        Intensity ``δ`` in ``[0, 1]``.
    """
    panel = _as_return_matrix(returns)
    n_samples, n_features = panel.shape
    centered = panel - panel.mean(axis=0, keepdims=True)
    squared = centered**2
    variance = np.sum(squared, axis=0) / n_samples
    mu = float(np.sum(variance) / n_features)
    gram = centered.T @ centered
    # ||S||_F^2 for the maximum-likelihood covariance S = gram / T.
    delta_ = float(np.sum(gram**2) / n_samples**2)
    beta_ = float(np.sum(squared.T @ squared))
    beta = (beta_ / n_samples - delta_) / (n_features * n_samples)
    delta = delta_ - 2.0 * mu * float(variance.sum()) + n_features * mu**2
    delta /= n_features
    beta = min(beta, delta)
    shrinkage = 0.0 if beta <= 0.0 or delta <= 0.0 else float(beta / delta)
    shrinkage = float(np.clip(shrinkage, 0.0, 1.0))
    mle = gram / n_samples
    shrunk = (1.0 - shrinkage) * mle + shrinkage * mu * np.eye(n_features)
    unbiased_scale = n_samples / (n_samples - 1.0)
    return _symmetrize(shrunk * unbiased_scale), shrinkage


def rmt_denoised_covariance(returns: np.ndarray) -> tuple[np.ndarray, dict[str, float | int]]:
    """Denoise a covariance with the Marchenko-Pastur upper edge.

    The sample correlation is decomposed, eigenvalues at or below

    .. math::

        \\lambda_+ = \\sigma^2 \\left(1 + \\sqrt{N / T}\\right)^2

    are replaced by their average, and the trace of that spectrum is unchanged.
    For a correlation matrix the canonical noise scale is ``σ² = 1`` because
    the average eigenvalue is one. The denoised correlation is rescaled to a
    unit diagonal and combined with the sample standard deviations, so the
    diagonal of the covariance, and therefore its trace, matches the sample
    covariance.

    Parameters
    ----------
    returns : ndarray of shape (n_observations, n_assets)
        Return panel.

    Returns
    -------
    covariance : ndarray of shape (n_assets, n_assets)
        Denoised covariance.
    info : dict
        ``sigma2``, ``lambda_plus``, ``lambda_minus``, and
        ``n_signal_eigenvalues``.
    """
    panel = _as_return_matrix(returns)
    sample = sample_covariance(panel)
    std = np.sqrt(np.clip(np.diag(sample), 0.0, None))
    if np.any(std <= 0.0):
        raise ValueError("RMT denoising requires strictly positive sample variances.")
    corr = sample / np.outer(std, std)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    denoised_corr, info = denoise_correlation(corr, n_observations=panel.shape[0])
    covariance = denoised_corr * np.outer(std, std)
    return _symmetrize(covariance), info


def denoise_correlation(corr: np.ndarray, n_observations: int) -> tuple[np.ndarray, dict[str, float | int]]:
    """Clip the noise bulk of a correlation matrix at the Marchenko-Pastur edge.

    Parameters
    ----------
    corr : ndarray of shape (n_assets, n_assets)
        Correlation matrix. It is symmetrized and its diagonal is set to one.
    n_observations : int
        Number of return observations ``T`` behind the correlation.

    Returns
    -------
    denoised : ndarray of shape (n_assets, n_assets)
        Denoised correlation with unit diagonal.
    info : dict
        Marchenko-Pastur parameters and the signal count.
    """
    if n_observations <= 1:
        raise ValueError("Marchenko-Pastur denoising requires T > 1.")
    matrix = _symmetrize(np.asarray(corr, dtype=float))
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Correlation matrix must be square.")
    n_assets = matrix.shape[0]
    matrix = np.clip(matrix, -1.0, 1.0)
    np.fill_diagonal(matrix, 1.0)

    values, vectors = np.linalg.eigh(matrix)
    sigma2 = 1.0
    ratio = n_assets / float(n_observations)
    lambda_plus = sigma2 * (1.0 + np.sqrt(ratio)) ** 2
    lambda_minus = sigma2 * (1.0 - np.sqrt(ratio)) ** 2
    lambda_minus = float(max(lambda_minus, 0.0))
    noise = values <= lambda_plus
    n_signal = int((~noise).sum())
    denoised_values = values.copy()
    if n_signal == 0:
        denoised_values[:] = float(values.mean())
    elif noise.any():
        denoised_values[noise] = float(values[noise].mean())
    denoised_values = np.clip(denoised_values, 0.0, None)

    rebuilt = _symmetrize((vectors * denoised_values) @ vectors.T)
    denoised = _to_correlation(rebuilt)
    info: dict[str, float | int] = {
        "sigma2": float(sigma2),
        "lambda_plus": float(lambda_plus),
        "lambda_minus": float(lambda_minus),
        "n_signal_eigenvalues": n_signal,
    }
    return denoised, info


def _to_correlation(matrix: np.ndarray) -> np.ndarray:
    """Rescale a positive-diagonal symmetric matrix to a correlation matrix."""
    scale = np.sqrt(np.clip(np.diag(matrix), 1e-18, None))
    corr = matrix / np.outer(scale, scale)
    np.fill_diagonal(corr, 1.0)
    corr = _symmetrize(corr)
    min_eig = float(np.linalg.eigvalsh(corr).min())
    if min_eig < 0.0:
        corr = corr + (-min_eig) * np.eye(corr.shape[0])
        corr = _to_correlation_without_recursion(corr)
    return corr


def _to_correlation_without_recursion(matrix: np.ndarray) -> np.ndarray:
    """Second diagonal normalization after a tiny positive ridge."""
    scale = np.sqrt(np.clip(np.diag(matrix), 1e-18, None))
    corr = matrix / np.outer(scale, scale)
    np.fill_diagonal(corr, 1.0)
    return _symmetrize(corr)


def _as_return_matrix(returns: np.ndarray) -> np.ndarray:
    """Validate a ``(T, N)`` finite return matrix."""
    panel = np.asarray(returns, dtype=float)
    if panel.ndim != 2:
        raise ValueError("returns must be a two-dimensional array of shape (T, N).")
    n_obs, n_assets = panel.shape
    if n_obs < 2 or n_assets < 1:
        raise ValueError("Covariance estimation requires T >= 2 and N >= 1.")
    if not np.isfinite(panel).all():
        raise ValueError("Return matrix contains non-finite values.")
    return panel


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    """Return the symmetric part of a square matrix."""
    return 0.5 * (matrix + matrix.T)


def _make_psd(matrix: np.ndarray) -> np.ndarray:
    """Symmetrize and lift a tiny negative eigenvalue to zero.

    Adding ``|λ_min| I`` moves the spectrum by a constant. For a matrix that
    is already positive semidefinite the shift is zero.
    """
    symmetric = _symmetrize(np.asarray(matrix, dtype=float))
    min_eig = float(np.linalg.eigvalsh(symmetric).min())
    if min_eig < 0.0:
        symmetric = symmetric + (-min_eig) * np.eye(symmetric.shape[0])
    return symmetric
