"""Hierarchical risk parity from López de Prado (2016).

The allocator has three stages and never inverts the full covariance.

1. **Tree clustering.** Correlation is mapped to the distance
   ``d_ij = sqrt(0.5 * (1 - ρ_ij))``. Linkage is then run on the Euclidean
   distance between columns of that matrix,
   ``d̃_ij = sqrt(sum_k (d_ki - d_kj)^2)``.
2. **Quasi-diagonalization.** The linkage leaves are expanded from the root
   so that highly correlated assets sit next to each other and the largest
   covariances fall along the diagonal.
3. **Recursive bisection.** The seriated list is split top-down. Inside a
   cluster, inverse-variance weights ``w_i ∝ 1 / σ_i²`` define the cluster
   variance ``Ṽ = w^T Σ w``. The two children receive
   ``α = 1 - Ṽ_left / (Ṽ_left + Ṽ_right)`` and ``1 - α``.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.cluster.hierarchy import ClusterWarning, leaves_list, linkage
from scipy.spatial.distance import squareform

_LINKAGE_METHODS: frozenset[str] = frozenset({"single", "ward"})


def hierarchical_risk_parity(cov: np.ndarray, linkage_method: str) -> np.ndarray:
    """Compute long-only hierarchical risk parity weights.

    Parameters
    ----------
    cov : ndarray of shape (n_assets, n_assets)
        Covariance matrix. Variances on the diagonal must be strictly positive.
        The matrix is symmetrized; it does not have to be invertible.
    linkage_method : {'single', 'ward'}
        Agglomerative linkage used on the Euclidean column distances.

    Returns
    -------
    ndarray of shape (n_assets,)
        Fully invested long-only weights in the original asset order.
        They sum to one by construction of the bisection.

    Raises
    ------
    ValueError
        If the covariance or the linkage method is invalid.
    """
    matrix = _as_covariance(cov)
    n_assets = matrix.shape[0]
    if n_assets < 2:
        raise ValueError("Hierarchical risk parity requires at least two assets.")
    std = np.sqrt(np.diag(matrix))
    if np.any(std <= 0.0):
        raise ValueError("HRP requires strictly positive variances.")
    corr = matrix / np.outer(std, std)
    np.fill_diagonal(corr, 1.0)
    tree = cluster_linkage(corr, linkage_method)
    order = quasi_diagonalize(tree)
    if leaves_list(tree).tolist() != order:
        # Keep the optimizer and scipy's dendrogram on the same seriation.
        order = leaves_list(tree).tolist()
    return recursive_bisection(matrix, order)


def correlation_distance(corr: np.ndarray) -> np.ndarray:
    """Map a correlation matrix to López de Prado's distance.

    Parameters
    ----------
    corr : ndarray of shape (n_assets, n_assets)
        Correlation matrix. Entries are clipped to ``[-1, 1]``.

    Returns
    -------
    ndarray of shape (n_assets, n_assets)
        ``d_ij = sqrt(0.5 * (1 - ρ_ij))``, with a zero diagonal.
    """
    clipped = np.array(corr, dtype=float, copy=True)
    np.clip(clipped, -1.0, 1.0, out=clipped)
    np.fill_diagonal(clipped, 1.0)
    distance = np.sqrt(0.5 * (1.0 - clipped))
    np.fill_diagonal(distance, 0.0)
    return 0.5 * (distance + distance.T)


def euclidean_column_distance(distance: np.ndarray) -> np.ndarray:
    """Euclidean distance between columns of a distance matrix.

    Parameters
    ----------
    distance : ndarray of shape (n_assets, n_assets)
        Base distance ``d_ij``.

    Returns
    -------
    ndarray of shape (n_assets, n_assets)
        ``d̃_ij = sqrt(sum_k (d_ki - d_kj)^2)``.
    """
    squared_norm = np.sum(distance**2, axis=0)
    gram = distance.T @ distance
    squared = squared_norm[:, None] + squared_norm[None, :] - 2.0 * gram
    np.maximum(squared, 0.0, out=squared)
    transformed = np.sqrt(squared)
    np.fill_diagonal(transformed, 0.0)
    return 0.5 * (transformed + transformed.T)


def cluster_linkage(corr: np.ndarray, linkage_method: str) -> np.ndarray:
    """Cluster assets from a correlation matrix.

    Parameters
    ----------
    corr : ndarray of shape (n_assets, n_assets)
        Correlation matrix.
    linkage_method : {'single', 'ward'}
        Linkage method. Ward is applied to the rows of the base distance,
        whose Euclidean metric is ``d̃``. Single linkage is applied to the
        condensed form of ``d̃`` directly.

    Returns
    -------
    ndarray of shape (n_assets - 1, 4)
        SciPy linkage matrix.

    Raises
    ------
    ValueError
        If ``linkage_method`` is not ``single`` or ``ward``.
    """
    if linkage_method not in _LINKAGE_METHODS:
        raise ValueError("linkage_method must be 'single' or 'ward'.")
    base = correlation_distance(corr)
    transformed = euclidean_column_distance(base)
    if linkage_method == "ward":
        # Rows of `base` are points whose Euclidean distances equal `transformed`.
        # SciPy also notices that `base` itself is a hollow distance matrix and warns.
        # The rows are the intended observations, so the warning is not a defect.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ClusterWarning)
            return linkage(base, method="ward", metric="euclidean")
    condensed = squareform(transformed, checks=False)
    return linkage(condensed, method="single")


def quasi_diagonalize(linkage_matrix: np.ndarray) -> list[int]:
    """Seriate a linkage matrix so similar leaves are adjacent.

    The root's two children are expanded left to right until every entry is
    an original observation. This is the quasi-diagonal order used to reorder
    the covariance before recursive bisection.

    Parameters
    ----------
    linkage_matrix : ndarray of shape (n_assets - 1, 4)
        SciPy linkage matrix. Columns are left child, right child, distance,
        and leaf count.

    Returns
    -------
    list of int
        A permutation of ``range(n_assets)``.

    Raises
    ------
    RuntimeError
        If the expansion does not recover every asset exactly once.
    """
    tree = np.asarray(linkage_matrix, dtype=float)
    if tree.ndim != 2 or tree.shape[1] < 2:
        raise ValueError("Linkage matrix must have shape (n_assets - 1, 4).")
    n_assets = tree.shape[0] + 1
    order = [int(tree[-1, 0]), int(tree[-1, 1])]
    while max(order) >= n_assets:
        expanded: list[int] = []
        for node in order:
            if node >= n_assets:
                row = node - n_assets
                expanded.append(int(tree[row, 0]))
                expanded.append(int(tree[row, 1]))
            else:
                expanded.append(node)
        order = expanded
    if sorted(order) != list(range(n_assets)):
        raise RuntimeError("Quasi-diagonalization did not recover every asset.")
    return order


def recursive_bisection(cov: np.ndarray, sort_index: list[int]) -> np.ndarray:
    """Allocate variance top-down along a quasi-diagonal asset order.

    Parameters
    ----------
    cov : ndarray of shape (n_assets, n_assets)
        Covariance in the original asset order.
    sort_index : list of int
        Quasi-diagonal permutation. The list is split by position, not by a
        second clustering pass.

    Returns
    -------
    ndarray of shape (n_assets,)
        Long-only weights in the original asset order, summing to one.
    """
    matrix = _as_covariance(cov)
    n_assets = matrix.shape[0]
    if sorted(sort_index) != list(range(n_assets)):
        raise ValueError("sort_index must be a permutation of the assets.")
    weights = np.ones(n_assets, dtype=float)
    clusters: list[list[int]] = [list(sort_index)]
    while clusters:
        children: list[list[int]] = []
        for cluster in clusters:
            if len(cluster) < 2:
                continue
            split = len(cluster) // 2
            left = cluster[:split]
            right = cluster[split:]
            var_left = cluster_variance(matrix, left)
            var_right = cluster_variance(matrix, right)
            alpha = 1.0 - var_left / (var_left + var_right)
            weights[left] = weights[left] * alpha
            weights[right] = weights[right] * (1.0 - alpha)
            children.append(left)
            children.append(right)
        clusters = children
    return weights


def cluster_variance(cov: np.ndarray, items: list[int]) -> float:
    """Inverse-variance variance of one cluster.

    Parameters
    ----------
    cov : ndarray of shape (n_assets, n_assets)
        Full covariance.
    items : list of int
        Asset positions in the cluster.

    Returns
    -------
    float
        ``w^T Σ_cluster w`` with ``w_i ∝ 1 / σ_i²``.
    """
    block = cov[np.ix_(items, items)]
    weights = inverse_variance_weights(block)
    return float(weights @ block @ weights)


def inverse_variance_weights(cov_block: np.ndarray) -> np.ndarray:
    """Long-only inverse-variance weights inside one cluster.

    Parameters
    ----------
    cov_block : ndarray of shape (k, k)
        Cluster covariance. Only the diagonal is used.

    Returns
    -------
    ndarray of shape (k,)
        Weights proportional to ``1 / diag(Σ)``, summing to one.

    Raises
    ------
    ValueError
        If any variance is not strictly positive.
    """
    variance = np.diag(np.asarray(cov_block, dtype=float))
    if np.any(variance <= 0.0):
        raise ValueError("Inverse-variance weights require strictly positive variances.")
    raw = 1.0 / variance
    return raw / raw.sum()


def _as_covariance(cov: np.ndarray) -> np.ndarray:
    """Validate and symmetrize a covariance matrix."""
    matrix = np.asarray(cov, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Covariance must be a square matrix.")
    if not np.isfinite(matrix).all():
        raise ValueError("Covariance contains non-finite values.")
    return 0.5 * (matrix + matrix.T)
