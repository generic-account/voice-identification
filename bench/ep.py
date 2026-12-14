"""Expectation propagation for lapse-probit factors on compared GP differences.

The cavity and evidence calculations follow GPML, section 3.6. For a cavity
N(m, v), the tilted normalizer is lapse/2 + (1 - lapse) Phi(y*m/sqrt(1+v)).
Differentiating it gives the tilted moments without numerical quadrature.
"""

from dataclasses import dataclass
from math import exp, log, pi, sqrt

import numpy as np
from scipy.linalg import cho_solve, cholesky, eigh, solve_triangular
from scipy.linalg.blas import dger
from scipy.special import log_ndtr, ndtr

LOG_SQRT_2PI = 0.5 * log(2 * pi)


@dataclass(frozen=True)
class EPFit:
    log_evidence: float
    converged: bool
    basis: np.ndarray  # g = basis @ z, z has a standard normal prior
    mean: np.ndarray   # Gaussian proposal mean and covariance root in z
    root: np.ndarray   # upper triangular, covariance = root @ root.T
    precision: np.ndarray
    linear: np.ndarray


def _prior_basis(Kg):
    # Repeated comparisons and comparison cycles can make Kg singular. Work
    # on its Gaussian support so EP and importance sampling need no jitter.
    tolerance = len(Kg) * np.finfo(float).eps * np.max(np.abs(Kg).sum(axis=1), initial=0)
    try:
        root = cholesky(Kg, lower=True)
        if np.all(np.diag(root)**2 > tolerance):
            return root
    except np.linalg.LinAlgError:
        pass
    eigenvalues, vectors = eigh(Kg)
    if eigenvalues.min(initial=0) < -tolerance:
        raise np.linalg.LinAlgError("compared-difference covariance is not positive semidefinite")
    keep = eigenvalues > tolerance
    return vectors[:, keep] * np.sqrt(eigenvalues[keep])


def fit_ep(Kg, y, lapse, *, max_sweeps=80):
    """Fit damped Gaussian sites, skipping updates with negative precision.

    Updates are sequential, so each cavity sees the latest accepted sites.
    Rebuild the covariance after each sweep to limit rank-one update error.
    A fit that hits the sweep limit still supplies a proposal for sampling.
    """
    if max_sweeps < 1:
        raise ValueError("max_sweeps must be positive")
    basis = _prior_basis(Kg)
    dimension = basis.shape[1]
    identity = np.eye(dimension)
    precision, linear = np.zeros(len(y)), np.zeros(len(y))
    if not dimension:
        return EPFit(-len(y) * log(2), True, basis, np.zeros(0), identity, precision, linear)

    mean = np.zeros(len(y))
    covariance = np.array(basis @ basis.T, order="F")
    converged = False
    for _ in range(max_sweeps):
        max_change = 0.0
        for i, sign in enumerate(y):
            marginal_var = covariance[i, i]
            if marginal_var == 0.0:
                continue
            cavity_fraction = 1 - precision[i] * marginal_var
            if marginal_var < 0.0 or cavity_fraction <= 0.0:
                raise np.linalg.LinAlgError("invalid EP cavity variance")
            variance = marginal_var / cavity_fraction
            cavity_mean = (mean[i] - marginal_var * linear[i]) / cavity_fraction
            spread = sqrt(1 + variance)
            z = sign * cavity_mean / spread
            log_slope = -0.5 * z * z - LOG_SQRT_2PI
            if lapse == 0:
                ratio = exp(log_slope - log_ndtr(z))
            else:
                ratio = (1 - lapse) * exp(log_slope) / (lapse / 2 + (1 - lapse) * ndtr(z))
            curvature = ratio * (z + ratio) / (1 + variance)
            if curvature < 0:
                continue
            variance_ratio = 1 - variance * curvature
            new_precision = curvature / variance_ratio
            new_linear = (sign * ratio / spread + curvature * cavity_mean) / variance_ratio
            dp = 0.7 * (new_precision - precision[i])
            dl = 0.7 * (new_linear - linear[i])
            max_change = max(max_change, abs(dp), abs(dl))
            denom = 1 + dp * marginal_var
            column = covariance[:, i].copy()
            mean += column * ((dl - dp * mean[i]) / denom)
            covariance = dger(-dp / denom, column, column, a=covariance, overwrite_a=True)
            precision[i] += dp
            linear[i] += dl

        factor = cholesky(identity + basis.T @ (precision[:, None] * basis), lower=True)
        natural_mean = basis.T @ linear
        white_mean = cho_solve((factor, True), natural_mean)
        projected = solve_triangular(factor, basis.T, lower=True)
        mean = basis @ white_mean
        covariance = np.asfortranarray(projected.T @ projected)
        if max_change < 1e-7:
            converged = True
            break

    marginal_var = np.diag(covariance)
    cavity_fraction = 1 - precision * marginal_var
    if np.any(cavity_fraction <= 0):
        raise np.linalg.LinAlgError("invalid final EP cavity variance")
    variance = marginal_var / cavity_fraction
    cavity_mean = (mean - marginal_var * linear) / cavity_fraction
    z = y * cavity_mean / np.sqrt(1 + variance)
    tilted = log_ndtr(z) if lapse == 0 else np.log(lapse / 2 + (1 - lapse) * ndtr(z))
    # Normalize each unnormalized Gaussian site so its integral in the cavity
    # equals the tilted integral, including sites whose updates were skipped.
    denom = 1 + precision * variance
    site = (-0.5 * np.log(denom)
            + (variance * linear**2 + 2 * cavity_mean * linear - precision * cavity_mean**2)
            / (2 * denom))
    log_evidence = (0.5 * natural_mean @ white_mean - np.log(np.diag(factor)).sum()
                    + (tilted - site).sum())
    root = solve_triangular(factor.T, identity, lower=False)
    return EPFit(float(log_evidence), converged and np.isfinite(log_evidence), basis, white_mean, root,
                 precision, linear)
