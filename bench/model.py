"""Gaussian-process preference model over a fixed pool of voices.

Every candidate model is this one engine with a different kernel, so they differ
only in what shapes of taste they can represent:

- item:   each voice scored on its own (Bradley-Terry with a prior); no features
- ideal:  linear plus per-axis quadratic terms (an ideal point on each axis)
- quad:   linear plus all quadratic and pairwise interaction terms
- gp:     Matern 5/2 over the components + linear trend + per-voice term

Likelihood: P(first chosen) = lapse/2 + (1 - lapse) * Phi(f_first - f_second).
Inference: Laplace approximation in the space of compared differences
(Rasmussen & Williams, Algorithm 3.1), with Fisher scoring so the curvature
stays positive under the lapse term. Kernel scale and shape are chosen by the
Laplace marginal likelihood over a small grid.

Speed: the grid search works on kernel columns for the compared voices only
(never full matrices), and the scale is a multiplier on a shared unit-scale
kernel. Posterior draws use Matheron's rule, reusing one Cholesky factor of the
prior per kernel setting instead of factoring the posterior every trial.
"""

from itertools import product

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.special import ndtr

MODEL_LAPSE = 0.04
LINEAR_SHARE = 0.2
SCALES = [0.5, 1.0, 2.0, 4.0]
SQRT_2PI = np.sqrt(2 * np.pi)


def matern52(distance, length):
    r = np.sqrt(5) * distance / length
    return (1 + r + r * r / 3) * np.exp(-r)


class Kernels:
    """Unit-scale kernel matrices over the pool, by family and shape."""

    def __init__(self, pcs):
        x = pcs - pcs.mean(axis=0)
        self.n = len(x)
        self.linear = x @ x.T / np.trace(x.T @ x) * self.n  # average diagonal 1
        squared = (x * x).sum(axis=1)
        distance = np.sqrt(np.maximum(squared[:, None] + squared[None, :] - 2 * x @ x.T, 0))
        self.median_distance = np.median(distance[np.triu_indices(self.n, 1)])
        self.lengths = [0.35, 0.7, 1.4]
        self.matern = {s: matern52(distance, s * self.median_distance) for s in self.lengths}
        z = x / x.std(axis=0)
        ideal = np.column_stack([z, (z * z - 1) / np.sqrt(2)])
        rows, cols = np.triu_indices(z.shape[1])
        pairs = z[:, rows] * z[:, cols]
        quad = np.column_stack([z, (pairs - pairs.mean(axis=0)) / pairs.std(axis=0)])
        self.features = {"ideal": ideal, "quad": quad}

    def shapes(self, family):
        """Kernel settings other than scale."""
        if family == "gp":
            return [dict(length=l, nugget=v) for l, v in product(self.lengths, [0.1, 0.35])]
        return [{}]

    def default(self, family):
        return dict(scale=1.0, length=0.7, nugget=0.1) if family == "gp" else dict(scale=1.0)

    def _nugget(self, family, shape):
        if family == "item":
            return 1.0
        if family == "gp":
            return shape["nugget"]
        return 1e-3

    def columns(self, family, shape, index):
        """Unit-scale kernel K[:, index] without building K."""
        out = np.zeros((self.n, len(index)))
        if family == "gp":
            out += (1 - LINEAR_SHARE - shape["nugget"]) * self.matern[shape["length"]][:, index]
            out += LINEAR_SHARE * self.linear[:, index]
        elif family in self.features:
            phi = self.features[family]
            out += phi @ phi[index].T / phi.shape[1]
        out[index, np.arange(len(index))] += self._nugget(family, shape)
        return out

    def full(self, family, scale, **shape):
        if family == "item":
            K = np.zeros((self.n, self.n))
        elif family == "gp":
            K = ((1 - LINEAR_SHARE - shape["nugget"]) * self.matern[shape["length"]]
                 + LINEAR_SHARE * self.linear)
        else:
            phi = self.features[family]
            K = phi @ phi.T / phi.shape[1]
        K[np.diag_indices(self.n)] += self._nugget(family, shape)
        return scale ** 2 * K


def likelihood_terms(g, y, lapse=MODEL_LAPSE):
    """log p, its gradient in g, and Fisher information, for choices y = +1/-1."""
    p_first = lapse / 2 + (1 - lapse) * ndtr(g)
    p_observed = np.where(y > 0, p_first, 1 - p_first)
    slope = (1 - lapse) * np.exp(-0.5 * g * g) / SQRT_2PI
    gradient = y * slope / p_observed
    fisher = slope * slope / (p_first * (1 - p_first))
    return np.log(p_observed).sum(), gradient, fisher


def laplace(Kg, y, warm=None):
    """Mode of the Laplace approximation in difference space, by damped Fisher scoring."""
    T = len(y)
    a = np.zeros(T)
    if warm is not None:
        a[:len(warm)] = warm  # new pairs start with no pull on the fit
    g = Kg @ a
    objective = -np.inf
    eye = np.eye(T)
    for _ in range(40):
        _, gradient, fisher = likelihood_terms(g, y)
        root = np.sqrt(fisher)
        L = cholesky(eye + root[:, None] * Kg * root[None, :], lower=True)
        b = fisher * g + gradient
        a_new = b - root * cho_solve((L, True), root * (Kg @ b))
        step = 1.0
        while True:  # halve the step until the objective does not fall
            a_try = a + step * (a_new - a)
            g_try = Kg @ a_try
            value = -0.5 * a_try @ g_try + likelihood_terms(g_try, y)[0]
            if value >= objective - 1e-10 or step < 1e-3:
                break
            step /= 2
        change = np.max(np.abs(g_try - g))
        a, g, objective = a_try, g_try, value
        if change < 1e-6:
            break
    log_p, gradient, fisher = likelihood_terms(g, y)
    root = np.sqrt(fisher)
    L = cholesky(eye + root[:, None] * Kg * root[None, :], lower=True)
    evidence = -0.5 * a @ g + log_p - np.log(np.diag(L)).sum()
    return a, gradient, root, L, evidence


class Posterior:
    """Laplace posterior over all voices. KA = cov(f, compared differences)."""

    def __init__(self, K, KA, first, second, y, warm=None):
        self.K, self.KA = K, KA
        self.first, self.second = first, second
        if len(y) == 0:
            self.mean = np.zeros(len(K))
            self.v = np.zeros((0, len(K)))
            self.a = np.zeros(0)
            self.root = np.zeros(0)
            self.L = np.zeros((0, 0))
            self.evidence = 0.0
            return
        Kg = KA[first] - KA[second]
        self.a, gradient, self.root, self.L, self.evidence = laplace(Kg, y, warm)
        self.mean = KA @ gradient
        self.v = solve_triangular(self.L, self.root[:, None] * KA.T, lower=True)  # T x n

    def covariance(self):
        return self.K - self.v.T @ self.v

    def pair_variance(self, first, second):
        k = self.K[first, first] + self.K[second, second] - 2 * self.K[first, second]
        d = self.v[:, first] - self.v[:, second]
        return np.maximum(k - (d * d).sum(axis=0), 1e-12)

    def choice_probability(self, first, second):
        """Predicted P(first chosen), averaging over the posterior."""
        m = self.mean[first] - self.mean[second]
        var = self.pair_variance(first, second)
        return MODEL_LAPSE / 2 + (1 - MODEL_LAPSE) * ndtr(m / np.sqrt(1 + var))

    def sample(self, rng, prior_root):
        """One posterior draw over all voices (Matheron's rule)."""
        f0 = prior_root @ rng.normal(size=len(self.K))
        if len(self.a) == 0:
            return f0
        z = rng.normal(size=len(self.a))
        rhs = self.root * (f0[self.first] - f0[self.second]) + z
        correction = self.KA @ (self.root * cho_solve((self.L, True), rhs))
        return self.mean + f0 - correction


class Model:
    """A kernel family plus data; refits hyperparameters by evidence as data grows."""

    REFIT_AT = {10, 20, 30, 45, 60, 80, 100, 130, 160, 200, 250, 300, 350, 400}

    def __init__(self, kernels, family, **options):
        self.kernels, self.family = kernels, family
        self.first, self.second, self.y = [], [], []
        self.set_hyper(kernels.default(family))
        self.posterior = Posterior(self.K, self.KA, *self.arrays())

    def set_hyper(self, hyper):
        self.hyper = hyper
        self.K = self.kernels.full(self.family, **hyper)
        first, second, _ = self.arrays()
        self.KA = self.K[:, first] - self.K[:, second]
        self._prior_root = None

    def prior_root(self):
        if self._prior_root is None:
            jitter = 1e-8 * np.mean(np.diag(self.K))
            self._prior_root = cholesky(self.K + jitter * np.eye(len(self.K)), lower=True)
        return self._prior_root

    def arrays(self):
        return (np.array(self.first, dtype=int), np.array(self.second, dtype=int),
                np.array(self.y, dtype=float))

    def add(self, first, second, chose_first):
        self.first.append(first)
        self.second.append(second)
        self.y.append(1.0 if chose_first else -1.0)
        f, s, y = self.arrays()
        if len(y) in self.REFIT_AT:
            self.refit(f, s, y)
            warm = None
        else:
            self.KA = np.column_stack([self.KA, self.K[:, first] - self.K[:, second]])
            warm = self.posterior.a
        self.posterior = Posterior(self.K, self.KA, f, s, y, warm=warm)

    def refit(self, f, s, y):
        compared = np.unique(np.concatenate([f, s]))
        position = np.searchsorted(compared, np.arange(self.kernels.n))
        best = None
        for shape in self.kernels.shapes(self.family):
            cols = self.kernels.columns(self.family, shape, compared)   # n x m, unit scale
            unit_KA = cols[:, position[f]] - cols[:, position[s]]
            unit_Kg = unit_KA[f] - unit_KA[s]
            for scale in SCALES:
                evidence = laplace(scale ** 2 * unit_Kg, y)[4]
                if best is None or evidence > best[0]:
                    best = (evidence, dict(scale=scale, **shape))
        if best[1] != self.hyper:
            self.set_hyper(best[1])
        else:
            self.KA = self.K[:, f] - self.K[:, s]
