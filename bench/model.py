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

Options
-------
`Model(kernels, family, **options)`. With every option at its default the model is
the pilot model, bit for bit (that code path is kept verbatim; see
bench/tests/test_model.py). Each option is independent:

- ard=True        one Matern length per input axis, fitted by evidence (gp only).
- learn_mix=True  linear, per-voice (nugget) and, if present, additive and PC/raw
                  shares fitted as continuous hyperparameters (gp only).
- lapse="fit"     lapse chosen from LAPSES by evidence at each refit; or a float.
- average="bma"   mixture over the best settings by evidence instead of the argmax.
- inputs=         "pc10" (default), "raw", "pc10+raw", "rawpca<k>" (gp only).
                  "pc10+raw" uses equal block weights unless learn_mix is on.
- additive=True   adds a first-order additive Matern component (gp only).

Tuning knobs (keyword only): bma_max, bma_min, ard_prior_sd, mix_prior_sd,
scale_prior_sd, fit_iterations, lapses.

How a refit works when any option is on (`Model._refit_options`):

1. Grid stage: search the pilot grid for discrete models, or profile it one
   coordinate at a time for continuous models. Then search the enabled discrete
   extras at the current setting. Each fit uses only compared voices.
2. Continuous stage: maximize Laplace evidence plus a weak Gaussian prior in
   log space around the profiled grid setting. ARD frees log lengths and
   learn_mix frees log scale within the pilot scale limits, share logits and
   the split logit. Projected L-BFGS uses the analytic gradient and starts at
   whichever scores better between the previous fit and the grid setting.
3. Choice: argmax keeps the fitted setting. BMA uses the discrete candidates
   or, after continuous fitting, a small grid around the fit. It keeps up to
   `bma_max` candidates with weight > `bma_min` (at least one) and reweights
   retained posteriors by exp(evidence) each trial.

The browser port needs Cholesky, triangular solves, one LU solve per gradient,
stable normal tails for zero lapse, and projected L-BFGS. The sparse difference
operator can use two index arrays. Raw PCA preprocessing can stay offline.
Additive kernels average one dense Matern matrix per axis once per length.
"""

import re
from itertools import product

import numpy as np
from scipy import sparse
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.linalg.lapack import dpotri
from scipy.special import log_ndtr, ndtr

from .voices import standardize

MODEL_LAPSE = 0.04
LINEAR_SHARE = 0.2
SCALES = [0.5, 1.0, 2.0, 4.0]
SQRT_2PI = np.sqrt(2 * np.pi)
LOG_SQRT_2PI = np.log(SQRT_2PI)
PROBABILITY_LIMITS = (np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))

# Settings searched by the optional model features (see the module docstring).
LAPSES = (0.0, 0.02, 0.04, 0.08, 0.15)
NUGGETS = (0.1, 0.35)
ADDITIVE_SHARES = (0.15, 0.35)
ADDITIVE_LENGTHS = (0.5, 1.0, 2.0)   # times each axis SD
SPLITS = (0.25, 0.5, 0.75)           # share of the Matern and linear parts on the PCs
INPUT_KINDS = re.compile(r"^(pc10|raw|pc10\+raw|rawpca[1-9][0-9]*)$")
SHARE_BOUND = 4.0    # continuous stage: logits within +-4 of the grid optimum
LENGTH_BOUND = 3.0   # log lengths within +-3 (a factor of 20)


def matern52(distance, length):
    r = np.sqrt(5) * distance / length
    return (1 + r + r * r / 3) * np.exp(-r)


def squared_distances(x):
    squared = (x * x).sum(axis=1)
    return np.maximum(squared[:, None] + squared[None, :] - 2 * x @ x.T, 0)


class Block:
    """One set of input axes (e.g. the 10 PCs, or the 88 raw measurements)."""

    def __init__(self, x, linear=None, distance=None, matern=None):
        self.x = x - x.mean(axis=0)
        self.n, self.d = self.x.shape
        sd = self.x.std(axis=0)
        sd[sd == 0] = 1
        self.sd = sd
        if linear is None:
            linear = self.x @ self.x.T
            variance = np.trace(linear) / self.n
            if variance > 0:
                linear /= variance
        self.linear = linear
        if distance is None:
            distance = np.sqrt(squared_distances(self.x))
        self.distance = distance
        self.median_distance = np.median(distance[np.triu_indices(self.n, 1)])
        if self.median_distance == 0:
            self.median_distance = 1.0
        self._iso = {} if matern is None else matern

    def iso(self, multiple):
        """Isotropic unit Matern over all voices, length = multiple x median distance (cached)."""
        if multiple not in self._iso:
            self._iso[multiple] = matern52(self.distance, multiple * self.median_distance)
        return self._iso[multiple]

    def ard(self, multiples, index=None, slopes=False):
        """ARD unit Matern on voices `index` (None = all), lengths = multiples x median distance.

        With slopes=True also returns z = x / length and c = (5/3)(1 + r) exp(-r), so that
        dK_ij / dlog(length_k) = c_ij (z_ik - z_jk)^2.
        """
        x = self.x if index is None else self.x[index]
        z = x / (np.asarray(multiples, dtype=float) * self.median_distance)
        r = np.sqrt(5 * squared_distances(z))
        e = np.exp(-r)
        k = (1 + r + r * r / 3) * e
        if not slopes:
            return k, None, None
        return k, z, (5 / 3) * (1 + r) * e


class InputSpace:
    """The blocks a model reads, plus the additive kernel over all their axes."""

    def __init__(self, blocks):
        self.blocks = blocks
        self.axes = np.column_stack([block.x for block in blocks])
        self.axis_sd = np.concatenate([block.sd for block in blocks])
        self.d = self.axes.shape[1]
        self._additive = {}

    def additive(self, multiple):
        """Mean over axes of 1-D unit Materns with length multiple x axis SD (cached)."""
        if multiple not in self._additive:
            total = np.zeros((len(self.axes), len(self.axes)))
            for k in range(self.d):
                column = self.axes[:, k]
                total += matern52(np.abs(column[:, None] - column[None, :]), multiple * self.axis_sd[k])
            self._additive[multiple] = total / self.d
        return self._additive[multiple]


class Kernels:
    """Unit-scale kernel matrices over the pool, by family and shape.

    `Kernels(pcs)` as before. `Kernels(pool)` or `Kernels(pcs, raw)` also accepts the
    rank-normalized measurements. Optional input spaces are built on first use.
    """

    def __init__(self, pcs, raw=None):
        if hasattr(pcs, "pcs"):  # a voices.Pool
            raw = pcs.raw if raw is None else raw
            pcs = pcs.pcs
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
        self.pcs = pcs
        self.raw = None
        if raw is not None:
            raw = np.asarray(raw, dtype=float)
            if raw.ndim != 2 or raw.shape[0] != self.n or raw.shape[1] == 0:
                raise ValueError("raw must contain one row per voice and at least one measurement")
            self.raw = standardize(raw)
        self._distance = distance
        self._blocks, self._spaces = {}, {}

    def block(self, name):
        if name not in self._blocks:
            if name == "pc10":
                block = Block(self.pcs, linear=self.linear, distance=self._distance, matern=self.matern)
            elif self.raw is None:
                raise ValueError(f"inputs {name!r} need the raw measurements: use Kernels(pool)")
            elif name == "raw":
                block = Block(self.raw)
            else:  # rawpca<k>: top k principal components of the standardized measurements
                k = int(name[len("rawpca"):])
                if k > min(self.raw.shape[1], self.n - 1):
                    raise ValueError(f"{name} asks for more components than the raw matrix supports")
                u, singular, _ = np.linalg.svd(self.raw, full_matrices=False)
                block = Block(u[:, :k] * singular[:k])
            self._blocks[name] = block
        return self._blocks[name]

    def space(self, inputs):
        if not isinstance(inputs, str) or not INPUT_KINDS.fullmatch(inputs):
            raise ValueError(f"unknown inputs {inputs!r}")
        if inputs not in self._spaces:
            self._spaces[inputs] = InputSpace([self.block(name) for name in inputs.split("+")])
        return self._spaces[inputs]

    def shapes(self, family):
        """Kernel settings other than scale."""
        if family == "gp":
            return [dict(length=l, nugget=v) for l, v in product(self.lengths, NUGGETS)]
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
    if lapse != MODEL_LAPSE:
        log_p, log_q, slope_over_p, slope_over_q = _choice_terms(g, lapse)
        gradient = np.where(y > 0, slope_over_p, -slope_over_q)
        return np.where(y > 0, log_p, log_q).sum(), gradient, slope_over_p * slope_over_q
    # Preserve the pilot arithmetic for exact default parity.
    p_first = lapse / 2 + (1 - lapse) * ndtr(g)
    p_observed = np.where(y > 0, p_first, 1 - p_first)
    slope = (1 - lapse) * np.exp(-0.5 * g * g) / SQRT_2PI
    gradient = y * slope / p_observed
    fisher = slope * slope / (p_first * (1 - p_first))
    return np.log(p_observed).sum(), gradient, fisher


def _choice_terms(g, lapse):
    """Log probabilities and unsigned slope ratios for the two outcomes."""
    if lapse == 0:
        log_p, log_q = log_ndtr(g), log_ndtr(-g)
        log_slope = -0.5 * g * g - LOG_SQRT_2PI
        return log_p, log_q, np.exp(log_slope - log_p), np.exp(log_slope - log_q)
    p = lapse / 2 + (1 - lapse) * ndtr(g)
    q = 1 - p if lapse == MODEL_LAPSE else lapse / 2 + (1 - lapse) * ndtr(-g)
    slope = (1 - lapse) * np.exp(-0.5 * g * g) / SQRT_2PI
    return np.log(p), np.log(q), slope / p, slope / q


def curvature_terms(g, y, lapse):
    """Observed curvature -d2 log p / dg2, and d log(Fisher) / dg, for the evidence gradient."""
    _, _, slope_over_p, slope_over_q = _choice_terms(g, lapse)
    gradient = np.where(y > 0, slope_over_p, -slope_over_q)
    return gradient * (g + gradient), -2 * g - slope_over_p + slope_over_q


def laplace(Kg, y, warm=None, lapse=MODEL_LAPSE, *, fast=False):
    """Fit the mode and compute evidence with Fisher information at that mode.

    Optional models take damped Newton steps with a positive curvature floor.
    The pilot uses its original Fisher scoring steps.
    """
    T = len(y)
    a = np.zeros(T)
    if warm is not None:
        a[:len(warm)] = warm  # new pairs start with no pull on the fit
    g = Kg @ a
    objective = -np.inf
    if fast:
        objective = -0.5 * a @ g + likelihood_terms(g, y, lapse)[0]
        cold = -T * np.log(2)
        if objective < cold:
            a.fill(0)
            g.fill(0)
            objective = cold
    eye = np.eye(T)
    for _ in range(40):
        _, gradient, fisher = likelihood_terms(g, y, lapse)
        if fast:
            fisher = np.maximum(gradient * (g + gradient), 0.05 * fisher)
        root = np.sqrt(fisher)
        L = cholesky(eye + root[:, None] * Kg * root[None, :], lower=True, check_finite=not fast)
        b = fisher * g + gradient
        a_new = b - root * cho_solve((L, True), root * (Kg @ b), check_finite=not fast)
        step = 1.0
        while True:  # halve the step until the objective does not fall
            a_try = a + step * (a_new - a)
            g_try = Kg @ a_try
            value = -0.5 * a_try @ g_try + likelihood_terms(g_try, y, lapse)[0]
            if value >= objective - 1e-10 or step < 1e-3:
                break
            step /= 2
        if fast and value < objective - 1e-10:
            break
        change = np.max(np.abs(g_try - g))
        a, g, objective = a_try, g_try, value
        if change < 1e-6:
            break
    log_p, gradient, fisher = likelihood_terms(g, y, lapse)
    root = np.sqrt(fisher)
    L = cholesky(eye + root[:, None] * Kg * root[None, :], lower=True, check_finite=not fast)
    evidence = -0.5 * a @ g + log_p - np.log(np.diag(L)).sum()
    return a, gradient, root, L, evidence


class Posterior:
    """Laplace posterior over all voices. KA = cov(f, compared differences)."""

    def __init__(self, K, KA, first, second, y, warm=None, lapse=MODEL_LAPSE, *, fast=False):
        self.K, self.KA = K, KA
        self.first, self.second = first, second
        self.lapse = lapse
        if len(y) == 0:
            self.mean = np.zeros(len(K))
            self.v = np.zeros((0, len(K)))
            self.a = np.zeros(0)
            self.root = np.zeros(0)
            self.L = np.zeros((0, 0))
            self.evidence = 0.0
            return
        Kg = KA[first] - KA[second]
        self.a, gradient, self.root, self.L, self.evidence = laplace(Kg, y, warm, lapse, fast=fast)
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
        p = self.lapse / 2 + (1 - self.lapse) * ndtr(m / np.sqrt(1 + var))
        if self.lapse < np.finfo(float).eps:
            p = np.clip(p, *PROBABILITY_LIMITS)
        return p

    def sample(self, rng, prior_root):
        """One posterior draw over all voices (Matheron's rule)."""
        f0 = prior_root @ rng.normal(size=len(self.K))
        if len(self.a) == 0:
            return f0
        z = rng.normal(size=len(self.a))
        rhs = self.root * (f0[self.first] - f0[self.second]) + z
        correction = self.KA @ (self.root * cho_solve((self.L, True), rhs))
        return self.mean + f0 - correction


class MixturePosterior:
    """Evidence-weighted mixture of Laplace posteriors (Bayesian model averaging).

    Same interface as Posterior. Mean and covariance are moment-matched (within plus
    between components); choice probabilities and draws are exact for the mixture.
    Cost: every member is updated each trial, so updates cost k times one posterior,
    and covariance() costs k times as much (k <= bma_max).
    """

    def __init__(self, parts, weights):
        self.parts = parts
        self.weights = np.asarray(weights, dtype=float)
        self.mean = sum(w * p.mean for w, p in zip(self.weights, parts))

    def covariance(self):
        out = np.zeros((len(self.mean), len(self.mean)))
        for w, p in zip(self.weights, self.parts):
            out += w * p.covariance()
            shift = p.mean - self.mean
            out += w * np.outer(shift, shift)
        return out

    def pair_variance(self, first, second):
        m = self.mean[first] - self.mean[second]
        out = 0.0
        for w, p in zip(self.weights, self.parts):
            shift = p.mean[first] - p.mean[second] - m
            out = out + w * (p.pair_variance(first, second) + shift * shift)
        return np.maximum(out, 1e-12)

    def choice_probability(self, first, second):
        probability = sum(w * p.choice_probability(first, second) for w, p in zip(self.weights, self.parts))
        return np.clip(probability, *PROBABILITY_LIMITS)

    def sample(self, rng, prior_root):
        """Pick a member by weight, then draw from it. prior_root: one root per member."""
        member = rng.choice(len(self.parts), p=self.weights)
        return self.parts[member].sample(rng, prior_root[member])


class _Member:
    """One kernel setting with its full prior covariance and current posterior."""

    def __init__(self, hyper, K):
        self.hyper, self.K = hyper, K
        self.lapse = hyper["lapse"]
        self.KA = None
        self.posterior = None
        self._root = None

    def prior_root(self):
        if self._root is None:
            jitter = 1e-8 * np.mean(np.diag(self.K))
            self._root = cholesky(self.K + jitter * np.eye(len(self.K)), lower=True)
        return self._root


class _Roots:
    """Lazy list of prior Cholesky factors, one per mixture member."""

    def __init__(self, members):
        self.members = members

    def __getitem__(self, i):
        return self.members[i].prior_root()


class _Data:
    """The comparisons of one refit, in terms of the compared voices only."""

    def __init__(self, f, s, y):
        self.y = y
        self.index = np.unique(np.concatenate([f, s]))
        self.pf = np.searchsorted(self.index, f)
        self.ps = np.searchsorted(self.index, s)
        T, m = len(y), len(self.index)
        rows = np.repeat(np.arange(T), 2)
        cols = np.column_stack([self.pf, self.ps]).ravel()
        values = np.tile([1.0, -1.0], T)
        self.P = sparse.csr_matrix((values, (rows, cols)), shape=(T, m))  # differences
        self.PT = self.P.T.tocsr()

    def sandwich(self, U):
        """P U P^T: covariance of the compared differences."""
        UA = U[:, self.pf] - U[:, self.ps]
        return UA[self.pf] - UA[self.ps]

    def back(self, a):
        return self.PT @ a

    def back_matrix(self, R):
        """P^T R P for symmetric R."""
        left = self.PT @ R            # m x T
        return np.asarray(self.PT @ left.T).T


def _key(hyper):
    return tuple(sorted(hyper.items()))


def _softmax(values):
    values = np.asarray(values, dtype=float)
    w = np.exp(values - values.max())
    return w / w.sum()


def _lbfgs_box(fun, x, lower, upper, iterations, start):
    """Minimize fun(x) -> (value, gradient) within a box, by projected L-BFGS with backtracking.

    Small and deterministic so it ports to JS line by line. Returns (x, value).
    """
    f, g = start
    S, Y = [], []
    for _ in range(iterations):
        if np.max(np.abs(x - np.clip(x - g, lower, upper))) < 1e-3:
            break
        q = g.copy()
        history = []
        for s, yv in reversed(list(zip(S, Y))):
            rho = 1 / (yv @ s)
            alpha = rho * (s @ q)
            q -= alpha * yv
            history.append((rho, alpha))
        if S:
            q *= (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1])
        for (s, yv), (rho, alpha) in zip(zip(S, Y), reversed(history)):
            q += s * (alpha - rho * (yv @ q))
        d = -q
        blocked = ((x <= lower) & (d < 0)) | ((x >= upper) & (d > 0))
        d[blocked] = 0
        if g @ d >= 0:  # not a descent direction: restart from steepest descent
            S, Y = [], []
            d = -g.copy()
            d[((x <= lower) & (d < 0)) | ((x >= upper) & (d > 0))] = 0
        biggest = np.max(np.abs(d))
        if biggest > 1.5:
            d *= 1.5 / biggest
        step = 1.0
        for _ in range(10):
            x_new = np.clip(x + step * d, lower, upper)
            f_new, g_new = fun(x_new)
            if f_new <= f + 1e-4 * (g @ (x_new - x)):
                break
            step /= 2
        else:
            break
        s, yv = x_new - x, g_new - g
        if s @ yv > 1e-10:
            S.append(s)
            Y.append(yv)
            S, Y = S[-6:], Y[-6:]
        improvement = f - f_new
        x, f, g = x_new, f_new, g_new
        if improvement < 1e-4:
            break
    return x, f


class Model:
    """A kernel family plus data; refits hyperparameters by evidence as data grows."""

    REFIT_AT = {10, 20, 30, 45, 60, 80, 100, 130, 160, 200, 250, 300, 350, 400}

    def __init__(self, kernels, family, *, ard=False, learn_mix=False, lapse=MODEL_LAPSE,
                 average="argmax", inputs="pc10", additive=False, bma_max=4, bma_min=0.01,
                 ard_prior_sd=1.0, mix_prior_sd=1.0, scale_prior_sd=1.0, fit_iterations=12,
                 lapses=LAPSES):
        self.kernels, self.family = kernels, family
        self.first, self.second, self.y = [], [], []
        if average not in ("argmax", "bma"):
            raise ValueError(f"average must be 'argmax' or 'bma', not {average!r}")
        if isinstance(lapse, str):
            if lapse != "fit":
                raise ValueError(f"lapse must be a number or 'fit', not {lapse!r}")
        elif not 0 <= lapse <= 1:
            raise ValueError(f"lapse {lapse} outside [0, 1]")
        if family != "gp" and (ard or learn_mix or additive or inputs != "pc10"):
            raise ValueError("ard, learn_mix, additive and inputs apply to the gp family only")
        self.options = dict(ard=bool(ard), learn_mix=bool(learn_mix), lapse=lapse, average=average,
                            inputs=inputs, additive=bool(additive), bma_max=int(bma_max),
                            bma_min=float(bma_min), ard_prior_sd=float(ard_prior_sd),
                            mix_prior_sd=float(mix_prior_sd), scale_prior_sd=float(scale_prior_sd),
                            fit_iterations=int(fit_iterations), lapses=tuple(lapses))
        if not all(np.isfinite(sd) and sd > 0 for sd in (ard_prior_sd, mix_prior_sd, scale_prior_sd)):
            raise ValueError("prior standard deviations must be finite and positive")
        if self.options["fit_iterations"] < 1 or self.options["bma_max"] < 1 or not 0 <= bma_min < 1:
            raise ValueError("fit_iterations and bma_max must be positive and bma_min in [0, 1)")
        if lapse == "fit" and (not self.options["lapses"]
                               or not all(0 <= value <= 1 for value in self.options["lapses"])):
            raise ValueError("lapses must supply at least one value in [0, 1]")
        self.legacy = (not ard and not learn_mix and not additive and inputs == "pc10"
                       and average == "argmax" and not isinstance(lapse, str) and lapse == MODEL_LAPSE)
        if self.legacy:
            self.set_hyper(kernels.default(family))
            self.posterior = Posterior(self.K, self.KA, *self.arrays())
        else:
            self._init_options()

    # ---- pilot model (verbatim) -------------------------------------------------

    def set_hyper(self, hyper):
        self.hyper = hyper
        self.K = self.kernels.full(self.family, **hyper)
        first, second, _ = self.arrays()
        self.KA = self.K[:, first] - self.K[:, second]
        self._prior_root = None

    def prior_root(self):
        if not self.legacy:
            if self.options["average"] == "bma":
                return _Roots(self.members)
            return self.members[0].prior_root()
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
        refit = len(y) in self.REFIT_AT
        if not self.legacy:
            self._add_options(first, second, f, s, y, refit)
            return
        if refit:
            self.refit(f, s, y)
            warm = None
        else:
            self.KA = np.column_stack([self.KA, self.K[:, first] - self.K[:, second]])
            warm = self.posterior.a
        self.posterior = Posterior(self.K, self.KA, f, s, y, warm=warm)

    def refit(self, f, s, y):
        if not self.legacy:
            self._refit_options(f, s, y)
            return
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

    # ---- optional features ------------------------------------------------------

    def _init_options(self):
        o = self.options
        self.space = self.kernels.space(o["inputs"]) if self.family == "gp" else None
        self.continuous = o["ard"] or o["learn_mix"]
        self._lapse_now = MODEL_LAPSE if o["lapse"] == "fit" else float(o["lapse"])
        if o["lapse"] == "fit" and self._lapse_now not in o["lapses"]:
            self._lapse_now = float(o["lapses"][0])
        self._previous = None   # continuous optimum of the last refit (warm start)
        self._isotropic = self.kernels.default(self.family)
        hyper = {**self.kernels.default(self.family), "lapse": self._lapse_now}
        if self.family == "gp":
            hyper.update(self._extras_start())
            if o["ard"]:
                hyper["lengths"] = (hyper["length"],) * self.space.d
        self.members = []
        self._set_members([hyper], *self.arrays())

    def _two_blocks(self):
        return self.family == "gp" and len(self.space.blocks) == 2

    def _extras_start(self):
        """Grid-stage start values of the settings beyond the pilot grid."""
        extras = {"lapse": self._lapse_now}
        if self.family == "gp":
            extras["linear"] = LINEAR_SHARE
            if self.options["additive"]:
                extras.update(additive=ADDITIVE_SHARES[0], additive_length=1.0)
            if self._two_blocks():
                extras["split"] = 0.5
        return extras

    def _extra_axes(self):
        axes = []
        if self.family == "gp" and self.options["additive"]:
            axes.append([{"additive": a, "additive_length": l}
                         for a in ADDITIVE_SHARES for l in ADDITIVE_LENGTHS])
        if self._two_blocks() and self.options["learn_mix"]:
            axes.append([{"split": r} for r in SPLITS])
        if self.options["lapse"] == "fit":
            axes.append([{"lapse": float(v)} for v in self.options["lapses"]])
        return axes

    def _unit(self, hyper, index=None, parts=False):
        """Unit-scale kernel for `hyper` on voices `index` (None = all voices).

        With parts=True also returns the pieces the evidence gradient needs.
        """
        if self.family != "gp":
            if index is None:
                return self.kernels.full(self.family, 1.0)
            return self.kernels.columns(self.family, {}, index)[index]
        take = (lambda M: M) if index is None else (lambda M: M[np.ix_(index, index)])
        blocks = self.space.blocks
        split = hyper.get("split", 1.0)
        block_weights = [split, 1 - split] if len(blocks) == 2 else [1.0]
        materns, linears, slopes = [], [], []
        offset = 0
        for block in blocks:
            if "lengths" in hyper:
                k, z, c = block.ard(hyper["lengths"][offset:offset + block.d], index, slopes=parts)
                slopes.append((z, c))
            else:
                k = take(block.iso(hyper["length"]))
            offset += block.d
            materns.append(k)
            linears.append(take(block.linear))
        matern = sum(w * k for w, k in zip(block_weights, materns))
        linear = sum(w * k for w, k in zip(block_weights, linears))
        w_nugget, w_linear = hyper["nugget"], hyper["linear"]
        w_additive = hyper.get("additive", 0.0)
        w_matern = 1 - w_nugget - w_linear - w_additive
        unit = w_matern * matern + w_linear * linear
        additive = None
        if self.options["additive"]:
            additive = take(self.space.additive(hyper["additive_length"]))
            unit = unit + w_additive * additive
        unit[np.diag_indices(len(unit))] += w_nugget
        if not parts:
            return unit
        return unit, dict(matern=matern, linear=linear, additive=additive, materns=materns,
                          linears=linears, slopes=slopes, block_weights=block_weights,
                          w_matern=w_matern, w_linear=w_linear)

    def _full(self, hyper):
        return hyper["scale"] ** 2 * self._unit(hyper)

    def _add_options(self, first, second, f, s, y, refit):
        if refit:
            self.refit(f, s, y)
            return
        for member in self.members:
            member.KA = np.column_stack([member.KA, member.K[:, first] - member.K[:, second]])
            member.posterior = Posterior(member.K, member.KA, f, s, y,
                                         warm=member.posterior.a, lapse=member.lapse, fast=True)
        self._publish()

    def _set_members(self, hypers, f, s, y, modes=None):
        previous = {_key(m.hyper): m for m in self.members}
        members = []
        for hyper in hypers:
            key = _key(hyper)
            member = previous.get(key) or _Member(hyper, self._full(hyper))
            member.KA = member.K[:, f] - member.K[:, s]
            # Start at the mode that scored this setting during the search.
            warm = None if modes is None else modes[key]
            member.posterior = Posterior(member.K, member.KA, f, s, y,
                                         warm=warm, lapse=member.lapse, fast=True)
            members.append(member)
        self.members = members
        self._publish()

    def _publish(self):
        """Expose the posterior and hyperparameters; mixture weights follow current evidence."""
        if self.options["average"] == "argmax":
            self.posterior = self.members[0].posterior
            self.hyper = dict(self.members[0].hyper)
            return
        weights = _softmax([m.posterior.evidence for m in self.members])
        self.posterior = MixturePosterior([m.posterior for m in self.members], weights)
        best = int(np.argmax(weights))
        self.hyper = {**self.members[best].hyper,
                      "bma": [{"weight": float(w), **m.hyper} for w, m in zip(weights, self.members)]}

    def _refit_options(self, f, s, y):
        data = _Data(f, s, y)
        evaluated, modes = {}, {}
        warm, warm_scale = None, 1.0

        def evaluate(hyper):
            nonlocal warm, warm_scale
            key = _key(hyper)
            if key not in evaluated:
                scale = hyper["scale"]
                Kg = scale ** 2 * data.sandwich(self._unit(hyper, data.index))
                start = None if warm is None else warm * (warm_scale / scale) ** 2
                warm, *_, evidence = laplace(Kg, data.y, start, hyper["lapse"], fast=True)
                evaluated[key] = (evidence, hyper)
                modes[key] = warm
                warm_scale = scale
            return evaluated[key]

        def best_on_axis(base, changes):
            return max((evaluate({**base, **change}) for change in changes),
                       key=lambda item: item[0])[1]

        averaging = self.options["average"] == "bma"
        start = self._extras_start()
        if self.continuous:
            # Warm-start the isotropic profile from the last refit and vary one axis at a time.
            choice = {**self._isotropic, **start}
            choice = best_on_axis(choice, [{"scale": s} for s in SCALES])
            choice = best_on_axis(choice, [{"length": length} for length in self.kernels.lengths])
            choice = best_on_axis(choice, [{"nugget": nugget} for nugget in NUGGETS])
            self._isotropic = {name: choice[name] for name in ("scale", "length", "nugget")}
        else:
            grid = [dict(shape, scale=scale) for shape in self.kernels.shapes(self.family)
                    for scale in SCALES]
            choice = best_on_axis(start, grid)
        for changes in self._extra_axes():
            choice = best_on_axis(choice, changes)

        if self.continuous:
            choice = self._fit_continuous(data, choice, modes[_key(choice)])
            # Preserve fitted ARD lengths and shares in every mixture component.
            evaluated.clear()
            evaluate(choice)
            if self.options["lapse"] == "fit":
                choice = best_on_axis(choice, [{"lapse": float(v)} for v in self.options["lapses"]])
            if averaging:
                for ratio in (0.7, 1.4):
                    scale = float(np.clip(choice["scale"] * ratio, SCALES[0], SCALES[-1]))
                    evaluate({**choice, "scale": scale})
                    if "lengths" in choice:
                        evaluate({**choice, "lengths": tuple(length * ratio for length in choice["lengths"])})
        elif any(choice[name] != value for name, value in start.items()):
            # Once an extra changes, check the pilot grid at that setting too.
            choice = best_on_axis(choice, grid)
        if averaging:
            candidates = list(evaluated.values())
            weights = _softmax([evidence for evidence, _ in candidates])
            order = np.argsort(-weights, kind="stable")
            keep = [i for i in order[:self.options["bma_max"]] if weights[i] > self.options["bma_min"]]
            chosen = [candidates[i][1] for i in (keep or order[:1])]
        else:
            chosen = [choice]
        self._lapse_now = chosen[0]["lapse"]
        self._set_members(chosen, f, s, y, modes)

    # ---- continuous stage --------------------------------------------------------

    def _share_names(self):
        names = ["matern", "linear", "nugget"]
        if self.options["additive"]:
            names.append("additive")
        return names

    def _to_theta(self, hyper):
        theta = [np.log(hyper["scale"])] if self.options["learn_mix"] else []
        if self.options["ard"]:
            theta.extend(np.log(hyper.get("lengths") or [hyper["length"]] * self.space.d))
        if self.options["learn_mix"]:
            additive = hyper.get("additive", 0.0)
            shares = dict(linear=hyper["linear"], nugget=hyper["nugget"], additive=additive,
                          matern=1 - hyper["linear"] - hyper["nugget"] - additive)
            theta.extend(np.log([shares[name] for name in self._share_names()]))
            if self._two_blocks():
                theta.append(np.log(hyper["split"] / (1 - hyper["split"])))
        return np.array(theta, dtype=float)

    def _from_theta(self, theta, base):
        hyper = dict(base)
        at = 0
        if self.options["learn_mix"]:
            hyper["scale"] = float(np.exp(theta[0]))
            at = 1
        if self.options["ard"]:
            hyper["lengths"] = tuple(map(float, np.exp(theta[at:at + self.space.d])))
            at += self.space.d
        if self.options["learn_mix"]:
            names = self._share_names()
            shares = _softmax(theta[at:at + len(names)])
            at += len(names)
            for name, share in zip(names, shares):
                if name != "matern":
                    hyper[name] = float(share)
            if self._two_blocks():
                hyper["split"] = float(1 / (1 + np.exp(-theta[at])))
        return hyper

    def _prior(self, center):
        """Prior SDs and box bounds per element of theta."""
        sd, bound = [], []
        if self.options["learn_mix"]:
            sd.append(self.options["scale_prior_sd"])
            bound.append(0.0)
        if self.options["ard"]:
            sd += [self.options["ard_prior_sd"]] * self.space.d
            bound += [LENGTH_BOUND] * self.space.d
        if self.options["learn_mix"]:
            extra = len(self._share_names()) + (1 if self._two_blocks() else 0)
            sd += [self.options["mix_prior_sd"]] * extra
            bound += [SHARE_BOUND] * extra
        sd, bound = np.array(sd), np.array(bound)
        lower, upper = center - bound, center + bound
        if self.options["learn_mix"]:
            lower[0], upper[0] = np.log([SCALES[0], SCALES[-1]])
        return sd, lower, upper

    def _evidence_gradient(self, theta, data, base, state):
        """Laplace evidence and its exact gradient in theta (R&W Algorithm 5.1, Fisher variant).

        E = -a'g/2 + log p(y|g) - log|B|/2 with B = I + W^1/2 Kg W^1/2 and W the Fisher
        information at the mode. dE = explicit + implicit, where the implicit term goes
        through the mode g(theta): it needs the observed curvature H (not W) because g is
        the true mode of log p(y|g) - g'Kg^-1 g/2. Everything is mapped back to the
        compared voices (m x m) with the difference operator P, so each kernel
        derivative is an m x m matrix and ARD gradients cost O(m^2 d).
        """
        hyper = self._from_theta(theta, base)
        unit, parts = self._unit(hyper, data.index, parts=True)
        scale2 = hyper["scale"] ** 2
        Kg = scale2 * data.sandwich(unit)
        lapse = hyper["lapse"]
        a, _, root, L, evidence = laplace(Kg, data.y, state.get("a"), lapse, fast=True)
        state["a"] = a
        T = len(data.y)
        B_inverse, info = dpotri(L, lower=True)
        if info != 0:
            raise np.linalg.LinAlgError("failed to invert the Fisher factor")
        B_inverse += np.tril(B_inverse, -1).T
        R = root[:, None] * B_inverse * root[None, :]
        curvature, log_fisher_slope = curvature_terms(Kg @ a, data.y, lapse)
        # d evidence / d g at the mode: only the log-determinant term depends on g there.
        s2 = -0.5 * (1 - np.diag(B_inverse)) * log_fisher_slope
        u = np.linalg.solve(np.eye(T) + curvature[:, None] * Kg, s2)
        alpha, beta = data.back(a), data.back(u)
        G = 0.5 * (np.outer(alpha, alpha) - data.back_matrix(R))
        G += 0.5 * (np.outer(alpha, beta) + np.outer(beta, alpha))
        # dE/dtheta = sum_ij G_ij dK_ij/dtheta, K = scale^2 * unit on the compared voices.
        on_unit = np.vdot(G, unit)
        gradient = [2 * scale2 * on_unit] if self.options["learn_mix"] else []
        if self.options["ard"]:
            for weight, (z, c) in zip(parts["block_weights"], parts["slopes"]):
                Hb = (scale2 * parts["w_matern"] * weight) * (G * c)
                rows = Hb.sum(axis=1)
                gradient.extend(2 * (rows @ (z * z) - (z * (Hb @ z)).sum(axis=0)))
        if self.options["learn_mix"]:
            pieces = dict(matern=parts["matern"], linear=parts["linear"], additive=parts["additive"])
            for name in self._share_names():
                share = (1 - hyper["linear"] - hyper["nugget"] - hyper.get("additive", 0.0)
                         if name == "matern" else hyper[name])
                on_piece = np.trace(G) if name == "nugget" else np.vdot(G, pieces[name])
                gradient.append(scale2 * share * (on_piece - on_unit))
            if self._two_blocks():
                rho = hyper["split"]
                diff = (parts["w_matern"] * (parts["materns"][0] - parts["materns"][1])
                        + parts["w_linear"] * (parts["linears"][0] - parts["linears"][1]))
                gradient.append(scale2 * rho * (1 - rho) * np.vdot(G, diff))
        return evidence, np.array(gradient)

    def _fit_continuous(self, data, grid_best, warm):
        """MAP of evidence + weak prior around the profiled isotropic setting."""
        base = dict(grid_best)
        center = self._to_theta(base)
        sd, lower, upper = self._prior(center)
        state = {"a": warm}

        def objective(theta):
            evidence, gradient = self._evidence_gradient(theta, data, base, state)
            z = (theta - center) / sd
            return -(evidence - 0.5 * z @ z), -(gradient - z / sd)

        x0, start = center, objective(center)
        if self._previous is not None:
            warm = np.clip(self._to_theta({**base, **self._previous}), lower, upper)
            trial = objective(warm)
            if trial[0] < start[0]:
                x0, start = warm, trial
        x, _ = _lbfgs_box(objective, x0, lower, upper, self.options["fit_iterations"], start)
        hyper = self._from_theta(x, base)
        self._previous = {k: hyper[k] for k in ("scale", "lengths", "linear", "nugget", "additive", "split")
                          if k in hyper}
        return hyper
