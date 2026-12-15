"""Gaussian-process preference model over a fixed pool of voices.

Every candidate model is this one engine with a different kernel, so they differ
only in what shapes of taste they can represent:

- item:   each voice scored on its own (Bradley-Terry with a prior); no features
- ideal:  linear plus per-axis quadratic terms (an ideal point on each axis)
- quad:   linear plus all quadratic and pairwise interaction terms
- gp:     Matern 5/2 over the components + linear trend + per-voice term

Likelihood: P(first chosen) = lapse/2 + (1 - lapse) * Phi(f_first - f_second).
Inference: Laplace approximation in the space of compared differences
(Rasmussen & Williams, Algorithm 3.1). Optional models use the observed
curvature for evidence and Fisher information for posterior predictions.

Speed: the grid search works on kernel columns for the compared voices only
(never full matrices), and the scale is a multiplier on a shared unit-scale
kernel. Posterior draws use Matheron's rule, reusing one Cholesky factor of the
prior per kernel setting instead of factoring the posterior every trial.

Options
-------
`Model(kernels, family, **options)`. With every option at its default the model is
the pilot model, bit for bit (see
bench/tests/test_model.py). Each option is independent:

- ard=True        one Matern length per input axis, fitted by evidence (gp only).
- learn_mix=True  linear, per-voice (nugget) and, if present, additive and PC/raw
                  shares fitted as continuous hyperparameters (gp only).
- lapse="fit"     lapse chosen from LAPSES by evidence at each refit; or a float.
- evidence=      "hessian" for optional models, "fisher" for the pilot, or
                  "ep" for expectation propagation at refits.
- average="bma"   mixture over the best settings by evidence plus log prior.
- inputs=         "pc10" (default), "raw", "pc10+raw", "rawpca<k>" (gp only), and the
                  speaker-embedding block "emb" (first EMB_COMPONENTS components of
                  Kernels(pool).emb) or "emb<k>" (first k), alone or as "pc10+emb",
                  "raw+emb", "pc10+raw+emb". Several blocks use equal block weights
                  unless learn_mix is on. learn_mix fits two blocks' weights as the
                  "split" logit; three blocks get hyper["blocks"], one weight per block
                  (summing to 1), fitted as softmax log-weights with the same prior and
                  bounds as the other shares and profiled on the grid at equal weights
                  and at each block weighted BLOCK_EMPHASIS times each other block.
- additive=True   adds a first-order additive Matern component (gp only).
- scales=        "single" (default), "multi" or "multi3" (gp only, not with ARD). Multi
                  splits the Matern part into components at the selected length L and at
                  L / scale_ratio (multi3 adds L / scale_ratio^2). hyper["fine"] (and
                  "fine2") is the fraction of the Matern part at each shorter length. The
                  grid profiles it over FINE_SHARES; learn_mix frees it as one more share
                  logit with the same prior as the others. See "Multi-scale" below.
- refit_lag=0    apply each refit winner at its refit count plus this many comparisons
                  (fixed lapse, argmax, and no ARD). See Model.add.

Tuning knobs (keyword only): bma_max, bma_min, ard_prior_sd, mix_prior_sd,
scale_prior_sd, fit_iterations, lapses, scale_ratio (default 3), fine_inputs.

Multi-scale. One smooth Matern averages a sharp or local like away. With scales="multi"
the evidence decides how much prior variance sits at a shorter length, so the model
can keep fine detail where the votes show it and stays smooth where they do not; no
taste shape is assumed. fine_inputs="all" (default) gives the short components the same
PC/raw block weights as the long one; fine_inputs="raw" puts them on the non-PC block
only, at full weight, independent of the split. At L = 0.35 x the median distance a
third of L is below the nearest-neighbour distance of this pool, so the short
component then acts much like the nugget; the data can still weigh it. In the raw block
(78 axes) the nearest neighbour sits at 0.55 x the median distance, against 0.38 in the
PCs, so short lengths there are nearly per-voice terms; the PC block keeps real
neighbourhoods. A 160-listener local run at 100 comparisons could not separate "all" and
"raw" on accuracy; "all" did better on the multi family, so it is the default.

With multi-scale on, the grid stage profiles length jointly with the first fine fraction
(9 evaluations instead of 3), since a short length alone otherwise wins before a
long-plus-short kernel is tried. Further fine fractions get their own grid axis. The
continuous stage cannot move the length, so after nugget, split and scale are profiled the
(length, fine) pair is profiled again at those settings, and the rest again if it moved,
up to PAIR_PROFILE_ROUNDS times; the stage always ends on a pair profile, so the pair
handed on is the best on its grid at the final settings. scale_ratio is limited to
(1, SCALE_RATIO_MAX].

How a refit works when any option is on (`Model._refit_options`):

1. Grid stage: search the pilot grid for discrete models, or profile it one
   coordinate at a time for continuous models. Each discrete BMA stratum sees
   the same pilot grid. Each fit uses only compared voices.
2. Continuous stage: maximize Laplace evidence plus a weak Gaussian prior in
   log space around the profiled grid setting. ARD frees log lengths and
   learn_mix frees log scale within the pilot scale limits, share logits and
   the split logit. Projected L-BFGS uses the analytic gradient and starts at
   whichever scores better between the previous fit and the grid setting.
   With EP, optimize using the Hessian gradient, then score the resulting
   candidates and the grid starting point using EP.
3. Choice: argmax keeps the fitted setting. BMA uses the discrete candidates
   or, after continuous fitting, a small grid around the fit. It keeps up to
   `bma_max` candidates with weight > `bma_min` (at least one) and reweights
   retained posteriors by exp(evidence + log prior) each trial.
   For EP, BMA weights use EP scores at refits and Hessian evidence on
   intervening trials. All predictions use the Laplace fit and Fisher factors.

The browser port needs Cholesky, triangular solves, stable normal tails for
zero lapse, and projected L-BFGS. The sparse difference
operator can use two index arrays. Raw PCA preprocessing can stay offline.
Additive kernels cache a variance-weighted sum of the axis kernels per length.
"""

import re
import warnings
from itertools import product
from numbers import Integral, Real

import numpy as np
from scipy import sparse
from scipy.linalg import LinAlgWarning, cho_solve, cholesky, solve, solve_triangular
from scipy.linalg.lapack import dpotri
from scipy.special import log_ndtr, ndtr

from .ep import fit_ep
from .voices import standardize

MODEL_LAPSE = 0.04
_DEFAULT_LAPSE = object()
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
SPLITS = (0.25, 0.5, 0.75)           # share of the acoustic components on the PCs
FINE_SHARES = (0.05, 0.2, 0.4)       # fraction of the Matern part at each shorter length
SCALE_KINDS = {"single": 0, "multi": 1, "multi3": 2}   # number of shorter components
FINE_NAMES = ("fine", "fine2")
PAIR_PROFILE_ROUNDS = 3   # multi-scale grid stage: re-profiles of (length, fine) after the rest
SCALE_RATIO_MAX = 100.0   # L / ratio^2 must stay a usable length (multi3 squares the ratio)
INPUT_KINDS = re.compile(r"^(pc10|raw|pc10\+raw|rawpca[1-9][0-9]*"
                         r"|(pc10\+)?(raw\+)?emb([1-9][0-9]*)?)$")
EMB_COMPONENTS = 10  # components of the embedding block named plain "emb"
BLOCK_EMPHASIS = 3.0  # grid stage, 3+ blocks: one block at this many times each other's weight
SHARE_BOUND = 4.0    # continuous stage: logits within +-4 of the grid optimum
LENGTH_BOUND = 3.0   # log lengths within +-3 (a factor of 20)
MIN_LAPSE = np.finfo(float).tiny
FALLBACK_PENALTY = 1e9   # refit candidates whose observed precision is not PD rank below all others

# Axis labels in voices.json for the LEVEL columns in clac_study_report.py.
LEVEL_LABELS = frozenset({
    "Loudness, mean", "Loudness, 20th percentile", "Loudness, median",
    "Loudness, 80th percentile", "Loudness, 20–80 range", "Loudness, rising slope",
    "Loudness, rising slope variation", "Loudness, falling slope",
    "Loudness, falling slope variation", "Equivalent sound level (dB)",
})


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
        self._additive = {}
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

    def additive(self, multiple):
        """Variance-weighted sum of 1-D unit Matérns, with lengths in axis SDs."""
        if multiple not in self._additive:
            weights = self.x.var(axis=0)
            weights = weights / weights.sum() if weights.any() else np.full(self.d, 1 / self.d)
            total = np.zeros((self.n, self.n))
            for column, sd, weight in zip(self.x.T, self.sd, weights):
                total += weight * matern52(np.abs(column[:, None] - column), multiple * sd)
            self._additive[multiple] = total
        return self._additive[multiple]


class InputSpace:
    """The blocks a model reads, plus the additive kernel over all their axes."""

    def __init__(self, blocks):
        self.blocks = blocks
        self.d = sum(block.d for block in blocks)


class Kernels:
    """Unit-scale kernel matrices over the pool, by family and shape.

    Raw kernels assume rank-normalized measurements. `Kernels(pool)` reads
    the axis labels from the pool. With an explicit array, use `raw_names`
    to identify its columns or supply already filtered measurements.

    Raw, PC-plus-raw, and raw PCA exclude loudness mean, 20th percentile,
    median, 80th percentile, 20–80 range, rising and falling slopes and
    their variations, and equivalent sound level. These are the ten LEVEL
    columns used to clean the explorer PCA.
    """

    def __init__(self, pcs, raw=None, *, raw_names=None, emb=None):
        if hasattr(pcs, "pcs"):  # a voices.Pool
            if raw is None or raw is pcs.raw:
                raw = pcs.raw
                if raw_names is None:
                    raw_names = pcs.raw_names or None
            if emb is None:
                emb = getattr(pcs, "emb", None)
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
            if raw_names is not None:
                if len(raw_names) != raw.shape[1]:
                    raise ValueError("raw_names must contain one label per raw measurement")
                raw = raw[:, [name not in LEVEL_LABELS for name in raw_names]]
                if raw.shape[1] == 0:
                    raise ValueError("raw must contain a measurement independent of absolute loudness")
            self.raw = standardize(raw)
        self.emb = None
        if emb is not None:
            emb = np.asarray(emb, dtype=float)
            if emb.ndim != 2 or emb.shape[0] != self.n or emb.shape[1] == 0:
                raise ValueError("emb must contain one row per voice and at least one component")
            self.emb = emb
        self._distance = distance
        self._blocks, self._spaces = {}, {}

    def block(self, name):
        if name not in self._blocks:
            if name == "pc10":
                block = Block(self.pcs, linear=self.linear, distance=self._distance, matern=self.matern)
            elif name.startswith("emb"):
                # Leading speaker-embedding components, standardized like the measurements.
                if self.emb is None:
                    raise ValueError(f"inputs {name!r} need an embedding block: use "
                                     "Kernels(load_pool(..., embedding=...))")
                k = int(name[len("emb"):] or EMB_COMPONENTS)
                if k > self.emb.shape[1]:
                    raise ValueError(f"{name} asks for {k} components; the pool has {self.emb.shape[1]}")
                block = Block(standardize(self.emb[:, :k]))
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
    """Observed curvature and its derivative, and the derivative of log Fisher."""
    _, _, slope_over_p, slope_over_q = _choice_terms(g, lapse)
    gradient = np.where(y > 0, slope_over_p, -slope_over_q)
    curvature = gradient * (g + gradient)
    slope = gradient - curvature * (g + 2 * gradient)
    return curvature, slope, -2 * g - slope_over_p + slope_over_q


def _fit_mode(Kg, y, warm, lapse, fast):
    """Maximize the log posterior with a positive curvature floor for optional models."""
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
    for _ in range(80 if fast else 40):
        _, gradient, fisher = likelihood_terms(g, y, lapse)
        if fast:
            if np.max(np.abs(Kg @ gradient - g), initial=0) < 1e-8:
                break
            fisher = np.maximum(gradient * (g + gradient), 0.05 * fisher)
        root = np.sqrt(fisher)
        L = cholesky(eye + root[:, None] * Kg * root[None, :], lower=True)
        b = fisher * g + gradient
        a_new = b - root * cho_solve((L, True), root * (Kg @ b))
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
        if not fast and change < 1e-6:
            break
    log_p, gradient, fisher = likelihood_terms(g, y, lapse)
    return a, g, log_p, gradient, fisher


def _fisher_factor(Kg, fisher):
    root = np.sqrt(fisher)
    return root, cholesky(np.eye(len(Kg)) + root[:, None] * Kg * root[None, :], lower=True)


def _positive_inverse(L):
    inverse, info = dpotri(L, lower=True)
    if info != 0 or not np.isfinite(inverse).all():
        raise np.linalg.LinAlgError("failed to invert the Cholesky factor")
    return inverse + np.tril(inverse, -1).T


class _ObservedFactor:
    """Factor the signed curvature determinant, allowing a singular Kg.

    With S = sqrt(abs(H)), the symmetric matrix J + S Kg S has sign matrix
    J = sign(H) (zero counts as positive). Its positive block is PD. The
    whitened mode precision is PD exactly when the Schur complement of that
    block is negative definite. Cholesky of the negated Schur complement
    checks this and gives log det(I + Kg H) from both factors.
    """

    def __init__(self, Kg, curvature):
        self.root = np.sqrt(np.abs(curvature))
        self.negative = np.flatnonzero(curvature < 0)
        signed = self.root[:, None] * Kg * self.root[None, :]
        if not len(self.negative):
            self.L = cholesky(np.eye(len(Kg)) + signed, lower=True)
            self.half_logdet = np.log(np.diag(self.L)).sum()
            return
        neg = self.negative
        pos = self.positive = np.flatnonzero(curvature >= 0)
        self.L = cholesky(np.eye(len(pos)) + signed[np.ix_(pos, pos)], lower=True)
        self.cross = solve_triangular(self.L, signed[np.ix_(pos, neg)], lower=True)
        schur = np.eye(len(neg)) - signed[np.ix_(neg, neg)] + self.cross.T @ self.cross
        self.C = cholesky(schur, lower=True)
        self.half_logdet = np.log(np.diag(self.L)).sum() + np.log(np.diag(self.C)).sum()

    def precision_update(self):
        """Return (I + H Kg)^-1 H, a symmetric matrix even for signed H."""
        if not len(self.negative):
            return self.root[:, None] * _positive_inverse(self.L) * self.root[None, :]
        pos, neg = self.positive, self.negative
        forward = np.zeros((len(pos), len(self.root)))
        forward[:, pos] = solve_triangular(self.L, np.diag(self.root[pos]), lower=True)
        backward = -self.cross.T @ forward
        backward[np.arange(len(neg)), neg] = self.root[neg]
        backward = solve_triangular(self.C, backward, lower=True)
        return forward.T @ forward - backward.T @ backward


def _evidence_at_mode(Kg, fit, evidence, on_fallback=None, fisher_factor=None):
    a, g, log_p, gradient, fisher = fit
    mode_value = -0.5 * a @ g + log_p
    if evidence == "hessian":
        try:
            observed = _ObservedFactor(Kg, gradient * (g + gradient))
        except np.linalg.LinAlgError:
            if on_fallback is not None:
                on_fallback()
        else:
            return mode_value - observed.half_logdet, observed
    _, L = _fisher_factor(Kg, fisher) if fisher_factor is None else fisher_factor
    return mode_value - np.log(np.diag(L)).sum(), None


def laplace(Kg, y, warm=None, lapse=MODEL_LAPSE, *, fast=False, evidence="fisher", on_fallback=None):
    """Return the fitted mode, Fisher factors for prediction, and selected evidence.

    The default matches the pilot. Pass evidence="hessian" for the observed curvature.
    """
    if evidence not in ("hessian", "fisher"):
        raise ValueError(f"unknown evidence {evidence!r}")
    fit = _fit_mode(Kg, y, warm, lapse, fast or evidence == "hessian")
    a, _, _, gradient, fisher = fit
    root, L = _fisher_factor(Kg, fisher)
    evidence, _ = _evidence_at_mode(Kg, fit, evidence, on_fallback, (root, L))
    return a, gradient, root, L, evidence


class Posterior:
    """Laplace posterior over all voices. KA = cov(f, compared differences)."""

    def __init__(self, K, KA, first, second, y, warm=None, lapse=MODEL_LAPSE, *, fast=False,
                 evidence="fisher", on_fallback=None):
        self.K, self.KA = K, KA
        self.first, self.second = first, second
        self.lapse = lapse
        self._covariance = None
        self._reuse_covariance = fast
        self._v = None
        if len(y) == 0:
            self.mean = np.zeros(len(K))
            self._v = np.zeros((0, len(K)))
            self.a = np.zeros(0)
            self.root = np.zeros(0)
            self.L = np.zeros((0, 0))
            self.evidence = 0.0
            return
        Kg = KA[first] - KA[second]
        self.a, gradient, self.root, self.L, self.evidence = laplace(
            Kg, y, warm, lapse, fast=fast, evidence=evidence, on_fallback=on_fallback)
        self.mean = KA @ gradient

    @property
    def v(self):
        # Sampling uses L and KA directly, so only covariance queries need v.
        if self._v is None:
            self._v = solve_triangular(self.L, self.root[:, None] * self.KA.T, lower=True)
        return self._v

    def covariance(self):
        if self._covariance is None:
            self._covariance = self.K - self.v.T @ self.v
            self._covariance.flags.writeable = False
        return self._covariance

    def pair_variance(self, first, second):
        if self._reuse_covariance and self._covariance is not None:
            return _pair_variance(self._covariance, first, second)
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
        return self._condition_draws(f0, rng.normal(size=len(self.a)))

    def _condition_draws(self, f0, noise):
        root = self.root if f0.ndim == 1 else self.root[:, None]
        mean = self.mean if f0.ndim == 1 else self.mean[:, None]
        rhs = root * (f0[self.first] - f0[self.second]) + noise
        correction = self.KA @ (root * cho_solve((self.L, True), rhs))
        return mean + f0 - correction

    def sample_many(self, rng, prior_root, count):
        """Joint draws as count x voices, with the choice lapse of each draw."""
        n = len(self.K)
        noise = rng.normal(size=(count, n + len(self.a))).T
        f0 = prior_root @ noise[:n]
        f = self._condition_draws(f0, noise[n:]) if len(self.a) else f0
        return f.T, np.full(count, self.lapse)


def _pair_variance(covariance, first, second):
    return np.maximum(covariance[first, first] + covariance[second, second]
                      - 2 * covariance[first, second], 1e-12)


class MixturePosterior:
    """Evidence-weighted mixture of Laplace posteriors (Bayesian model averaging).

    Same interface as Posterior. Mean and covariance are moment-matched (within plus
    between components); choice probabilities and draws are exact for the mixture.
    Each member conditions on the latest comparison. The full covariance
    is computed on demand once per update.
    """

    def __init__(self, parts, weights):
        self.parts = parts
        self.weights = np.asarray(weights, dtype=float)
        self.component_lapses = np.array([p.lapse for p in parts])
        self.lapse = float(self.weights @ self.component_lapses)
        self.mean = sum(w * p.mean for w, p in zip(self.weights, parts))
        self._covariance = None

    def covariance(self):
        if self._covariance is None:
            out = np.zeros((len(self.mean), len(self.mean)))
            for w, p in zip(self.weights, self.parts):
                out += w * p.covariance()
                shift = p.mean - self.mean
                out += w * np.outer(shift, shift)
            out.flags.writeable = False
            self._covariance = out
        return self._covariance

    def pair_variance(self, first, second):
        if self._covariance is not None:
            return _pair_variance(self._covariance, first, second)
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

    def sample_many(self, rng, prior_root, count):
        """Draw a member per row and retain its lapse for the choice likelihood."""
        members = rng.choice(len(self.parts), size=count, p=self.weights)
        draws = np.empty((count, len(self.mean)))
        for member in np.unique(members):
            rows = np.flatnonzero(members == member)
            draws[rows], _ = self.parts[member].sample_many(rng, prior_root[member], len(rows))
        return draws, self.component_lapses[members]


class _Member:
    """One kernel setting with its full prior covariance and current posterior."""

    def __init__(self, hyper, K):
        self.hyper, self.K = hyper, K
        self.lapse = hyper["lapse"]
        self.KA = None
        self.posterior = None
        self._root = None
        self.log_prior = 0.0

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


def _valid_lapse(value):
    return (isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
            and (value == 0 or MIN_LAPSE <= value <= 1))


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
    """Refit a kernel family by evidence as comparisons arrive.

    evidence_fallbacks counts evaluations that fell back to Hessian after EP
    failed, or to Fisher when observed mode precision was not positive definite.
    """

    REFIT_AT = {10, 20, 30, 45, 60, 80, 100, 130, 160, 200, 250, 300, 350, 400}

    def __init__(self, kernels, family, *, ard=False, learn_mix=False, lapse=_DEFAULT_LAPSE,
                 average="argmax", inputs="pc10", additive=False, bma_max=4, bma_min=0.01,
                 ard_prior_sd=1.0, mix_prior_sd=1.0, scale_prior_sd=1.0, fit_iterations=12,
                 lapses=LAPSES, evidence=None, refit_lag=0, scales="single", scale_ratio=3.0,
                 fine_inputs="all"):
        self.kernels, self.family = kernels, family
        self.first, self.second, self.y = [], [], []
        default_lapse = lapse is _DEFAULT_LAPSE
        if default_lapse:
            lapse = MODEL_LAPSE
        if average not in ("argmax", "bma"):
            raise ValueError(f"average must be 'argmax' or 'bma', not {average!r}")
        if isinstance(lapse, str):
            if lapse != "fit":
                raise ValueError(f"lapse must be a number or 'fit', not {lapse!r}")
        elif not _valid_lapse(lapse):
            raise ValueError(f"invalid lapse {lapse!r}: expected zero or a normal probability")
        if evidence not in (None, "hessian", "fisher", "ep"):
            raise ValueError(f"evidence must be 'hessian', 'fisher' or 'ep', got {evidence!r}")
        if family != "gp" and (ard or learn_mix or additive or inputs != "pc10"):
            raise ValueError("ard, learn_mix, additive and inputs apply to the gp family only")
        if isinstance(refit_lag, bool) or not isinstance(refit_lag, Integral) or refit_lag < 0:
            raise ValueError("refit_lag must be a nonnegative integer")
        if refit_lag and (average != "argmax" or ard or lapse == "fit"):
            raise ValueError("refit_lag requires argmax with a fixed lapse")
        if scales not in SCALE_KINDS:
            raise ValueError(f"scales must be one of {', '.join(SCALE_KINDS)}, not {scales!r}")
        if fine_inputs not in ("all", "raw"):
            raise ValueError(f"fine_inputs must be 'all' or 'raw', not {fine_inputs!r}")
        if (isinstance(scale_ratio, (bool, np.bool_)) or not isinstance(scale_ratio, Real)
                or not 1 < scale_ratio <= SCALE_RATIO_MAX):
            raise ValueError(f"scale_ratio must be a number above 1 and at most {SCALE_RATIO_MAX:g}")
        if scales != "single":
            if family != "gp" or ard:
                raise ValueError("multi-scale kernels apply to the gp family without ARD")
            if fine_inputs == "raw" and inputs == "pc10":
                raise ValueError("fine_inputs='raw' needs inputs with a non-PC block")
            if fine_inputs == "raw" and isinstance(inputs, str) and inputs.count("+") > 1:
                raise ValueError("fine_inputs='raw' supports at most two input blocks")
        self.fine_names = FINE_NAMES[:SCALE_KINDS[scales]]
        self.refit_lag = int(refit_lag)
        self.refit_applications = []
        self._pending_refits = []
        self.options = dict(ard=bool(ard), learn_mix=bool(learn_mix), lapse=lapse, average=average,
                            inputs=inputs, additive=bool(additive), bma_max=int(bma_max),
                            bma_min=float(bma_min), ard_prior_sd=float(ard_prior_sd),
                            mix_prior_sd=float(mix_prior_sd), scale_prior_sd=float(scale_prior_sd),
                            fit_iterations=int(fit_iterations), lapses=tuple(lapses), refit_lag=self.refit_lag,
                            scales=scales, scale_ratio=float(scale_ratio), fine_inputs=fine_inputs)
        if not all(np.isfinite(sd) and sd > 0 for sd in (ard_prior_sd, mix_prior_sd, scale_prior_sd)):
            raise ValueError("prior standard deviations must be finite and positive")
        if self.options["fit_iterations"] < 1 or self.options["bma_max"] < 1 or not 0 <= bma_min < 1:
            raise ValueError("fit_iterations and bma_max must be positive and bma_min in [0, 1)")
        if not self.options["lapses"] or not all(map(_valid_lapse, self.options["lapses"])):
            raise ValueError("lapses must supply at least one valid lapse")
        self.options["lapses"] = tuple(dict.fromkeys(self.options["lapses"]))
        self.legacy = (not ard and not learn_mix and not additive and inputs == "pc10"
                       and average == "argmax" and default_lapse and evidence is None
                       and not self.fine_names)
        self.evidence = evidence or ("fisher" if self.legacy else "hessian")
        self.options["evidence"] = self.evidence
        self.evidence_fallbacks = 0
        if self.legacy:
            self.set_hyper(kernels.default(family))
            self.posterior = Posterior(self.K, self.KA, *self.arrays())
        else:
            self._init_options()

    @property
    def lapse(self):
        return self.posterior.lapse

    def _count_evidence_fallback(self):
        self.evidence_fallbacks += 1

    # ---- pilot model ------------------------------------------------------------

    def set_hyper(self, hyper):
        shape = {name: value for name, value in hyper.items() if name != "lapse"}
        self.hyper = {**shape, "lapse": MODEL_LAPSE}
        self.K = self.kernels.full(self.family, **shape)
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
        count = len(y)
        refit = count in self.REFIT_AT
        if self.refit_lag:
            # Keep every winner in order, including when an older result is due
            # on the same vote as a new search. Scoring uses only the prefix.
            if refit:
                fallbacks = self.evidence_fallbacks
                if self.legacy:
                    hyper = self._select_pilot_hyper(f, s, y)
                else:
                    hyper = self._refit_options(f, s, y, select_only=True)
                self._pending_refits.append((count, hyper, self.evidence_fallbacks - fallbacks))
                self.evidence_fallbacks = fallbacks
            if self._pending_refits and count == self._pending_refits[0][0] + self.refit_lag:
                at, hyper, fallbacks = self._pending_refits.pop(0)
                self.evidence_fallbacks += fallbacks
                # Cold fit on all comparisons. A prefix's EP score is not
                # evidence for the enlarged data, so use Fisher for this fit.
                if self.legacy:
                    self.set_hyper(hyper)
                    self.posterior = Posterior(self.K, self.KA, f, s, y)
                else:
                    self._set_members([hyper], f, s, y, evidence="fisher")
                self._record_refit(at, count)
                return
            refit = False
        if not self.legacy:
            self._add_options(first, second, f, s, y, refit)
            return
        if refit:
            self.refit(f, s, y)
            return
        self.KA = np.column_stack([self.KA, self.K[:, first] - self.K[:, second]])
        self.posterior = Posterior(self.K, self.KA, f, s, y, warm=self.posterior.a)

    def refit(self, f, s, y):
        if not self.legacy:
            self._refit_options(f, s, y)
        else:
            hyper = self._select_pilot_hyper(f, s, y)
            if hyper != self.hyper:
                self.set_hyper(hyper)
            else:
                self.KA = self.K[:, f] - self.K[:, s]
            self.posterior = Posterior(self.K, self.KA, f, s, y)
        self._record_refit(len(y), len(y))

    def _record_refit(self, at, count):
        self.refit_applications.append(dict(refit_at=at, applied_at=count))

    def _select_pilot_hyper(self, f, s, y):
        compared = np.unique(np.concatenate([f, s]))
        position = np.searchsorted(compared, np.arange(self.kernels.n))
        best = None
        for shape in self.kernels.shapes(self.family):
            cols = self.kernels.columns(self.family, shape, compared)   # n x m, unit scale
            unit_KA = cols[:, position[f]] - cols[:, position[s]]
            unit_Kg = unit_KA[f] - unit_KA[s]
            for scale in SCALES:
                evidence = laplace(scale ** 2 * unit_Kg, y, evidence="fisher")[4]
                if best is None or evidence > best[0]:
                    best = (evidence, dict(scale=scale, **shape))
        return {**best[1], "lapse": MODEL_LAPSE}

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

    def _many_blocks(self):
        """Three or more input blocks: weights in hyper["blocks"] (two blocks use "split")."""
        return self.family == "gp" and len(self.space.blocks) > 2

    def _block_weights(self, hyper):
        count = len(self.space.blocks)
        if count == 2:
            split = hyper.get("split", 1.0)
            return [split, 1 - split]
        if count > 2:
            return list(hyper["blocks"])
        return [1.0]

    def _block_grid(self):
        """Grid-stage block weights for 3+ blocks: equal, then each block emphasized."""
        count = len(self.space.blocks)
        grid = [(1 / count,) * count]
        for heavy in range(count):
            weights = np.ones(count)
            weights[heavy] = BLOCK_EMPHASIS
            grid.append(tuple(map(float, weights / weights.sum())))
        return grid

    def _extras_start(self):
        """Grid-stage start values of the settings beyond the pilot grid."""
        extras = {"lapse": self._lapse_now}
        if self.family == "gp":
            extras["linear"] = LINEAR_SHARE
            if self.options["additive"]:
                extras.update(additive=ADDITIVE_SHARES[0], additive_length=1.0)
            if self._two_blocks():
                extras["split"] = 0.5
            elif self._many_blocks():
                extras["blocks"] = self._block_grid()[0]
            for name in self.fine_names:
                extras[name] = FINE_SHARES[1]
        return extras

    def _extra_axes(self):
        axes = []
        if self.family == "gp" and self.options["additive"]:
            axes.append([{"additive": a, "additive_length": l}
                         for a in ADDITIVE_SHARES for l in ADDITIVE_LENGTHS])
        if self._two_blocks() and self.options["learn_mix"]:
            axes.append([{"split": r} for r in SPLITS])
        elif self._many_blocks() and self.options["learn_mix"]:
            axes.append([{"blocks": weights} for weights in self._block_grid()])
        for name in self.fine_names:
            axes.append([{name: share} for share in FINE_SHARES])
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
        block_weights = self._block_weights(hyper)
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
        fines, fine_blocks, w_fines = [], [], []
        if self.fine_names:
            shares = self._shares(hyper)
            w_matern = shares["matern"]
            w_fines = [shares[name] for name in self.fine_names]
            fine_weights, fine_space = self._fine_blocks(block_weights)
            for power in range(1, len(self.fine_names) + 1):
                multiple = hyper["length"] / self.options["scale_ratio"] ** power
                ks = [take(block.iso(multiple)) for block in fine_space]
                fine_blocks.append(ks)
                fines.append(sum(w * k for w, k in zip(fine_weights, ks)))
        unit = w_matern * matern + w_linear * linear
        for w, k in zip(w_fines, fines):
            unit = unit + w * k
        additive, additives = None, []
        if self.options["additive"]:
            additives = [take(block.additive(hyper["additive_length"])) for block in blocks]
            additive = sum(w * k for w, k in zip(block_weights, additives))
            unit = unit + w_additive * additive
        unit[np.diag_indices(len(unit))] += w_nugget
        if not parts:
            return unit
        return unit, dict(matern=matern, linear=linear, additive=additive, materns=materns,
                          linears=linears, additives=additives, slopes=slopes,
                          block_weights=block_weights, w_matern=w_matern, w_linear=w_linear,
                          fines=fines, fine_blocks=fine_blocks, w_fines=w_fines)

    def _fine_blocks(self, block_weights):
        """Block weights and blocks of the short-length components."""
        blocks = self.space.blocks
        if self.options["fine_inputs"] == "raw" and len(blocks) == 2:
            return [1.0], [blocks[1]]
        return block_weights, blocks

    def _shares(self, hyper):
        """Absolute prior-variance shares. Fine fractions split the Matern part."""
        additive = hyper.get("additive", 0.0)
        matern = 1 - hyper["linear"] - hyper["nugget"] - additive
        shares = dict(linear=hyper["linear"], nugget=hyper["nugget"], additive=additive)
        fractions = [hyper[name] for name in self.fine_names]
        shares["matern"] = matern * (1 - sum(fractions))
        for name, fraction in zip(self.fine_names, fractions):
            shares[name] = matern * fraction
        return shares

    def _full(self, hyper):
        return hyper["scale"] ** 2 * self._unit(hyper)

    def _add_options(self, first, second, f, s, y, refit):
        if refit:
            self.refit(f, s, y)
            return
        # Only BMA weights read per-update evidence. EP runs at refits only.
        evidence = self._laplace_evidence() if len(self.members) > 1 else "fisher"
        for member in self.members:
            member.KA = np.column_stack([member.KA, member.K[:, first] - member.K[:, second]])
            member.posterior = Posterior(member.K, member.KA, f, s, y,
                                         warm=member.posterior.a, lapse=member.lapse, fast=True,
                                         evidence=evidence, on_fallback=self._count_evidence_fallback)
        self._publish()

    def _laplace_evidence(self):
        return "hessian" if self.evidence == "ep" else self.evidence

    def _set_members(self, hypers, f, s, y, modes=None, priors=None, refit_scores=None, *, evidence=None):
        if evidence is None:
            evidence = self._laplace_evidence() if refit_scores is None else "fisher"
        previous = {_key(m.hyper): m for m in self.members}
        members = []
        for hyper in hypers:
            key = _key(hyper)
            member = previous.get(key) or _Member(hyper, self._full(hyper))
            member.KA = member.K[:, f] - member.K[:, s]
            # Start at the mode that scored this setting during the search.
            warm = None if modes is None else modes[key]
            member.posterior = Posterior(member.K, member.KA, f, s, y,
                                         warm=warm, lapse=member.lapse, fast=True,
                                         evidence=evidence,
                                         on_fallback=self._count_evidence_fallback)
            if refit_scores is not None:
                member.posterior.evidence = refit_scores[key]
            member.log_prior = 0.0 if priors is None else priors[key]
            members.append(member)
        self.members = members
        self._publish()

    def _publish(self):
        """Expose the posterior and hyperparameters; mixture weights follow current evidence."""
        if self.options["average"] == "argmax":
            self.posterior = self.members[0].posterior
            self.hyper = dict(self.members[0].hyper)
            return
        weights = _softmax([m.posterior.evidence + m.log_prior for m in self.members])
        self.posterior = MixturePosterior([m.posterior for m in self.members], weights)
        best = int(np.argmax(weights))
        self.hyper = {**self.members[best].hyper,
                      "lapse": self.posterior.lapse,
                      "bma": [{"weight": float(w), **m.hyper} for w, m in zip(weights, self.members)]}

    def _refit_score(self, Kg, y, lapse, fit):
        if self.evidence == "ep":
            try:
                ep = fit_ep(Kg, y, lapse)
            except np.linalg.LinAlgError:
                pass
            else:
                if ep.converged:
                    return ep.log_evidence
            self._count_evidence_fallback()

        method = self._laplace_evidence()
        evidence, observed = _evidence_at_mode(Kg, fit, method)
        if method == "hessian" and observed is None:
            if self.evidence != "ep":
                self._count_evidence_fallback()
            # The Fisher fallback ranks below candidates with valid curvature.
            evidence -= FALLBACK_PENALTY
        return evidence

    def _refit_options(self, f, s, y, *, select_only=False):
        data = _Data(f, s, y)
        evaluated, modes, priors = {}, {}, {}
        warm, warm_scale = None, 1.0
        unit_key, unit_Kg = None, None

        def evaluate(hyper, log_prior=0.0):
            nonlocal warm, warm_scale, unit_key, unit_Kg
            key = _key(hyper)
            if key not in evaluated:
                scale = hyper["scale"]
                geometry = tuple(item for item in key if item[0] not in ("scale", "lapse"))
                if geometry != unit_key:
                    unit_key = geometry
                    unit_Kg = data.sandwich(self._unit(hyper, data.index))
                Kg = scale ** 2 * unit_Kg
                start = None if warm is None else warm * (warm_scale / scale) ** 2
                lapse = hyper["lapse"]
                fit = _fit_mode(Kg, data.y, start, lapse, fast=True)
                evidence = self._refit_score(Kg, data.y, lapse, fit)
                warm = fit[0]
                evaluated[key] = (evidence, hyper)
                modes[key] = warm
                warm_scale = scale
            priors[key] = log_prior
            return evaluated[key][0] + log_prior, hyper

        def best_on_axis(base, changes):
            return max((evaluate({**base, **change}) for change in changes),
                       key=lambda item: item[0])[1]

        averaging = self.options["average"] == "bma"
        start = self._extras_start()
        if self.continuous:
            # Warm-start the isotropic profile from the last refit and vary one axis at a time.
            choice = {**self._isotropic, **start}
            lengths = [{"length": length} for length in self.kernels.lengths]
            if self.fine_names:
                # Profile the long length jointly with the first fine fraction, so a
                # long-plus-short kernel can win over one short length.
                lengths = [{**length, "fine": fine} for length in lengths for fine in FINE_SHARES]
            choice = best_on_axis(choice, lengths)
            lapses = self.options["lapses"] if self.options["lapse"] == "fit" else (choice["lapse"],)

            def profile_rest(choice):
                choice = best_on_axis(choice, [{"nugget": nugget} for nugget in NUGGETS])
                for changes in self._extra_axes():
                    if "fine" not in changes[0]:
                        choice = best_on_axis(choice, changes)
                return best_on_axis(choice, [dict(scale=s, lapse=float(lapse))
                                             for s, lapse in product(SCALES, lapses)])

            choice = profile_rest(choice)
            if self.fine_names:
                # The pair was picked before the other settings moved, and the continuous
                # stage cannot change length. Re-profile it at the updated settings until
                # it holds, so the pair is the grid's best at the settings handed on.
                for _ in range(PAIR_PROFILE_ROUNDS):
                    pair = (choice["length"], choice["fine"])
                    choice = best_on_axis(choice, lengths)
                    if (choice["length"], choice["fine"]) == pair:
                        break
                    choice = profile_rest(choice)
                else:
                    choice = best_on_axis(choice, lengths)
            self._isotropic = {name: choice[name] for name in ("scale", "length", "nugget")}
            warm_start = modes[_key(choice)]
            evaluated.clear()
            for hyper, log_prior in self._continuous_candidates(data, choice, warm_start, lapses, averaging):
                evaluate(hyper, log_prior)
        else:
            # Lapse varies innermost so each kernel geometry is built once per refit.
            axes = [axis for axis in self._extra_axes() if "lapse" not in axis[0]]
            lapses = self.options["lapses"] if self.options["lapse"] == "fit" else (start["lapse"],)
            for *extras, shape in product(*axes, self.kernels.shapes(self.family)):
                base = dict(start)
                for extra in extras:
                    base.update(extra)
                for scale, lapse in product(SCALES, lapses):
                    evaluate({**base, **shape, "scale": scale, "lapse": float(lapse)})
        ranked = sorted(evaluated, key=lambda key: evaluated[key][0] + priors[key], reverse=True)
        if averaging:
            # Prefer distinct kernels among competitive settings. Leave room for
            # multiple lapses on one kernel if too few distinct kernels qualify.
            unique, repeats = [], []
            seen = set()
            best_score = evaluated[ranked[0]][0] + priors[ranked[0]]
            for key in ranked:
                relative_weight = np.exp(evaluated[key][0] + priors[key] - best_score)
                if relative_weight <= self.options["bma_min"]:
                    break
                geometry = tuple(setting for setting in key if setting[0] != "lapse")
                (repeats if geometry in seen else unique).append(key)
                seen.add(geometry)
            selected = (unique + repeats)[:self.options["bma_max"]]
            weights = _softmax([evaluated[key][0] + priors[key] for key in selected])
            selected = [key for key, weight in zip(selected, weights) if weight > self.options["bma_min"]]
        else:
            selected = ranked[:1]
        chosen = [evaluated[key][1] for key in (selected or ranked[:1])]
        if select_only:
            return chosen[0]
        self._lapse_now = chosen[0]["lapse"]
        scores = {key: evaluated[key][0] for key in evaluated} if self.evidence == "ep" else None
        self._set_members(chosen, f, s, y, modes, priors, scores)

    # ---- continuous stage --------------------------------------------------------

    def _continuous_candidates(self, data, base, warm, lapses, averaging):
        theta, center, sd, lower, upper = self._fit_continuous(data, base, warm)
        optimum = self._from_theta(theta, base)
        candidates = [(optimum, theta)]
        if self.evidence == "ep":
            candidates.append((self._from_theta(center, base), center))
        extras = [{}]
        if averaging:
            learn_mix = self.options["learn_mix"]
            for ratio in (0.7, 1.4):
                if learn_mix:
                    scale = theta.copy()
                    scale[0] += np.log(ratio)
                    scale = np.clip(scale, lower, upper)
                    candidates.append((self._from_theta(scale, base), scale))
                if self.options["ard"]:
                    length = theta.copy()
                    at = int(learn_mix)
                    length[at:at + self.space.d] += np.log(ratio)
                    length = np.clip(length, lower, upper)
                    candidates.append((self._from_theta(length, base), length))
                else:
                    length = float(np.clip(base["length"] * ratio,
                                           self.kernels.lengths[0], self.kernels.lengths[-1]))
                    candidates.append(({**optimum, "length": length}, theta))
            if not learn_mix:
                at = SCALES.index(base["scale"])
                candidates.extend(({**optimum, "scale": scale}, theta)
                                  for scale in SCALES[max(0, at - 1):at + 2] if scale != base["scale"])
            if self.options["additive"]:
                shares = (optimum["additive"],) if learn_mix else ADDITIVE_SHARES
                extras = [dict(additive=share, additive_length=length)
                          for share, length in product(shares, ADDITIVE_LENGTHS)]
        for hyper, point in candidates:
            z = (point - center) / sd
            log_prior = -0.5 * (z @ z)
            for extra, lapse in product(extras, lapses):
                yield {**hyper, **extra, "lapse": float(lapse)}, log_prior

    def _share_names(self):
        names = ["matern", "linear", "nugget"]
        if self.options["additive"]:
            names.append("additive")
        names.extend(self.fine_names)
        return names

    def _to_theta(self, hyper):
        theta = [np.log(hyper["scale"])] if self.options["learn_mix"] else []
        if self.options["ard"]:
            theta.extend(np.log(hyper.get("lengths") or [hyper["length"]] * self.space.d))
        if self.options["learn_mix"]:
            shares = self._shares(hyper)
            theta.extend(np.log([shares[name] for name in self._share_names()]))
            if self._two_blocks():
                theta.append(np.log(hyper["split"] / (1 - hyper["split"])))
            elif self._many_blocks():
                theta.extend(np.log(hyper["blocks"]))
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
                if name != "matern" and name not in self.fine_names:
                    hyper[name] = float(share)
            if self.fine_names:
                # Fine shares are stored as fractions of the whole Matern part.
                by_name = dict(zip(names, shares))
                total = by_name["matern"] + sum(by_name[name] for name in self.fine_names)
                for name in self.fine_names:
                    hyper[name] = float(by_name[name] / total)
            if self._two_blocks():
                hyper["split"] = float(1 / (1 + np.exp(-theta[at])))
            elif self._many_blocks():
                count = len(self.space.blocks)
                hyper["blocks"] = tuple(map(float, _softmax(theta[at:at + count])))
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
            if self._many_blocks():
                extra += len(self.space.blocks)
            sd += [self.options["mix_prior_sd"]] * extra
            bound += [SHARE_BOUND] * extra
        sd, bound = np.array(sd), np.array(bound)
        lower, upper = center - bound, center + bound
        if self.options["learn_mix"]:
            lower[0], upper[0] = np.log([SCALES[0], SCALES[-1]])
        return sd, lower, upper

    def _evidence_gradient(self, theta, data, base, state):
        """Differentiate the evidence at a stationary mode in compared-voice space.

        For the selected curvature C, the explicit determinant gradient uses
        R = (I + C Kg)^-1 C. The implicit gradient uses the derivative of C
        and V = Kg - Kg R Kg. The mode responds according to its observed
        Hessian regardless of which curvature scored the determinant.
        """
        hyper = self._from_theta(theta, base)
        unit, parts = self._unit(hyper, data.index, parts=True)
        scale2 = hyper["scale"] ** 2
        Kg = scale2 * data.sandwich(unit)
        lapse = hyper["lapse"]
        fit = _fit_mode(Kg, data.y, state.get("a"), lapse, fast=True)
        a, g, _, _, fisher = fit
        state["a"] = a
        method = self._laplace_evidence()
        fisher_factor = _fisher_factor(Kg, fisher) if method == "fisher" else None
        evidence, observed = _evidence_at_mode(Kg, fit, method,
                                               self._count_evidence_fallback, fisher_factor)
        curvature, slope, log_fisher_slope = curvature_terms(g, data.y, lapse)
        if observed is not None:
            R = observed.precision_update()
            variance = np.diag(Kg) - np.einsum("ij,ji->i", Kg @ R, Kg)
            s2 = -0.5 * variance * slope
            u = s2 - R @ (Kg @ s2)
        else:
            root, L = _fisher_factor(Kg, fisher) if fisher_factor is None else fisher_factor
            inverse = _positive_inverse(L)
            R = root[:, None] * inverse * root[None, :]
            s2 = -0.5 * (1 - np.diag(inverse)) * log_fisher_slope
            # Near a singular observed precision the mode response may be
            # undefined. Use its least-squares response if the solve fails.
            system = np.eye(len(Kg)) + curvature[:, None] * Kg
            with warnings.catch_warnings():
                warnings.simplefilter("error", LinAlgWarning)
                try:
                    u = solve(system, s2)
                except (np.linalg.LinAlgError, LinAlgWarning):
                    u = np.linalg.lstsq(system, s2, rcond=np.sqrt(np.finfo(float).eps))[0]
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
            pieces = dict(matern=parts["matern"], linear=parts["linear"], additive=parts["additive"],
                          **dict(zip(self.fine_names, parts["fines"])))
            if self.fine_names:
                shares = self._shares(hyper)
            for name in self._share_names():
                if self.fine_names:
                    share = shares[name]
                else:
                    share = (1 - hyper["linear"] - hyper["nugget"] - hyper.get("additive", 0.0)
                             if name == "matern" else hyper[name])
                on_piece = np.trace(G) if name == "nugget" else np.vdot(G, pieces[name])
                gradient.append(scale2 * share * (on_piece - on_unit))
            if self._two_blocks():
                rho = hyper["split"]
                diff = (parts["w_matern"] * (parts["materns"][0] - parts["materns"][1])
                        + parts["w_linear"] * (parts["linears"][0] - parts["linears"][1]))
                if self.options["additive"]:
                    diff += hyper["additive"] * (parts["additives"][0] - parts["additives"][1])
                if self.options["fine_inputs"] == "all":
                    for w, ks in zip(parts["w_fines"], parts["fine_blocks"]):
                        diff += w * (ks[0] - ks[1])
                gradient.append(scale2 * rho * (1 - rho) * np.vdot(G, diff))
            elif self._many_blocks():
                # dE/dw_b on each block's pieces; log-weights through a softmax give
                # dE/dtheta_b = w_b (dE/dw_b - sum_j w_j dE/dw_j).
                on_block = []
                for b in range(len(self.space.blocks)):
                    piece = (parts["w_matern"] * parts["materns"][b]
                             + parts["w_linear"] * parts["linears"][b])
                    if self.options["additive"]:
                        piece = piece + hyper["additive"] * parts["additives"][b]
                    for w, ks in zip(parts["w_fines"], parts["fine_blocks"]):
                        piece = piece + w * ks[b]
                    on_block.append(scale2 * np.vdot(G, piece))
                weights = np.array(parts["block_weights"])
                on_block = np.array(on_block)
                gradient.extend(weights * (on_block - weights @ on_block))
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
        self._previous = {k: hyper[k] for k in ("scale", "lengths", "linear", "nugget", "additive", "split",
                                                "blocks", *FINE_NAMES) if k in hyper}
        return x, center, sd, lower, upper
