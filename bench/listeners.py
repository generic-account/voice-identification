"""Simulated listeners: a hidden taste over voices, and noisy pairwise choices.

Families follow docs/research/preference-learning.md, section 5. Taste is built on
latent directions that are often not PCA components: random mixes of the raw
measurements, a few measurements alone, or measurements the components miss, so
the models are tested outside their own assumptions.

The held-out wild families are for confirmation only. Their liked areas are
inferred from the initial utility. On a symmetric 10-nearest-neighbor graph over
standardized PCs and raw measurements without absolute loudness, keep the top 10%
of voices (including cutoff ties). Merge connected equal-utility voices into
plateaus. Each plateau flows to its highest adjacent plateau if that plateau is
strictly higher, with ties resolved by pool order. Keep at most the four highest
peaks whose basin contains at least three voices and whose utility reaches 75%
of the way from the pool mean to the best utility.
"""

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.special import ndtr as norm_cdf

from .model import LEVEL_LABELS, matern52
from .voices import standardize

FAMILIES = [
    "null", "monotone", "threshold", "peak", "multi", "ridge",
    "interaction", "offpca", "idiosyncratic", "shared",
]
HELDOUT_FAMILIES = ["wild-gp", "wild-net", "wild-tree", "wild-mix"]
ALL_FAMILIES = FAMILIES + HELDOUT_FAMILIES
# Utility spread over choice noise. Agreement with one's own taste on random pairs:
# 0.5 -> 70%, 0.7 -> 75%, 1.4 -> 85%, 2.1 -> 90%.
SIGNAL_TO_NOISE = [0.5, 0.7, 1.4, 2.1]


@dataclass
class Listener:
    family: str
    snr: float
    utility: np.ndarray          # standardized taste over voices, at the start
    drift: np.ndarray            # direction the taste moves in over the session
    drift_size: float
    lapse: float
    position_bias: float         # in noise units, positive favors the first voice
    fatigue: float               # noise grows by this fraction by the end of the budget
    budget: int
    modes: list = field(default_factory=list)  # masks of separately liked areas
    description: str = ""

    def utility_at(self, trial):
        return self.utility + self.drift_size * (trial / self.budget) * self.drift

    def noise_at(self, trial):
        return (1 + self.fatigue * trial / self.budget) / self.snr if self.snr else 1.0

    def probability_first(self, first, second, trial, with_bias=True):
        """Chance of choosing the first-played voice, by voice index arrays."""
        u = self.utility_at(trial)
        shift = self.position_bias if with_bias else 0.0
        p = norm_cdf((u[first] - u[second]) / self.noise_at(trial) + shift)
        return self.lapse / 2 + (1 - self.lapse) * p


def latent_directions(pool, rng, count, kind):
    """Item coordinates along `count` roughly independent directions, each with SD 1."""
    columns = []
    for _ in range(count):
        if kind == "pc":
            weights = rng.normal(size=pool.pcs.shape[1])
            z = pool.pcs @ weights
        elif kind == "sparse":
            chosen = rng.choice(pool.raw.shape[1], size=rng.integers(1, 4), replace=False)
            z = pool.raw[:, chosen] @ rng.normal(size=len(chosen))
        elif kind == "dense":
            z = pool.raw @ rng.normal(size=pool.raw.shape[1])
        elif kind == "hidden":
            # Partly visible to models, 20-50% of the variance from what the PCA misses.
            hidden = rng.uniform(0.2, 0.5)
            visible = pool.raw @ rng.normal(size=pool.raw.shape[1])
            unseen = pool.residual @ rng.normal(size=pool.residual.shape[1])
            z = np.sqrt(1 - hidden) * unit(visible) + np.sqrt(hidden) * unit(unseen)
        else:
            raise ValueError(kind)
        for previous in columns:  # Gram-Schmidt, so the axes of a shape are distinct
            z = z - (z @ previous) / len(z) * previous
        columns.append(unit(z))
    return np.column_stack(columns)


def unit(z):
    z = z - z.mean()
    spread = z.std()
    return z / spread if spread > 0 else z


def bump(z, center, widths):
    return np.exp(-0.5 * (((z - center) / widths) ** 2).sum(axis=1))


def basins(contributions, heights):
    """Voices that belong to each liked area: well inside it, and closer to it than to the others."""
    strongest = contributions.argmax(axis=1)
    return [(strongest == m) & (contributions[:, m] >= 0.5 * heights[m]) for m in range(len(heights))]


def without_loudness(pool):
    """Keep the raw measurements and matching residuals permitted as model inputs."""
    if LEVEL_LABELS.isdisjoint(pool.raw_names):
        return pool
    keep = [i for i, name in enumerate(pool.raw_names) if name not in LEVEL_LABELS]
    return replace(pool, raw=pool.raw[:, keep], raw_names=[pool.raw_names[i] for i in keep],
                   residual=pool.residual[:, keep])


def wild_modes(pool, utility):
    """Find disjoint high-utility basins, including when a tree creates tied leaves."""
    if len(utility) < 3 or utility.max() == utility.min():
        return []
    cutoff = np.sort(utility)[-((len(utility) + 9) // 10)]
    top = np.flatnonzero(utility >= cutoff)
    points = standardize(np.column_stack((pool.pcs, without_loudness(pool).raw)))
    distance = cdist(points[top], points, metric="sqeuclidean")
    distance[np.arange(len(top)), top] = np.inf
    neighbors = np.argsort(distance, axis=1, kind="stable")[:, :min(10, len(points) - 1)]

    # Form edges between top voices using neighbors from the full pool.
    positions = np.full(len(points), -1)
    positions[top] = np.arange(len(top))
    destinations = positions[neighbors.ravel()]
    keep = destinations >= 0
    source = np.repeat(np.arange(len(top)), neighbors.shape[1])[keep]
    destination = destinations[keep]
    source, destination = np.r_[source, destination], np.r_[destination, source]

    heights = utility[top]
    tied = heights[source] == heights[destination]
    plateaus = csr_matrix((np.ones(tied.sum()), (source[tied], destination[tied])),
                          shape=(len(top), len(top)))
    count, labels = connected_components(plateaus, directed=False)
    first = np.full(count, len(top))
    np.minimum.at(first, labels, np.arange(len(top)))
    # Lower ranks are better, with pool order breaking ties between plateaus.
    order = np.lexsort((first, -heights[first]))
    rank = np.empty(count, dtype=int)
    rank[order] = np.arange(count)
    next_rank = np.arange(count)
    uphill = heights[source] < heights[destination]
    np.minimum.at(next_rank, rank[labels[source[uphill]]], rank[labels[destination[uphill]]])
    roots = np.arange(count)
    for index, higher in enumerate(next_rank):
        roots[index] = roots[higher]

    basin = roots[rank[labels]]
    minimum_height = utility.mean() + 0.75 * (utility.max() - utility.mean())
    modes = []
    for peak, size in enumerate(np.bincount(basin, minlength=count)):
        if size >= 3 and heights[first[order[peak]]] >= minimum_height:
            mask = np.zeros(len(points), dtype=bool)
            mask[top[basin == peak]] = True
            modes.append(mask)
            if len(modes) == 4:
                break
    return modes


def wild_inputs(pool, rng):
    pool = without_loudness(pool)
    blocks = []
    for matrix in (pool.pcs, pool.raw, pool.residual):
        columns = rng.choice(matrix.shape[1], size=min(matrix.shape[1], rng.integers(2, 5)),
                             replace=False)
        blocks.append(matrix[:, columns])
    return standardize(np.column_stack(blocks))


def wild_gp(pool, rng):
    points = wild_inputs(pool, rng)
    distances = pdist(points)
    scale = np.exp(rng.uniform(np.log(0.45), np.log(1.6)))
    length = max(scale * np.median(distances), 1e-8)
    covariance = matern52(squareform(distances), length)
    variance = rng.uniform(0, 0.2)
    covariance *= 1 - variance
    covariance.flat[::len(points) + 1] += variance + 1e-8
    return np.linalg.cholesky(covariance) @ rng.normal(size=len(points))


def wild_net(pool, rng):
    points = wild_inputs(pool, rng)
    width = rng.integers(3, 9)
    hidden = standardize(points @ rng.normal(size=(points.shape[1], width)))
    for _ in range(rng.integers(1, 3)):
        weights = rng.normal(size=(hidden.shape[1], rng.integers(5, 17)))
        projected = hidden @ weights / np.sqrt(hidden.shape[1]) + rng.normal(0, 0.5, weights.shape[1])
        if rng.integers(2):
            hidden = np.tanh(rng.uniform(1, 3) * projected)
        else:
            hidden = np.maximum(projected, 0)
    return hidden @ rng.normal(size=hidden.shape[1])


def wild_tree(pool, rng):
    def grow(raw, depth):
        if depth == 0 or len(raw) < 4:
            return np.full(len(raw), rng.normal())
        column = raw[:, rng.integers(raw.shape[1])]
        left = column <= np.quantile(column, rng.uniform(0.2, 0.8))
        if left.all():
            return np.full(len(raw), rng.normal())
        values = np.empty(len(raw))
        values[left] = grow(raw[left], depth - 1)
        values[~left] = grow(raw[~left], depth - 1)
        return values

    raw = without_loudness(pool).raw
    return sum(grow(raw, rng.integers(2, 5)) for _ in range(rng.integers(3, 7)))


def wild_mix(pool, rng):
    pool = without_loudness(pool)
    components = rng.choice(list(WILD_GENERATORS), size=rng.integers(2, 4), replace=False)
    standard = rng.choice([family for family in FAMILIES if family not in ("null", "shared")])
    weights = rng.dirichlet(np.ones(len(components)))
    share = rng.uniform(0.1, 0.35)
    wild = sum(np.sqrt(weight) * unit(WILD_GENERATORS[name](pool, rng))
               for name, weight in zip(components, weights))
    base, _, _ = make_utility(standard, pool, rng)
    return np.sqrt(1 - share) * unit(wild) + np.sqrt(share) * base


WILD_GENERATORS = {"wild-gp": wild_gp, "wild-net": wild_net, "wild-tree": wild_tree}


def make_utility(family, pool, rng):
    if family in HELDOUT_FAMILIES:
        generate = wild_mix if family == "wild-mix" else WILD_GENERATORS[family]
        utility = unit(generate(pool, rng))
        return utility, wild_modes(pool, utility), family

    n = len(pool.ids)
    kind = rng.choice(["pc", "sparse", "dense"])
    modes = []
    if family == "null":
        return np.zeros(n), [], "no preference"
    if family == "monotone":
        z = latent_directions(pool, rng, 1, kind)
        u, text = z[:, 0], f"monotone along a {kind} direction"
    elif family == "threshold":
        z = latent_directions(pool, rng, 1, kind)[:, 0]
        cut, softness = np.quantile(z, rng.uniform(0.3, 0.7)), rng.uniform(0.1, 0.5)
        u, text = 1 / (1 + np.exp(-(z - cut) / softness)), f"threshold on a {kind} direction"
    elif family == "peak":
        dims = rng.integers(2, 5)
        z = latent_directions(pool, rng, dims, kind)
        center = z[rng.integers(n)]
        u = bump(z, center, rng.uniform(0.5, 2.0, size=dims))
        text = f"one liked area, {dims} {kind} dims"
    elif family == "multi":
        z = latent_directions(pool, rng, 3, kind)
        count = rng.integers(2, 5)
        centers = [z[rng.integers(n)]]
        while len(centers) < count:
            candidate = z[rng.integers(n)]
            if all(np.linalg.norm(candidate - c) >= 2 for c in centers):
                centers.append(candidate)
        heights = np.array([1.0, *rng.uniform(0.5, 0.9, size=count - 1)])
        contributions = np.column_stack([
            h * bump(z, c, rng.uniform(0.4, 1.0, size=3)) for h, c in zip(heights, centers)])
        u = contributions.max(axis=1) + 0.1 * contributions.sum(axis=1)
        modes = [mask for mask in basins(contributions, heights) if mask.any()]
        text = f"{count} liked areas in 3 {kind} dims"
    elif family == "ridge":
        z = latent_directions(pool, rng, 3, kind)
        across = rng.integers(1, 3)
        center = z[rng.integers(n), 1:1 + across]
        width = rng.uniform(0.5, 1.5)
        u = rng.uniform(0, 0.5) * z[:, 0] - ((z[:, 1:1 + across] - center) ** 2).sum(axis=1) / (2 * width ** 2)
        text = f"ridge along a {kind} direction"
    elif family == "interaction":
        z = latent_directions(pool, rng, 2, kind)
        if rng.random() < 0.5:
            u, text = z[:, 0] * z[:, 1], f"saddle on 2 {kind} dims"
        else:
            u, text = z[:, 0] / (1 + np.exp(z[:, 1] / 0.5)), f"one dim matters only when another is low ({kind})"
    elif family == "offpca":
        z = latent_directions(pool, rng, 2, "hidden")
        if rng.random() < 0.5:
            u, text = z[:, 0], "monotone, 20-50% outside the PCA"
        else:
            u = bump(z, z[rng.integers(n)], rng.uniform(0.5, 1.5, size=2))
            text = "one liked area, 20-50% outside the PCA"
    elif family == "idiosyncratic":
        base, modes, base_text = make_utility(rng.choice(["monotone", "peak", "multi"]), pool, rng)
        share = rng.uniform(0.1, 0.5)
        u = np.sqrt(1 - share) * unit(base) + np.sqrt(share) * rng.normal(size=n)
        loved = rng.choice(n, size=rng.integers(1, 3), replace=False)
        u[loved] += 3
        text = f"{base_text}, {share:.0%} per-voice taste, {len(loved)} loved voice(s)"
    elif family == "shared":
        # A common taste for higher pitch and resonance, plus a private one.
        if getattr(pool, "common", None) is not None:  # embedding tastes: see voices.taste_pool
            common = unit(pool.common)
        else:
            common = unit(pool.raw[:, [pool.raw_names.index("Pitch, mean (Hz)"), *formant_columns(pool)]].sum(axis=1))
        private, modes, private_text = make_utility(rng.choice(["peak", "multi"]), pool, rng)
        alpha = rng.choice([0.25, 0.5])
        u = np.sqrt(alpha) * common + np.sqrt(1 - alpha) * unit(private)
        text = f"{alpha:.0%} shared pitch and resonance, plus {private_text}"
    else:
        raise ValueError(family)
    return unit(u), modes, text


def formant_columns(pool):
    return [pool.raw_names.index(f"F{k}, mean (Hz)") for k in (1, 2, 3)]


def make_listener(family, snr, pool, seed, budget):
    rng = np.random.default_rng(seed)
    if family in HELDOUT_FAMILIES:
        pool = without_loudness(pool)
    utility, modes, text = make_utility(family, pool, rng)
    drift = latent_directions(pool, rng, 1, "dense")[:, 0]
    return Listener(
        family=family, snr=snr, utility=utility, modes=modes, description=text,
        drift=drift, drift_size=rng.choice([0.0, 0.15, 0.3]),
        lapse=rng.choice([0.0, 0.03, 0.08]),
        position_bias=rng.choice([0.0, 0.13, 0.25]) * rng.choice([-1, 1]),
        fatigue=rng.choice([0.0, 0.5]), budget=budget,
    )
