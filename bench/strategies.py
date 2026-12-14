"""How the next pair is chosen. Each strategy pairs a selection rule with a model family.

Active rules score every possible pair of the 857 voices (about 367,000) each trial.
A share of random pairs (epsilon) guards against a wrong model steering the search.
"""

from dataclasses import dataclass

import numpy as np

from scipy.special import entr, ndtr

BALD_C = np.sqrt(np.pi * np.log(2) / 2)


@dataclass(frozen=True)
class Strategy:
    name: str
    model: str          # kernel family, see model.py
    rule: str           # random, coverage, bald, thompson, eubo, hybrid
    epsilon: float = 0.15
    warmup: int = 40    # hybrid: information-gain trials before mixing in top-finding


STRATEGIES = {s.name: s for s in [
    Strategy("random", "gp", "random", epsilon=0),
    Strategy("coverage", "gp", "coverage", epsilon=0),
    Strategy("item-coverage", "item", "coverage", epsilon=0),   # what the site does today
    Strategy("ideal-bald", "ideal", "bald"),
    Strategy("quad-bald", "quad", "bald"),
    Strategy("gp-bald", "gp", "bald"),
    Strategy("gp-thompson", "gp", "thompson"),
    Strategy("gp-eubo", "gp", "eubo"),
    Strategy("gp-hybrid", "gp", "hybrid"),
    Strategy("gp-bald-pure", "gp", "bald", epsilon=0),
]}


class Selector:
    def __init__(self, strategy, n, rng):
        self.strategy, self.n, self.rng = strategy, n, rng
        # Each unordered pair once: i < j, flattened.
        self.pair_i, self.pair_j = np.triu_indices(n, 1)
        self.flat = self.pair_i * n + self.pair_j   # positions in a raveled n x n matrix
        self.asked = np.zeros(len(self.pair_i), dtype=bool)
        self.seen = np.zeros(n, dtype=int)

    def pair_index(self, i, j):
        i, j = min(i, j), max(i, j)
        return i * self.n - i * (i + 1) // 2 + (j - i - 1)

    def was_asked(self, i, j):
        return self.asked[self.pair_index(i, j)]

    def record(self, i, j):
        self.asked[self.pair_index(i, j)] = True
        self.seen[i] += 1
        self.seen[j] += 1

    def next_pair(self, model, trial):
        s = self.strategy
        rule = s.rule
        if rule not in ("random", "coverage") and self.rng.random() < s.epsilon:
            rule = "random"
        if rule == "hybrid":
            rule = "bald" if trial < s.warmup else ["thompson", "eubo", "bald"][trial % 3]
        if rule == "random":
            return self.random_pair()
        if rule == "coverage":
            return self.coverage_pair()
        if rule == "thompson":
            return self.thompson(model) or self.best_pair(model.posterior, "bald")
        return self.best_pair(model.posterior, rule)

    def random_pair(self):
        while True:
            i, j = self.rng.choice(self.n, size=2, replace=False)
            if not self.was_asked(i, j):
                return int(i), int(j)

    def coverage_pair(self):
        """Least-heard voices first, never repeating a pair, random among ties."""
        order = np.lexsort((self.rng.random(self.n), self.seen))
        first = order[0]
        for second in order[1:]:
            if not self.was_asked(first, second):
                return int(first), int(second)
        return self.random_pair()

    def best_pair(self, posterior, rule):
        """Highest-scoring unasked pair. Exact, but only scores pairs that could still win:
        each rule has a cheap upper bound, and pairs whose bound is below the best score
        found so far are skipped."""
        covariance = posterior.covariance()
        d = np.diag(covariance)
        i, j = self.pair_i, self.pair_j
        var = np.maximum((d[:, None] + d[None, :] - 2 * covariance).take(self.flat), 1e-12)
        mean = posterior.mean
        if rule == "bald":
            bound = 1 - BALD_C / np.sqrt(var + BALD_C ** 2)   # bald() at m = 0, its maximum
        elif rule == "eubo":
            bound = np.maximum.outer(mean, mean).take(self.flat) + np.sqrt(var) / np.sqrt(2 * np.pi)
        else:
            raise ValueError(rule)
        bound[self.asked] = -np.inf

        def exact(k):
            m = mean[i[k]] - mean[j[k]]
            if rule == "bald":
                return bald(m, var[k])
            sd = np.sqrt(var[k])
            z = m / sd
            return mean[j[k]] + sd * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) + m * ndtr(z)

        first = np.argpartition(-bound, 2000)[:2000]
        scores = exact(first)
        best = int(first[np.argmax(scores)])
        top = scores.max()
        rest = np.flatnonzero(bound > top)
        if len(rest):
            rest_scores = exact(rest)
            if rest_scores.max() > top:
                best = int(rest[np.argmax(rest_scores)])
        a, b = int(i[best]), int(j[best])
        return (a, b) if self.rng.random() < 0.5 else (b, a)

    def thompson(self, model):
        """Best voice under two independent draws from the posterior."""
        root = model.prior_root()
        first = int(np.argmax(model.posterior.sample(self.rng, root)))
        for _ in range(10):
            second = int(np.argmax(model.posterior.sample(self.rng, root)))
            if second != first and not self.was_asked(first, second):
                return first, second
        return None


def bald(m, var):
    """Expected information about the taste from one answer (Houlsby et al. 2011), in bits."""
    p = ndtr(m / np.sqrt(1 + var))
    entropy = (entr(p) + entr(1 - p)) / np.log(2)
    expected = BALD_C / np.sqrt(var + BALD_C ** 2) * np.exp(-m * m / (2 * (var + BALD_C ** 2)))
    return entropy - expected
