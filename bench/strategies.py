"""How the next pair is chosen. Each strategy pairs a selection rule with a model family.

Rules only use the posterior interface: `mean`, `covariance()`, `pair_variance(first, second)`,
`choice_probability(first, second)`, `sample(rng, prior_root)` and `model.prior_root()`. A
posterior may be a mixture, so no rule reaches into the Laplace internals.

BALD and EUBO score every possible pair of the 857 voices (about 367,000) each trial, with an
exact bound that skips pairs that cannot win. A share of exploration pairs (epsilon) guards
against a wrong model steering the search.

Rule knobs live in `rule_options[<rule>]`, so a mix can give each of its rules its own
settings. KNOBS lists every knob with its default; unknown keys are rejected.
"""

import json
from dataclasses import dataclass, field, fields
from math import ceil, isfinite
from pathlib import Path

import numpy as np

from scipy.special import entr, ndtr

from .model import MODEL_LAPSE

BALD_C = np.sqrt(np.pi * np.log(2) / 2)
PAIR_RULES = ("random", "coverage", "bald", "thompson", "eubo", "top-two-thompson",
              "thompson-vs-best", "maxinfo", "ucb", "maxvar", "modes")
RULES = (*PAIR_RULES, "hybrid", "mix")
EXPLORE = ("random", "coverage")
RETRIES = 20       # posterior draws tried before a Thompson rule settles for the best allowed voice
EXACT_POOL = 2000  # best_pair scores this many pairs by bound before checking the rest


class Knob:
    def __init__(self, default, check, text):
        self.default, self.check, self.text = default, check, text


def number(value):
    return type(value) in (int, float) and isfinite(value)


def integer(minimum):
    return lambda value: type(value) is int and value >= minimum, f"an integer ≥ {minimum}"


POSITIVE = (lambda value: number(value) and value > 0, "a positive number")
NONNEGATIVE = (lambda value: number(value) and value >= 0, "a nonnegative number")
PROBABILITY = (lambda value: number(value) and 0 <= value <= 1, "a number from 0 to 1")
FRACTION = (lambda value: number(value) and 0 < value <= 1, "a number in (0, 1]")

KNOBS = {
    # temperature scales each draw's deviation from the posterior mean; draws > 1 picks the
    # second voice as the one that most often beats the first over that many draws.
    "thompson": {"temperature": Knob(1.0, *POSITIVE), "draws": Knob(1, *integer(1))},
    # beta: chance of keeping the first draw's winner as the leader (Russo 2016).
    "top-two-thompson": {"beta": Knob(0.5, *PROBABILITY), "temperature": Knob(1.0, *POSITIVE)},
    # k: leader drawn uniformly from the top k by posterior mean.
    "thompson-vs-best": {"k": Knob(1, *integer(1)), "temperature": Knob(1.0, *POSITIVE)},
    # k: at least one voice of the pair is in the top k by posterior mean (None: no limit).
    "eubo": {"k": Knob(None, *integer(1))},
    "maxinfo": {"draws": Knob(64, *integer(2)), "candidates": Knob(32, *integer(2))},
    "ucb": {"beta": Knob(2.0, *NONNEGATIVE)},
    # top_fraction: only pairs among the top share of voices by mean + beta * sd.
    "maxvar": {"top_fraction": Knob(1.0, *FRACTION), "beta": Knob(2.0, *NONNEGATIVE)},
    # radius in units of the median distance between voices; recent: how many of the latest
    # comparisons count as having compared two areas; beta: optimism when looking for new areas.
    "modes": {"draws": Knob(64, *integer(2)), "radius": Knob(0.5, *POSITIVE),
              "recent": Knob(10, *integer(0)), "beta": Knob(2.0, *NONNEGATIVE)},
}
GLOBAL_OPTIONS = {"warmup", "mix", "schedule", "explore", "epsilon_decay"}


@dataclass(frozen=True)
class Strategy:
    name: str
    model: str          # kernel family, see model.py
    rule: str
    epsilon: float = 0.15
    warmup: int = 40    # hybrid: information-gain trials before mixing in top-finding
    model_options: dict = field(default_factory=dict)
    rule_options: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("strategy name must be a nonempty string")
        if not isinstance(self.model, str) or not self.model:
            raise ValueError("model must be a nonempty family name")
        if self.rule not in RULES:
            raise ValueError(f"unknown rule {self.rule!r}")
        if not number(self.epsilon) or not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon must be between 0 and 1")
        if not isinstance(self.model_options, dict):
            raise ValueError("model_options must be an object")
        check_keys(self.rule_options, GLOBAL_OPTIONS | KNOBS.keys(), "rule_options")
        warmup = self.rule_options.get("warmup", self.warmup)
        if type(warmup) is not int or warmup < 0 or type(self.warmup) is not int or self.warmup < 0:
            raise ValueError("warmup must be a nonnegative integer")
        schedule = self.rule_options.get("schedule", [])
        if not isinstance(schedule, list):
            raise ValueError("schedule must be a list of stages")
        previous = -1
        for stage in schedule:
            check_keys(stage, {"start", "rule"}, "schedule stage")
            start, rule = stage.get("start"), stage.get("rule")
            if type(start) is not int or start <= previous or rule not in RULES:
                raise ValueError("schedule needs increasing nonnegative starts and valid rules")
            previous = start
        if self.rule == "mix" or "mix" in self.rule_options or any(s["rule"] == "mix" for s in schedule):
            mix = self.rule_options.get("mix")
            check_keys(mix, set(PAIR_RULES), "mix")
            if (not all(number(weight) and weight >= 0 for weight in mix.values())
                    or not 0 < sum(mix.values()) < float("inf")):
                raise ValueError("mix weights must be nonnegative with a finite positive sum")
        if self.rule_options.get("explore", "random") not in EXPLORE:
            raise ValueError(f"explore must be one of {', '.join(EXPLORE)}")
        decay = self.rule_options.get("epsilon_decay", 1)
        if not number(decay) or not 0 < decay <= 1:
            raise ValueError("epsilon_decay must be in (0, 1]")
        used = rules_used(self)
        for rule in KNOBS.keys() & self.rule_options.keys():
            if rule not in used:
                raise ValueError(f"rule_options.{rule} is set but strategy {self.name!r} never uses {rule}")
            options = self.rule_options[rule]
            check_keys(options, KNOBS[rule].keys(), f"{rule} option")
            for key, value in options.items():
                knob = KNOBS[rule][key]
                if not knob.check(value):
                    raise ValueError(f"{rule} option {key} must be {knob.text}, got {value!r}")


def rules_used(strategy):
    """Every pair rule a strategy can reach, including warmups, cycles and exploration."""
    options = strategy.rule_options
    rules = {strategy.rule, *(stage["rule"] for stage in options.get("schedule", []))}
    if "mix" in rules:
        rules |= {"bald", *options.get("mix", {})}
    if "hybrid" in rules:
        rules |= {"bald", "thompson", "eubo"}
    if strategy.epsilon > 0:
        rules.add(options.get("explore", "random"))
    return rules - {"mix", "hybrid"}


def check_keys(options, allowed, label):
    if not isinstance(options, dict):
        raise ValueError(f"{label} must be an object")
    unknown = options.keys() - allowed
    if unknown:
        raise ValueError(f"unknown {label} keys: {', '.join(sorted(unknown))}")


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


def load_strategies(path):
    """Read a named registry in config order, with defaults filled in by Strategy."""
    configs = json.loads(Path(path).read_text())
    if not isinstance(configs, list) or not configs:
        raise ValueError("config must be a nonempty list of strategies")
    registry = {}
    required = {"name", "model", "rule"}
    allowed = {field.name for field in fields(Strategy)}
    for config in configs:
        check_keys(config, allowed, "strategy")
        if missing := required - config.keys():
            raise ValueError(f"missing strategy keys: {', '.join(sorted(missing))}")
        strategy = Strategy(**config)
        if strategy.name in registry:
            raise ValueError(f"duplicate strategy name {strategy.name!r}")
        json.dumps(strategy.model_options, allow_nan=False)
        registry[strategy.name] = strategy
    return registry


class Selector:
    """Chooses pairs for one session. `points` (voices x components) is needed by `modes`."""

    def __init__(self, strategy, n, rng, points=None):
        self.strategy, self.n, self.rng = strategy, n, rng
        options = strategy.rule_options
        self.warmup = options.get("warmup", strategy.warmup)
        self.schedule = options.get("schedule", [])
        self.explore = options.get("explore", "random")
        self.decay = options.get("epsilon_decay", 1)
        self.knobs = {rule: {key: knob.default for key, knob in knobs.items()} | options.get(rule, {})
                      for rule, knobs in KNOBS.items()}
        # The archived pilot strategies keep their original Thompson pair order and fallback.
        self.legacy = strategy == STRATEGIES.get(strategy.name)
        if "mix" in options:
            self.mix_rules = sorted(options["mix"])
            weights = np.array([options["mix"][rule] for rule in self.mix_rules], dtype=float)
            self.mix_probabilities = weights / weights.sum()
        if "modes" in rules_used(strategy) and points is None:
            raise ValueError("the modes rule needs voice coordinates (points)")
        self.points = None if points is None else np.asarray(points, dtype=float)
        self._distance = None
        # Each unordered pair once: i < j, flattened.
        self.pair_i, self.pair_j = np.triu_indices(n, 1)
        self.flat = self.pair_i * n + self.pair_j   # positions in a raveled n x n matrix
        self.asked = np.zeros(len(self.pair_i), dtype=bool)
        self.seen = np.zeros(n, dtype=int)
        self.history = []

    def pair_index(self, i, j):
        i, j = min(i, j), max(i, j)
        return i * self.n - i * (i + 1) // 2 + (j - i - 1)

    def pair_indices(self, first, second):
        """pair_index for arrays of distinct voices."""
        low, high = np.minimum(first, second), np.maximum(first, second)
        return low * self.n - low * (low + 1) // 2 + (high - low - 1)

    def was_asked(self, i, j):
        return self.asked[self.pair_index(i, j)]

    def record(self, i, j):
        self.asked[self.pair_index(i, j)] = True
        self.seen[i] += 1
        self.seen[j] += 1
        self.history.append((int(i), int(j)))

    def epsilon_at(self, trial):
        return self.strategy.epsilon if self.decay == 1 else self.strategy.epsilon * self.decay ** trial

    def next_pair(self, model, trial):
        rule = self.strategy.rule
        for stage in self.schedule:
            if trial < stage["start"]:
                break
            rule = stage["rule"]
        if rule == "mix" and trial < self.warmup:
            rule = "bald"
        elif rule not in ("random", "coverage") and self.rng.random() < self.epsilon_at(trial):
            rule = self.explore
        if rule == "hybrid":
            rule = "bald" if trial < self.warmup else ["thompson", "eubo", "bald"][trial % 3]
        if rule == "mix":
            rule = self.rng.choice(self.mix_rules, p=self.mix_probabilities)
        if rule == "random":
            return self.random_pair()
        if rule == "coverage":
            return self.coverage_pair()
        if rule == "bald":
            return self.best_pair(model.posterior, "bald")
        if rule == "eubo":
            k = self.knobs["eubo"]["k"]
            return self.best_pair(model.posterior, "eubo") if k is None else \
                self.best_pair(model.posterior, "eubo", top=k)
        if rule == "thompson" and self.legacy:
            return self.thompson(model) or self.best_pair(model.posterior, "bald")
        pair = self.RULE_METHODS[rule](self, model, **self.knobs[rule])
        return self.ordered(*pair) if pair is not None else self.random_pair()

    # -- helpers ---------------------------------------------------------------------------

    def ordered(self, a, b):
        """Random presentation order, from the selector stream."""
        a, b = int(a), int(b)
        return (a, b) if self.rng.random() < 0.5 else (b, a)

    def partners(self, leader):
        """Mask of voices that may still be paired with `leader`."""
        others = np.arange(self.n)
        index = self.pair_indices(np.full(self.n, leader), others)
        index[leader] = 0
        allowed = ~self.asked[index]
        allowed[leader] = False
        return allowed

    def draw(self, model, temperature=1.0):
        posterior = model.posterior
        f = posterior.sample(self.rng, model.prior_root())
        return f if temperature == 1 else posterior.mean + temperature * (f - posterior.mean)

    def draws(self, model, count, temperature=1.0):
        return np.array([self.draw(model, temperature) for _ in range(count)])

    def challenger(self, model, leader, temperature, exclude=(), unasked=True):
        """Thompson argmax distinct from the leader (and `exclude`), resampled up to RETRIES
        times; after that, the best allowed voice of the last draw."""
        allowed = self.partners(leader) if unasked else np.arange(self.n) != leader
        for voice in exclude:
            allowed[voice] = False
        if not allowed.any():
            return None
        for _ in range(RETRIES):
            f = self.draw(model, temperature)
            best = int(np.argmax(f))
            if allowed[best]:
                return best
        return int(np.argmax(np.where(allowed, f, -np.inf)))

    def sd(self, posterior):
        return np.sqrt(np.maximum(np.diag(posterior.covariance()), 0))

    def difference_ucb(self, posterior, leader, beta, allowed):
        """mean_j - mean_leader + beta * sd(f_j - f_leader), over allowed voices."""
        others = np.arange(self.n)
        var = posterior.pair_variance(np.full(self.n, leader), others)
        score = posterior.mean - posterior.mean[leader] + beta * np.sqrt(var)
        return np.where(allowed, score, -np.inf)

    def distance(self):
        if self._distance is None:
            x = self.points
            squared = (x * x).sum(axis=1)
            d = np.sqrt(np.maximum(squared[:, None] + squared[None, :] - 2 * x @ x.T, 0))
            self._distance = d, float(np.median(d[np.triu_indices(len(d), 1)]))
        return self._distance

    # -- pair rules ------------------------------------------------------------------------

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

    def best_pair(self, posterior, rule, top=None):
        """Highest-scoring unasked pair. Exact, but only scores pairs that could still win:
        each rule has a cheap upper bound, and pairs whose bound is below the best score
        found so far are skipped. With `top`, EUBO only considers pairs that include one of
        the `top` voices with the highest posterior mean."""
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
        if top is not None:
            leaders = np.zeros(self.n, dtype=bool)
            leaders[np.argsort(-mean, kind="stable")[:top]] = True
            bound[~(leaders[i] | leaders[j])] = -np.inf

        def exact(k):
            m = mean[i[k]] - mean[j[k]]
            if rule == "bald":
                return bald(m, var[k])
            sd = np.sqrt(var[k])
            z = m / sd
            return mean[j[k]] + sd * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) + m * ndtr(z)

        if len(bound) > EXACT_POOL:
            first = np.argpartition(-bound, EXACT_POOL)[:EXACT_POOL]
        else:
            first = np.arange(len(bound))
        scores = np.where(np.isfinite(bound[first]), exact(first), -np.inf)
        best = int(first[np.argmax(scores)])
        top_score = scores.max()
        rest = np.flatnonzero(bound > top_score)
        if len(rest):
            rest_scores = exact(rest)
            if rest_scores.max() > top_score:
                best = int(rest[np.argmax(rest_scores)])
        if not np.isfinite(bound[best]):
            return self.random_pair()
        a, b = int(i[best]), int(j[best])
        return (a, b) if self.rng.random() < 0.5 else (b, a)

    def thompson(self, model):
        """Pilot Thompson: best voice under two independent draws, first draw's winner played
        first. Kept unchanged for the archived built-in strategies."""
        root = model.prior_root()
        first = int(np.argmax(model.posterior.sample(self.rng, root)))
        for _ in range(10):
            second = int(np.argmax(model.posterior.sample(self.rng, root)))
            if second != first and not self.was_asked(first, second):
                return first, second
        return None

    def thompson_pair(self, model, temperature, draws):
        """First voice: argmax of one draw. Second: with one draw, the argmax of a fresh draw
        (resampled until distinct); with k draws, the voice that beats the first in most of
        k fresh draws, ties broken by the mean margin."""
        first = int(np.argmax(self.draw(model, temperature)))
        if draws == 1:
            second = self.challenger(model, first, temperature)
            return None if second is None else (first, second)
        allowed = self.partners(first)
        if not allowed.any():
            return None
        f = self.draws(model, draws, temperature)
        margin = f - f[:, [first]]
        beats = (margin > 0).sum(axis=0)
        order = np.lexsort((margin.mean(axis=0), beats))[::-1]
        return first, int(order[allowed[order]][0])

    def top_two_pair(self, model, beta, temperature):
        """Top-two Thompson (Russo 2016) for duels. The leader is the first draw's winner with
        probability beta; otherwise it is replaced by a resampled distinct winner, and the old
        leader is excluded. The challenger is a further resampled distinct winner."""
        leader = int(np.argmax(self.draw(model, temperature)))
        excluded = ()
        if self.rng.random() >= beta:
            replacement = self.challenger(model, leader, temperature, unasked=False)
            if replacement is not None:
                excluded, leader = (leader,), replacement
        second = self.challenger(model, leader, temperature, exclude=excluded)
        if second is None and excluded:
            second = self.challenger(model, leader, temperature)
        return None if second is None else (leader, second)

    def thompson_vs_best_pair(self, model, k, temperature):
        """The posterior-mean leader (or one of the top k by mean) against a Thompson winner.
        If the leader has no unasked partner left, the next voices by mean take its place."""
        order = np.argsort(-model.posterior.mean, kind="stable")
        if k > 1:
            order = np.concatenate([self.rng.permutation(order[:k]), order[k:]])
        for leader in order:
            second = self.challenger(model, int(leader), temperature)
            if second is not None:
                return int(leader), second
        return None

    def maxinfo_pair(self, model, draws, candidates):
        """Expected information about which voice is best (a JES/PES-style particle estimate).

        S posterior draws are the particles; each draw's argmax is its winner. For a pair, the
        mutual information between the answer and the winner is H[y] - sum_w p(w) H[y | w],
        where P(y | draw) is the model's probit likelihood with its lapse. Pairs are limited
        to voices that win at least one draw, topped up by posterior mean."""
        posterior = model.posterior
        f = self.draws(model, draws)
        winners = f.argmax(axis=1)
        wins = np.bincount(winners, minlength=self.n)
        by_mean = np.argsort(-posterior.mean, kind="stable")
        won = np.flatnonzero(wins)
        won = won[np.lexsort((-posterior.mean[won], -wins[won]))]
        pool = list(dict.fromkeys([*won.tolist(), *by_mean[:candidates].tolist()]))[:candidates]
        pool = np.array(pool)
        a, b = np.triu_indices(len(pool), 1)
        a, b = pool[a], pool[b]
        keep = ~self.asked[self.pair_indices(a, b)]
        a, b = a[keep], b[keep]
        if not len(a):
            return self.ucb_pair(model, beta=KNOBS["ucb"]["beta"].default)
        likelihood = MODEL_LAPSE / 2 + (1 - MODEL_LAPSE) * ndtr(f[:, a] - f[:, b])   # S x P
        labels, label = np.unique(winners, return_inverse=True)
        one_hot = np.zeros((draws, len(labels)))
        one_hot[np.arange(draws), label] = 1
        share = one_hot.mean(axis=0)
        given = one_hot.T @ likelihood / draws / share[:, None]                       # W x P
        info = binary_entropy(likelihood.mean(axis=0)) - share @ binary_entropy(given)
        if info.max() <= 1e-9:   # every draw agrees on the winner: refine the top instead
            info = bald(posterior.mean[a] - posterior.mean[b], posterior.pair_variance(a, b))
        best = int(np.argmax(info))
        return a[best], b[best]

    def ucb_pair(self, model, beta):
        """Highest mean + beta * sd, against the voice with the highest UCB of the difference."""
        posterior = model.posterior
        ucb = posterior.mean + beta * self.sd(posterior)
        for leader in np.argsort(-ucb, kind="stable"):
            allowed = self.partners(int(leader))
            if allowed.any():
                score = self.difference_ucb(posterior, int(leader), beta, allowed)
                return int(leader), int(np.argmax(score))
        return None

    def maxvar_pair(self, model, top_fraction, beta):
        """Most uncertain difference, optionally among the top share of voices by UCB."""
        posterior = model.posterior
        covariance = posterior.covariance()
        d = np.diag(covariance)
        if top_fraction < 1:
            ucb = posterior.mean + beta * np.sqrt(np.maximum(d, 0))
            pool = np.sort(np.argsort(-ucb, kind="stable")[:max(2, ceil(top_fraction * self.n))])
        else:
            pool = np.arange(self.n)
        a, b = np.triu_indices(len(pool), 1)
        a, b = pool[a], pool[b]
        var = d[a] + d[b] - 2 * covariance[a, b]
        var[self.asked[self.pair_indices(a, b)]] = -np.inf
        best = int(np.argmax(var))
        if not np.isfinite(var[best]):
            return self.ucb_pair(model, beta) if top_fraction < 1 else None
        return a[best], b[best]

    def modes_pair(self, model, draws, radius, recent, beta):
        """Compare the liked areas the posterior believes in, two at a time.

        Each draw's argmax is a winner. Winners are clustered greedily (by win count) within
        radius x the median distance between voices. The two clusters with the most win mass
        that no recent comparison has linked are paired, via their most frequent winners.
        If every pair of areas was compared recently, or there is only one, the leading
        area's winner meets the most promising voice outside all known areas (UCB of the
        difference)."""
        posterior = model.posterior
        distance, median = self.distance()
        reach = radius * median
        winners = self.draws(model, draws).argmax(axis=1)
        wins = np.bincount(winners, minlength=self.n)
        won = np.flatnonzero(wins)
        won = won[np.lexsort((-posterior.mean[won], -wins[won]))]
        reps, members, mass = [], [], []
        for voice in won:
            if reps:
                gaps = distance[voice, reps]
                nearest = int(np.argmin(gaps))
                if gaps[nearest] <= reach:
                    members[nearest].append(int(voice))
                    mass[nearest] += wins[voice]
                    continue
            reps.append(int(voice))
            members.append([int(voice)])
            mass.append(wins[voice])
        order = np.argsort(-np.array(mass), kind="stable")
        reps = [reps[k] for k in order]
        members = [members[k] for k in order]
        mass = [mass[k] for k in order]
        latest = self.history[-recent:] if recent else []
        couples = sorted(((a, b) for a in range(len(reps)) for b in range(a + 1, len(reps))),
                         key=lambda pair: -mass[pair[0]] * mass[pair[1]])
        for a, b in couples:
            near_a, near_b = distance[reps[a]] <= reach, distance[reps[b]] <= reach
            if any((near_a[x] and near_b[y]) or (near_a[y] and near_b[x]) for x, y in latest):
                continue
            for x in members[a]:
                for y in members[b]:
                    if not self.was_asked(x, y):
                        return x, y
        leader = reps[0]
        allowed = self.partners(leader)
        outside = allowed & (distance[reps].min(axis=0) > reach)
        if outside.any():
            return leader, int(np.argmax(self.difference_ucb(posterior, leader, beta, outside)))
        return self.ucb_pair(model, beta)

    RULE_METHODS = {
        "thompson": thompson_pair,
        "top-two-thompson": top_two_pair,
        "thompson-vs-best": thompson_vs_best_pair,
        "maxinfo": maxinfo_pair,
        "ucb": ucb_pair,
        "maxvar": maxvar_pair,
        "modes": modes_pair,
    }


def binary_entropy(p):
    return (entr(p) + entr(1 - p)) / np.log(2)


def bald(m, var):
    """Expected information about the taste from one answer (Houlsby et al. 2011), in bits."""
    p = ndtr(m / np.sqrt(1 + var))
    entropy = binary_entropy(p)
    expected = BALD_C / np.sqrt(var + BALD_C ** 2) * np.exp(-m * m / (2 * (var + BALD_C ** 2)))
    return entropy - expected
