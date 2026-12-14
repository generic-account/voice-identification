"""How the next pair is chosen. Each strategy pairs a selection rule with a model family.

Rules only use the posterior interface: `mean`, `covariance()`, `pair_variance(first, second)`,
`choice_probability(first, second)`, `sample(rng, prior_root)` and `model.prior_root()`, plus an
optional `lapse` and batched `sample_many(rng, prior_root, count)`. A posterior may be a mixture,
so no rule reaches into the Laplace internals.

BALD and EUBO score every possible pair of the 857 voices (about 367,000) each trial, with an
exact bound that skips pairs that cannot win. A share of exploration pairs (epsilon) guards
against a wrong model steering the search.

Rule knobs live in `rule_options[<rule>]`, so a mix can give each of its rules its own
settings. KNOBS lists every knob with its default; unknown keys, and knobs or options that
cannot take effect, are rejected.
"""

import json
from dataclasses import dataclass, field, fields
from math import ceil, isfinite
from pathlib import Path

import numpy as np

from scipy.sparse import csr_matrix
from scipy.special import entr, ndtr

from . import model as model_module
from .model import MODEL_LAPSE

BALD_C = np.sqrt(np.pi * np.log(2) / 2)
PAIR_RULES = ("random", "coverage", "bald", "thompson", "eubo", "top-two-thompson",
              "thompson-vs-best", "maxinfo", "ucb", "maxvar", "modes", "topk-info")
RULES = (*PAIR_RULES, "hybrid", "mix")
EXPLORE = ("random", "coverage")
CONDITIONS = ("value", "cluster")
RETRIES = 20       # posterior draws tried before a Thompson rule settles for the best allowed voice
EXACT_POOL = 2000  # best_pair scores this many pairs by bound before checking the rest
MIN_GROUP = 8      # maxinfo: fewest draws behind each value bin or area it conditions on
POOL_BETA = 2.0    # maxinfo: optimism of the upper bound that orders voices with equal wins
TOPK_PAIR_BATCH = 256   # limit the size of the per-voice entropy arrays
BOUND_SLACK = 1e-3  # lapse-aware BALD bound margin: the approximation can peak just off m = 0
DEFAULT_MODEL_FAMILIES = {"item", "ideal", "quad", "gp"}
MODEL_FAMILIES = frozenset(getattr(model_module, "FAMILIES", None)
                           or getattr(model_module, "MODEL_FAMILIES", None)
                           or DEFAULT_MODEL_FAMILIES)


class Knob:
    def __init__(self, default, check, text):
        self.default, self.check, self.text = default, check, text


def number(value):
    return type(value) in (int, float) and isfinite(value)


def integer(minimum):
    return lambda value: type(value) is int and value >= minimum, f"an integer ≥ {minimum}"


def one_of(choices):
    return lambda value: value in choices, f"one of {', '.join(choices)}"


POSITIVE = (lambda value: number(value) and value > 0, "a positive number")
NONNEGATIVE = (lambda value: number(value) and value >= 0, "a nonnegative number")
PROBABILITY = (lambda value: number(value) and 0 <= value <= 1, "a number from 0 to 1")
FRACTION = (lambda value: number(value) and 0 < value <= 1, "a number in (0, 1]")
OPTIONAL_K = (lambda value: value is None or (type(value) is int and value >= 1),
              "null or an integer ≥ 1")

KNOBS = {
    # temperature scales each draw's deviation from the posterior mean; draws > 1 picks the
    # second voice as the one that most often beats the first over that many draws.
    "thompson": {"temperature": Knob(1.0, *POSITIVE), "draws": Knob(1, *integer(1))},
    # beta: chance of keeping the first draw's winner as the leader (Russo 2016).
    "top-two-thompson": {"beta": Knob(0.5, *PROBABILITY), "temperature": Knob(1.0, *POSITIVE)},
    # k: leader drawn uniformly from the top k by posterior mean.
    "thompson-vs-best": {"k": Knob(1, *integer(1)), "temperature": Knob(1.0, *POSITIVE)},
    # k: at least one voice of the pair is in the top k by posterior mean (None: no limit).
    "eubo": {"k": Knob(None, *OPTIONAL_K)},
    # condition: what "the best" means. cluster: the area the best voice is in (draw winners
    # clustered at radius x the median voice distance, as in modes); value: the best value f*
    # (MES-style, quantile bins of f*). radius only applies to cluster.
    "maxinfo": {"draws": Knob(64, *integer(2 * MIN_GROUP)), "candidates": Knob(32, *integer(2)),
                "condition": Knob("cluster", *one_of(CONDITIONS)), "radius": Knob(1.0, *POSITIVE)},
    "topk-info": {"k": Knob(10, *integer(1)), "draws": Knob(256, *integer(2)),
                  "candidates": Knob(60, *integer(2))},
    "ucb": {"beta": Knob(2.0, *NONNEGATIVE)},
    # top_fraction: only pairs among the top share of voices by mean + beta * sd.
    "maxvar": {"top_fraction": Knob(1.0, *FRACTION), "beta": Knob(2.0, *NONNEGATIVE)},
    # radius in units of the median distance between voices (in 10 PCs, nearest neighbours sit
    # at about 0.4 x median, so clusters only form from about 0.7); recent: how many of the
    # latest comparisons count as having compared two areas; beta: optimism when looking for
    # new areas.
    "modes": {"draws": Knob(64, *integer(2)), "radius": Knob(1.0, *POSITIVE),
              "recent": Knob(10, *integer(0)), "beta": Knob(2.0, *NONNEGATIVE)},
}


def dead_knobs(rule, given, knobs):
    """Knobs that were set but cannot change what the rule does."""
    if rule == "maxvar" and knobs["top_fraction"] == 1 and "beta" in given:
        return "maxvar beta only applies when top_fraction < 1"
    if rule == "maxinfo" and knobs["condition"] != "cluster" and "radius" in given:
        return "maxinfo radius only applies with condition cluster"
    return None


GLOBAL_OPTIONS = {"warmup", "mix", "schedule", "explore", "epsilon_decay"}
DEFAULT_WARMUP = 40


@dataclass(frozen=True)
class Strategy:
    name: str
    model: str          # kernel family, see model.py
    rule: str
    epsilon: float = 0.15
    warmup: int = DEFAULT_WARMUP   # hybrid and mix: BALD trials before the rule proper
    model_options: dict = field(default_factory=dict)
    rule_options: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("strategy name must be a nonempty string")
        if self.model not in MODEL_FAMILIES:
            raise ValueError(f"unknown model family {self.model!r}; known: {', '.join(sorted(MODEL_FAMILIES))}")
        if self.rule not in RULES:
            raise ValueError(f"unknown rule {self.rule!r}")
        if not number(self.epsilon) or not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon must be between 0 and 1")
        if not isinstance(self.model_options, dict):
            raise ValueError("model_options must be an object")
        options = self.rule_options
        check_keys(options, GLOBAL_OPTIONS | KNOBS.keys(), "rule_options")
        warmup = options.get("warmup", self.warmup)
        if type(warmup) is not int or warmup < 0 or type(self.warmup) is not int or self.warmup < 0:
            raise ValueError("warmup must be a nonnegative integer")
        if "warmup" in options and self.warmup != DEFAULT_WARMUP:
            raise ValueError("set warmup either as a field or in rule_options, not both")
        schedule = options.get("schedule", [])
        if not isinstance(schedule, list):
            raise ValueError("schedule must be a list of stages")
        previous = -1
        for stage in schedule:
            check_keys(stage, {"start", "rule"}, "schedule stage")
            start, rule = stage.get("start"), stage.get("rule")
            if type(start) is not int or start <= previous or rule not in RULES:
                raise ValueError("schedule needs increasing nonnegative starts and valid rules")
            previous = start
        active = {rule for _, _, rule in stages(self)}
        if "mix" in active:
            mix = options.get("mix")
            check_keys(mix, set(PAIR_RULES), "mix")
            if not mix or not all(number(weight) and weight > 0 for weight in mix.values()):
                raise ValueError("mix weights must be positive numbers (leave a rule out instead of weight 0)")
        elif "mix" in options:
            raise ValueError(f"mix weights are set but strategy {self.name!r} never uses the mix rule")
        if ("warmup" in options or self.warmup != DEFAULT_WARMUP) and not active & {"mix", "hybrid"}:
            raise ValueError("warmup only applies to the mix and hybrid rules")
        if options.get("explore", "random") not in EXPLORE:
            raise ValueError(f"explore must be one of {', '.join(EXPLORE)}")
        decay = options.get("epsilon_decay", 1)
        if not number(decay) or not 0 < decay <= 1:
            raise ValueError("epsilon_decay must be in (0, 1]")
        if {"explore", "epsilon_decay"} & options.keys() and not explores(self):
            raise ValueError("explore and epsilon_decay need epsilon > 0 and a rule other than random or coverage")
        used = rules_used(self)
        for rule in KNOBS.keys() & options.keys():
            if rule not in used:
                raise ValueError(f"rule_options.{rule} is set but strategy {self.name!r} never uses {rule}")
            given = options[rule]
            check_keys(given, KNOBS[rule].keys(), f"{rule} option")
            for key, value in given.items():
                knob = KNOBS[rule][key]
                if not knob.check(value):
                    raise ValueError(f"{rule} option {key} must be {knob.text}, got {value!r}")
            knobs = {key: knob.default for key, knob in KNOBS[rule].items()} | given
            if problem := dead_knobs(rule, given, knobs):
                raise ValueError(problem)


def stages(strategy):
    """(start, end, rule) for each part of a session; end is None for the last part. A base rule
    replaced by a schedule stage at trial 0 is left out."""
    schedule = strategy.rule_options.get("schedule", [])
    starts = [0, *(stage["start"] for stage in schedule)]
    rules = [strategy.rule, *(stage["rule"] for stage in schedule)]
    ends = [*starts[1:], None]
    return [(start, end, rule) for start, end, rule in zip(starts, ends, rules)
            if end is None or start < end]


def explores(strategy):
    """Whether epsilon exploration can ever happen (random and coverage never explore)."""
    return strategy.epsilon > 0 and any(rule not in EXPLORE for _, _, rule in stages(strategy))


def rules_used(strategy):
    """Every pair rule a strategy can reach, including warmups, cycles and exploration."""
    options = strategy.rule_options
    warmup = options.get("warmup", strategy.warmup)
    rules = set()
    for start, end, rule in stages(strategy):
        if rule in ("mix", "hybrid") and start < warmup:
            rules.add("bald")
        if rule == "mix":
            if end is None or end > warmup:
                rules |= set(options.get("mix", {}))
        elif rule == "hybrid":
            if end is None or end > warmup:
                rules |= {"bald", "thompson", "eubo"}
        else:
            rules.add(rule)
    if explores(strategy):
        rules.add(options.get("explore", "random"))
    return rules


def needs_points(strategy):
    """modes and area-conditioned maxinfo cluster voices in PC space."""
    used = rules_used(strategy)
    condition = strategy.rule_options.get("maxinfo", {}).get("condition", KNOBS["maxinfo"]["condition"].default)
    return "modes" in used or ("maxinfo" in used and condition == "cluster")


def check_keys(options, allowed, label):
    if not isinstance(options, dict):
        raise ValueError(f"{label} must be an object")
    unknown = options.keys() - allowed
    if unknown:
        raise ValueError(f"unknown {label} keys: {', '.join(sorted(unknown))}")


def builtin(strategy):
    """Mark an archived pilot strategy. The mark is an instance attribute, not a field, so it
    survives pickling to workers but never enters configs, equality or result rows, and a
    config that reuses a built-in name is not legacy."""
    object.__setattr__(strategy, "_builtin", True)
    return strategy


STRATEGIES = {s.name: builtin(s) for s in [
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
    """Chooses pairs for one session. `points` (voices x components) is needed by `modes` and
    by `maxinfo` with condition cluster."""

    def __init__(self, strategy, n, rng, points=None):
        self.strategy, self.n, self.rng = strategy, n, rng
        options = strategy.rule_options
        self.warmup = options.get("warmup", strategy.warmup)
        self.schedule = options.get("schedule", [])
        self.explore = options.get("explore", "random")
        self.decay = options.get("epsilon_decay", 1)
        self.knobs = {rule: {key: knob.default for key, knob in knobs.items()} | options.get(rule, {})
                      for rule, knobs in KNOBS.items()}
        # Only the archived pilot strategies keep the pilot's Thompson order and fallback,
        # coverage order and lapse-free BALD.
        self.legacy = getattr(strategy, "_builtin", False)
        if "mix" in options:
            self.mix_rules = sorted(options["mix"])
            weights = np.array([options["mix"][rule] for rule in self.mix_rules], dtype=float)
            self.mix_probabilities = weights / weights.sum()
        if points is None and needs_points(strategy):
            raise ValueError("this strategy clusters voices and needs their coordinates (points)")
        if points is not None and len(points) != n:
            raise ValueError(f"points has {len(points)} rows for {n} voices")
        self.points = None if points is None else np.asarray(points, dtype=float)
        self._distance = None
        self._model = self._root = self._covariance = None
        # Each unordered pair once: i < j, flattened.
        self.pair_i, self.pair_j = np.triu_indices(n, 1)
        self.flat = self.pair_i * n + self.pair_j   # positions in a raveled n x n matrix
        self.asked = np.zeros(len(self.pair_i), dtype=bool)
        self.seen = np.zeros(n, dtype=int)
        self.history = []
        self.blocked = set()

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

    def block(self, voice):
        """Exclude every pair with this voice without recording an exposure, as in web History."""
        self.blocked.add(voice)
        others = np.flatnonzero(np.arange(self.n) != voice)
        self.asked[self.pair_indices(voice, others)] = True

    def epsilon_at(self, trial):
        """Exploration chance at a zero-based comparison index: epsilon * decay ** trial. The
        count starts at trial 0 and includes warmup trials, which explore like any other."""
        return self.strategy.epsilon if self.decay == 1 else self.strategy.epsilon * self.decay ** trial

    def next_pair(self, model, trial):
        if self.n < 2:
            return None
        self._model, self._root, self._covariance = model, None, None   # per-pick caches
        rule = self.strategy.rule
        for stage in self.schedule:
            if trial < stage["start"]:
                break
            rule = stage["rule"]
        if rule not in EXPLORE and self.rng.random() < self.epsilon_at(trial):
            rule = self.explore
        if rule == "hybrid":
            rule = "bald" if trial < self.warmup else ["thompson", "eubo", "bald"][trial % 3]
        elif rule == "mix":
            rule = "bald" if trial < self.warmup else \
                str(self.rng.choice(self.mix_rules, p=self.mix_probabilities))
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

    def prior_root(self):
        """model.prior_root(), fetched once per pick (a mixture may factor one per component)."""
        if self._root is None:
            self._root = self._model.prior_root()
        return self._root

    def covariance(self, posterior):
        """posterior.covariance(), computed once per pick."""
        if self._covariance is None:
            self._covariance = posterior.covariance()
        return self._covariance

    def lapse(self):
        """The model's lapse: from the posterior, then the model, else the fixed MODEL_LAPSE."""
        for source in (getattr(self._model, "posterior", None), self._model):
            value = getattr(source, "lapse", None)
            if value is not None:
                return float(value)
        return MODEL_LAPSE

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
        f = posterior.sample(self.rng, self.prior_root())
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
        return np.sqrt(np.maximum(np.diag(self.covariance(posterior)), 0))

    def difference_ucb(self, posterior, leader, beta, allowed):
        """mean_j - mean_leader + beta * sd(f_j - f_leader), over allowed voices."""
        others = np.arange(self.n)
        var = posterior.pair_variance(np.full(self.n, leader), others)
        score = posterior.mean - posterior.mean[leader] + beta * np.sqrt(np.maximum(var, 0))
        return np.where(allowed, score, -np.inf)

    def distance(self):
        if self._distance is None:
            x = self.points
            squared = (x * x).sum(axis=1)
            d = np.sqrt(np.maximum(squared[:, None] + squared[None, :] - 2 * x @ x.T, 0))
            self._distance = d, float(np.median(d[np.triu_indices(len(d), 1)]))
        return self._distance

    def areas(self, winners, mean, reach):
        """Greedy clusters of draw winners: voices in order of wins (then mean) join the
        nearest existing area within `reach` of its first voice, or start a new one.
        Returns (first voice, members, win mass) per area, by mass, and each voice's area."""
        wins = np.bincount(winners, minlength=self.n)
        won = np.flatnonzero(wins)
        won = won[np.lexsort((-mean[won], -wins[won]))]
        distance, _ = self.distance()
        reps, members, mass = [], [], []
        area = np.full(self.n, -1)
        for voice in won:
            if reps:
                gaps = distance[voice, reps]
                nearest = int(np.argmin(gaps))
                if gaps[nearest] <= reach:
                    members[nearest].append(int(voice))
                    mass[nearest] += int(wins[voice])
                    area[voice] = nearest
                    continue
            area[voice] = len(reps)
            reps.append(int(voice))
            members.append([int(voice)])
            mass.append(int(wins[voice]))
        order = np.argsort(-np.array(mass), kind="stable")
        rank = np.empty(len(order), dtype=int)
        rank[order] = np.arange(len(order))
        area[won] = rank[area[won]]
        return [reps[k] for k in order], [members[k] for k in order], [mass[k] for k in order], area

    # -- pair rules ------------------------------------------------------------------------

    def random_pair(self):
        if self.blocked:
            pairs = np.flatnonzero(~self.asked)
            if len(pairs):
                index = self.rng.choice(pairs)
                return self.ordered(self.pair_i[index], self.pair_j[index])
            return None
        if self.asked.all():
            return None
        while True:
            i, j = self.rng.choice(self.n, size=2, replace=False)
            if not self.was_asked(i, j):
                return int(i), int(j)

    def coverage_pair(self):
        """Least-heard voices first, never repeating a pair, random among ties. Presentation
        order is random too, except in the archived built-ins (less-heard voice first)."""
        order = np.lexsort((self.rng.random(self.n), self.seen))
        first = order[0]
        for second in order[1:]:
            if not self.was_asked(first, second):
                return (int(first), int(second)) if self.legacy else self.ordered(first, second)
        return self.random_pair()

    def best_pair(self, posterior, rule, top=None):
        """Highest-scoring unasked pair. Exact, but only scores pairs that could still win:
        each rule has a cheap upper bound, and pairs whose bound is below the best score
        found so far are skipped. With `top`, EUBO only considers pairs that include one of
        the `top` voices with the highest posterior mean. BALD uses the model's lapse, except
        in the archived built-ins (lapse-free, as in the pilot)."""
        covariance = self.covariance(posterior)
        d = np.diag(covariance)
        i, j = self.pair_i, self.pair_j
        var = np.maximum((d[:, None] + d[None, :] - 2 * covariance).take(self.flat), 1e-12)
        mean = posterior.mean
        lapse = 0.0 if self.legacy or rule != "bald" else self.lapse()
        if rule == "bald":
            if lapse:
                bound = bald_bound(var, lapse)
            else:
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
                return bald(m, var[k], lapse)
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
        root = self.prior_root()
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

    def maxinfo_pair(self, model, draws, candidates, condition, radius):
        """Expected information about the best voice, from posterior draws (MES/JES-style).

        Each of S draws gives P(first chosen | draw) for every candidate pair through the
        probit likelihood with the model's lapse. The score is I(answer; Z) =
        H[y] - sum_z p(z) H[y | z], where Z groups the draws: by the area its winner lies in
        (condition cluster; when the draws agree on one area, by value instead), or by
        quantile bin of the draw's best value f* (condition value). Every group holds at
        least MIN_GROUP draws, and the plug-in estimate is jackknife-corrected, so a pair's
        score does not grow with its own variance the way BALD's does. Conditioning on the
        exact winner is not offered: with hundreds of plausible winners most draws win alone,
        and that estimate collapses to BALD.

        Candidates: voices by number of wins, then by mean + 2 sd (from the draws), then at
        random."""
        posterior = model.posterior
        f = self.draws(model, draws)
        wins = np.bincount(f.argmax(axis=1), minlength=self.n)
        pool = self.candidates(wins, posterior.mean + POOL_BETA * f.std(axis=0), candidates)
        a, b = np.triu_indices(len(pool), 1)
        a, b = pool[a], pool[b]
        keep = ~self.asked[self.pair_indices(a, b)]
        a, b = a[keep], b[keep]
        if not len(a):
            return self.ucb_pair(model, beta=KNOBS["ucb"]["beta"].default)
        lapse = self.lapse()
        likelihood = lapse / 2 + (1 - lapse) * ndtr(f[:, a] - f[:, b])   # S x P
        groups = None
        if condition == "cluster":
            groups = self.area_groups(f, posterior.mean, radius)
        if groups is None:
            groups = value_groups(f)
        info = information(likelihood, groups)
        if info.max() <= 1e-9:   # the draws agree on what is best: refine the top instead
            info = bald(posterior.mean[a] - posterior.mean[b], posterior.pair_variance(a, b), lapse)
        best = int(np.argmax(info))
        return a[best], b[best]

    def candidates(self, wins, upper, size):
        """The `size` voices with the most wins, then the highest upper bound, then at random
        (so equal voices are not taken by index or by the mean leader)."""
        return np.lexsort((self.rng.random(self.n), -upper, -wins))[:size]

    def topk_info_pair(self, model, k, draws, candidates):
        """Choose the pair with the largest estimated drop in summed membership entropy."""
        eligible = np.array([i for i in range(self.n) if i not in self.blocked], dtype=int)
        if len(eligible) < 2:
            return None
        posterior = model.posterior
        if hasattr(posterior, "sample_many"):
            f, lapses = posterior.sample_many(self.rng, self.prior_root(), draws)
            lapse = lapses[:, None]
        else:
            f, lapse = self.draws(model, draws), self.lapse()
        f = f[:, eligible]
        k = min(k, len(eligible))
        top = np.argpartition(-f, k - 1, axis=1)[:, :k]
        membership = np.zeros(f.shape, dtype=bool)
        membership[np.arange(draws)[:, None], top] = True
        counts = membership.sum(axis=0)

        # Reserve a quarter of the pool for high-UCB voices even if they rarely made the top k.
        # The rest are ranked by membership count, with UCB and a seeded draw for ties.
        size = min(candidates, len(eligible))
        upper = posterior.mean[eligible] + POOL_BETA * f.std(axis=0)
        tie = self.rng.random(len(eligible))
        members = np.lexsort((tie, -upper, -counts))[:size - size // 4]
        remaining = np.ones(len(eligible), dtype=bool)
        remaining[members] = False
        by_upper = np.lexsort((tie, -upper))
        pool = np.concatenate((members, by_upper[remaining[by_upper]][:size // 4]))
        a, b = np.triu_indices(len(pool), 1)
        a, b = pool[a], pool[b]
        keep = ~self.asked[self.pair_indices(eligible[a], eligible[b])]
        a, b = a[keep], b[keep]
        if not len(a):
            return self.ucb_pair(model, beta=KNOBS["ucb"]["beta"].default)

        uncertain = (counts > 0) & (counts < draws)
        info = np.zeros(len(a))
        if uncertain.any():
            # Each draw has only k members. Keep the indicator matrix sparse for the pair batches.
            members_by_voice = csr_matrix(membership[:, uncertain].T, dtype=float)
            uncertain_counts = counts[uncertain]
            for start in range(0, len(a), TOPK_PAIR_BATCH):
                block = slice(start, start + TOPK_PAIR_BATCH)
                # The latent difference already has the unit-noise scale of the model's probit.
                likelihood = lapse / 2 + (1 - lapse) * ndtr(f[:, a[block]] - f[:, b[block]])
                info[block] = membership_information(likelihood, members_by_voice, uncertain_counts)
        a, b = eligible[a], eligible[b]
        if info.max() <= 1e-9:
            info = bald(posterior.mean[a] - posterior.mean[b], posterior.pair_variance(a, b),
                        self.lapse())
        best = int(np.argmax(info))
        return a[best], b[best]

    def area_groups(self, f, mean, radius):
        """Each draw's group is the area of its winner. Areas with fewer than MIN_GROUP wins
        join the nearest larger area; None if fewer than two areas remain."""
        winners = f.argmax(axis=1)
        distance, median = self.distance()
        reps, _, mass, area = self.areas(winners, mean, radius * median)
        mass = np.array(mass)
        large = np.flatnonzero(mass >= MIN_GROUP)
        if len(large) < 2:
            return None
        target = np.arange(len(reps))
        for k in np.flatnonzero(mass < MIN_GROUP):
            target[k] = large[np.argmin(distance[reps[k], np.array(reps)[large]])]
        return target[area[winners]]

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
        covariance = self.covariance(posterior)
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
        radius x the median distance between voices. Among pairs of areas that no recent
        comparison has linked, the one with the largest product of win mass is paired, via
        their most frequent winners. If every pair of areas was compared recently, or there
        is only one, the leading area's winner meets the most promising voice outside all
        known areas (UCB of the difference)."""
        posterior = model.posterior
        distance, median = self.distance()
        reach = radius * median
        winners = self.draws(model, draws).argmax(axis=1)
        reps, members, mass, _ = self.areas(winners, posterior.mean, reach)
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
        return self.outside_pair(model, reps, reach, beta)

    def outside_pair(self, model, reps, reach, beta):
        """The leading area's winner against the best UCB voice outside every known area."""
        distance, _ = self.distance()
        leader = reps[0]
        allowed = self.partners(leader)
        outside = allowed & (distance[reps].min(axis=0) > reach)
        if outside.any():
            return leader, int(np.argmax(self.difference_ucb(model.posterior, leader, beta, outside)))
        return self.ucb_pair(model, beta)

    RULE_METHODS = {
        "thompson": thompson_pair,
        "top-two-thompson": top_two_pair,
        "thompson-vs-best": thompson_vs_best_pair,
        "maxinfo": maxinfo_pair,
        "topk-info": topk_info_pair,
        "ucb": ucb_pair,
        "maxvar": maxvar_pair,
        "modes": modes_pair,
    }


def binary_entropy(p):
    return (entr(p) + entr(1 - p)) / np.log(2)


def membership_information(likelihood, members_by_voice, counts):
    """Bias-corrected sum of I(answer; voice in top k), in bits for each pair.

    By symmetry of mutual information this is the expected drop in summed membership entropy.
    Conditional on the draw likelihoods and each voice's membership count, the null makes its
    members a uniform subset. The second-order entropy expansion gives the same bias for any
    count, var(likelihood) / (2 * (draws - 1) * mean * (1 - mean) * ln(2)). A group of size one
    has no within-group variance estimate for a jackknife, and its entropy expansion is least
    accurate. Average over its possible draws to subtract the exact null bias in that case.
    """
    draws = len(likelihood)
    total = likelihood.sum(axis=0)
    inside = members_by_voice @ likelihood
    outside_counts = draws - counts

    def weighted_entropy(sums, sizes):
        # Use NumPy's vectorized log and keep log(0) finite before multiplying by zero.
        p = np.clip(sums / sizes[:, None], 0, 1)
        q = 1 - p
        tiny = np.finfo(p.dtype).tiny
        return sizes @ (-p * np.log2(np.maximum(p, tiny)) - q * np.log2(np.maximum(q, tiny)))

    mean = total / draws
    entropy = binary_entropy(mean)
    conditional = weighted_entropy(inside, counts) + weighted_entropy(total - inside, outside_counts)
    answer_variance = mean * (1 - mean)
    null_bias = np.divide(likelihood.var(axis=0), 2 * (draws - 1) * np.log(2) * answer_variance,
                          out=np.zeros_like(mean), where=answer_variance > 0)
    singletons = np.count_nonzero((counts == 1) | (outside_counts == 1))
    bias = (len(counts) - singletons) * null_bias
    if singletons:
        rest = binary_entropy(np.clip((total - likelihood) / (draws - 1), 0, 1))
        singleton_entropy = (binary_entropy(likelihood) + (draws - 1) * rest).mean(axis=0) / draws
        bias += singletons * (entropy - singleton_entropy)
    # Keep signed estimates so averaging under the null does not reintroduce a positive bias.
    return len(counts) * entropy - conditional / draws - bias


def value_groups(f):
    """Quantile bins of each draw's best value f*, at least MIN_GROUP draws per bin."""
    count = len(f)
    bins = max(1, count // MIN_GROUP)
    groups = np.empty(count, dtype=int)
    groups[np.argsort(f.max(axis=1), kind="stable")] = np.arange(count) * bins // count
    return groups


def information(likelihood, groups):
    """Jackknife-corrected plug-in estimate of I(y; group), in bits, for each pair.

    likelihood: S x P, P(first chosen | draw s); groups: the group of each draw. The plug-in
    H[mean of likelihoods] - sum_g p(g) H[group mean] is biased upward by about the
    within-group variance over the group size; the leave-one-draw-out jackknife removes the
    leading term."""
    count = len(groups)
    labels, group = np.unique(groups, return_inverse=True)
    one_hot = np.zeros((len(labels), count))
    one_hot[group, np.arange(count)] = 1
    size = one_hot.sum(axis=1)
    sums = one_hot @ likelihood                                       # G x P
    total = likelihood.sum(axis=0)
    within = binary_entropy(sums / size[:, None])                     # G x P
    weighted = size @ within                                          # P
    plug_in = binary_entropy(total / count) - weighted / count
    own = size[group][:, None]                                        # S x 1
    left = np.clip((sums[group] - likelihood) / np.maximum(own - 1, 1), 0, 1)
    loo_within = np.where(own > 1, binary_entropy(left), 0.0)
    loo = (binary_entropy(np.clip((total - likelihood) / (count - 1), 0, 1))
           - (weighted - own * within[group] + (own - 1) * loo_within) / (count - 1))
    return count * plug_in - (count - 1) * loo.mean(axis=0)


def bald(m, var, lapse=0.0):
    """Expected information about the taste from one answer, in bits (Houlsby et al. 2011),
    for a difference with mean m and variance var.

    With a lapse, P(first | g) = lapse/2 + (1 - lapse) Phi(g). The answer entropy given g is
    approximated by h0 + (1 - h0) exp(-g^2 / 2c^2), with h0 = h(lapse/2) its floor and c
    matched to its curvature at g = 0; at lapse 0 this is Houlsby's approximation. Against
    80-node quadrature the error is at most 0.09 bits (Houlsby's own is 0.11), and the top
    200 of 20,000 random pairs match the exact ranking 199/200 at lapse 0.04 (lapse-free
    BALD: 192) and 200/200 at 0.2 (lapse-free: 181)."""
    if not lapse:
        p = ndtr(m / np.sqrt(1 + var))
        expected = BALD_C / np.sqrt(var + BALD_C ** 2) * np.exp(-m * m / (2 * (var + BALD_C ** 2)))
        return binary_entropy(p) - expected
    floor, c2 = lapse_shape(lapse)
    p = lapse / 2 + (1 - lapse) * ndtr(m / np.sqrt(1 + var))
    expected = floor + (1 - floor) * np.sqrt(c2 / (var + c2)) * np.exp(-m * m / (2 * (var + c2)))
    return binary_entropy(p) - expected


def bald_bound(var, lapse):
    """Upper bound on bald(m, var, lapse) over m: its value at m = 0, where the answer entropy
    is 1 bit, plus a small margin (with a lapse above about 0.15 the approximation can peak
    up to 0.001 bits away from m = 0)."""
    floor, c2 = lapse_shape(lapse)
    return 1 - floor - (1 - floor) * np.sqrt(c2 / (var + c2)) + BOUND_SLACK


def lapse_shape(lapse):
    floor = float(binary_entropy(lapse / 2))
    return floor, BALD_C ** 2 * (1 - floor) / (1 - lapse) ** 2
