import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
import pickle
import unittest
from pathlib import Path
from dataclasses import asdict
from tempfile import TemporaryDirectory

import numpy as np

from bench.model import MODEL_LAPSE, Kernels, MixturePosterior, Model
from bench.strategies import (BALD_C, KNOBS, MIN_GROUP, STRATEGIES, Selector, Strategy, bald, bald_bound,
                              binary_entropy, information, load_strategies, membership_information,
                              rules_used, value_groups)
from scipy.special import ndtr

NEW_RULES = {
    "thompson": [{}, {"temperature": 1.5}, {"draws": 4}, {"temperature": 0.7, "draws": 3}],
    "top-two-thompson": [{}, {"beta": 0}, {"beta": 1, "temperature": 2.0}],
    "thompson-vs-best": [{}, {"k": 3}, {"k": 5, "temperature": 0.5}],
    "maxinfo": [{}, {"draws": 16, "candidates": 6, "condition": "value"}, {"condition": "value"},
                {"condition": "cluster", "radius": 0.5, "draws": 24, "candidates": 8}],
    "topk-info": [{"k": 3, "draws": 16, "candidates": 6}, {"k": 20, "draws": 24}],
    "ucb": [{}, {"beta": 0}, {"beta": 3.5}],
    "maxvar": [{}, {"top_fraction": 0.3}, {"top_fraction": 0.05, "beta": 0}],
    "modes": [{}, {"draws": 16, "radius": 0.2, "recent": 0}, {"radius": 2.0, "recent": 30, "beta": 0}],
    "eubo": [{"k": 1}, {"k": 4}],
}


class Mixture:
    """Two Laplace posteriors as an equal mixture: only the public interface is offered."""

    def __init__(self, parts):
        self.parts = parts
        self.mean = np.mean([p.mean for p in parts], axis=0)

    def covariance(self):
        return np.mean([p.covariance() + np.outer(p.mean, p.mean) for p in self.parts],
                       axis=0) - np.outer(self.mean, self.mean)

    def pair_variance(self, first, second):
        c = self.covariance()
        return np.maximum(c[first, first] + c[second, second] - 2 * c[first, second], 1e-12)

    def choice_probability(self, first, second):
        m = self.mean[first] - self.mean[second]
        return MODEL_LAPSE / 2 + (1 - MODEL_LAPSE) * ndtr(m / np.sqrt(1 + self.pair_variance(first, second)))

    def sample(self, rng, roots):
        k = int(rng.integers(len(self.parts)))
        return self.parts[k].sample(rng, roots[k])


class MixtureModel:
    def __init__(self, models):
        self.models = models
        self.posterior = Mixture([m.posterior for m in models])

    def prior_root(self):
        return [m.prior_root() for m in self.models]

    def add(self, first, second, chose_first):
        for m in self.models:
            m.add(first, second, chose_first)
        self.posterior = Mixture([m.posterior for m in self.models])


def make_points(n, seed=5):
    return np.random.default_rng(seed).normal(size=(n, 4))


def make_model(points, comparisons=12, mixture=False, seed=1):
    kernels = Kernels(points)
    models = [Model(kernels, "gp")]
    if mixture:
        other = Model(kernels, "gp")
        other.set_hyper(dict(scale=2.0, length=0.35, nugget=0.35))
        other.posterior = type(other.posterior)(other.K, other.KA, *other.arrays())
        models.append(other)
    model = MixtureModel(models) if mixture else models[0]
    rng = np.random.default_rng(seed)
    taste = points[:, 0] - points[:, 1] ** 2
    for _ in range(comparisons):
        i, j = rng.choice(len(points), size=2, replace=False)
        model.add(int(i), int(j), bool(taste[i] + rng.normal() > taste[j]))
    return model


def strategy_for(rule, knobs, epsilon=0.0, **options):
    return Strategy(f"{rule}-{json.dumps(knobs, sort_keys=True)}", "gp", rule, epsilon=epsilon,
                    rule_options={rule: knobs, **options} if knobs else options)


def play(strategy, points, model, trials, seed=3, start=0):
    selector = Selector(strategy, len(points), np.random.default_rng(seed), points=points)
    pairs = []
    for trial in range(start, start + trials):
        i, j = selector.next_pair(model, trial)
        pairs.append((i, j))
        if not (0 <= i < len(points) and 0 <= j < len(points) and i != j):
            raise AssertionError(f"invalid pair {(i, j)}")
        if selector.was_asked(i, j):
            raise AssertionError(f"repeated pair {(i, j)} at trial {trial}")
        selector.record(i, j)
    return pairs


class NewRulesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points = make_points(40)
        cls.model = make_model(cls.points)
        cls.mixture = make_model(cls.points, mixture=True)

    def test_rules_return_valid_unasked_pairs_and_are_deterministic(self):
        for rule, settings in NEW_RULES.items():
            for knobs in settings:
                for label, model in (("laplace", self.model), ("mixture", self.mixture)):
                    with self.subTest(rule=rule, knobs=knobs, posterior=label):
                        strategy = strategy_for(rule, knobs)
                        first = play(strategy, self.points, model, 25)
                        self.assertEqual(first, play(strategy, self.points, model, 25))
                        self.assertNotEqual(first, play(strategy, self.points, model, 25, seed=4))

    def test_rules_survive_a_nearly_exhausted_pair_space(self):
        points = make_points(8, seed=9)
        model = make_model(points, comparisons=6)
        for rule, settings in NEW_RULES.items():
            for knobs in settings:
                with self.subTest(rule=rule, knobs=knobs):
                    pairs = play(strategy_for(rule, knobs), points, model, 28)   # all 8 * 7 / 2 pairs
                    self.assertEqual(len({frozenset(p) for p in pairs}), 28)

    def test_presentation_order_is_randomized(self):
        leader = int(np.argmax(self.model.posterior.mean))
        for rule in ("thompson-vs-best", "ucb", "maxvar"):   # these always include a fixed voice
            with self.subTest(rule=rule):
                pairs = [Selector(strategy_for(rule, {}), 40, np.random.default_rng(seed), self.points)
                         .next_pair(self.model, 0) for seed in range(16)]
                fixed = leader if rule == "thompson-vs-best" else pairs[0][0]
                sides = {pair.index(fixed) for pair in pairs if fixed in pair}
                self.assertEqual(sides, {0, 1})

    def test_rules_work_inside_mix_and_schedule(self):
        weights = {rule: 1 for rule in NEW_RULES} | {"bald": 1, "random": 1}
        options = {rule: settings[-1] for rule, settings in NEW_RULES.items()}
        mixed = Strategy("mixed", "gp", "mix", epsilon=0.1, rule_options={"warmup": 3, "mix": weights, **options})
        pairs = play(mixed, self.points, self.model, 40)
        self.assertEqual(len(set(map(frozenset, pairs))), 40)
        schedule = [{"start": 3 * k, "rule": rule} for k, rule in enumerate(NEW_RULES)]
        staged = Strategy("staged", "gp", "bald", rule_options={"schedule": schedule, "modes": {"radius": 1.0}})
        pairs = play(staged, self.points, self.mixture, 3 * len(NEW_RULES) + 2)
        self.assertEqual(len(set(map(frozenset, pairs))), len(pairs))

    def test_eubo_top_k_keeps_a_leader_in_the_pair(self):
        top = set(np.argsort(-self.model.posterior.mean, kind="stable")[:2].tolist())
        selector = Selector(strategy_for("eubo", {"k": 2}), 40, np.random.default_rng(0))
        for trial in range(30):
            i, j = selector.next_pair(self.model, trial)
            self.assertTrue({i, j} & top)
            selector.record(i, j)
        # Once all 2 * 38 + 1 pairs with a leader are used, it falls back to an unasked pair.
        for trial in range(30, 80):
            selector.record(*selector.next_pair(self.model, trial))
        i, j = selector.next_pair(self.model, 80)
        self.assertFalse(selector.was_asked(i, j))

    def test_thompson_vs_best_includes_the_mean_leader(self):
        leader = int(np.argmax(self.model.posterior.mean))
        selector = Selector(strategy_for("thompson-vs-best", {}), 40, np.random.default_rng(0))
        for trial in range(10):
            pair = selector.next_pair(self.model, trial)
            self.assertIn(leader, pair)
            selector.record(*pair)

    def test_ucb_leader_has_the_highest_ucb(self):
        posterior = self.model.posterior
        ucb = posterior.mean + 2 * np.sqrt(np.diag(posterior.covariance()))
        pair = Selector(strategy_for("ucb", {}), 40, np.random.default_rng(0)).next_pair(self.model, 0)
        self.assertIn(int(np.argmax(ucb)), pair)

    def test_maxvar_takes_the_most_uncertain_pair(self):
        c = self.model.posterior.covariance()
        d = np.diag(c)
        var = d[:, None] + d[None, :] - 2 * c
        expected = set(np.unravel_index(np.argmax(var), var.shape))
        pair = Selector(strategy_for("maxvar", {}), 40, np.random.default_rng(0)).next_pair(self.model, 0)
        self.assertEqual(set(pair), {int(v) for v in expected})

    def test_modes_needs_points(self):
        with self.assertRaisesRegex(ValueError, "points"):
            Selector(strategy_for("modes", {}), 40, np.random.default_rng(0))


class TopKInfoTest(unittest.TestCase):
    class ToyPosterior:
        # Only voice 1 moves above and below the shortlist boundary. The large variations
        # of voice 4 never change who makes the top k and are independent of voice 1.
        draws = np.array([[2, change, 0, -2, distractor]
                          for change in (-1, 1) for distractor in (-3, -15)])
        mean = draws.mean(axis=0)
        lapse = 0.12

        def sample_many(self, rng, prior_root, count):
            return self.draws, np.full(count, self.lapse)

        def covariance(self):
            return np.cov(self.draws, rowvar=False, ddof=0)

        def pair_variance(self, first, second):
            return (self.draws[:, first] - self.draws[:, second]).var(axis=0)

    class ToyModel:
        def prior_root(self):
            return None

    def setUp(self):
        self.model = self.ToyModel()
        self.model.posterior = self.ToyPosterior()

    def selector(self, epsilon=0, candidates=5, k=2):
        strategy = strategy_for("topk-info", {"k": k, "draws": 4, "candidates": candidates}, epsilon)
        return Selector(strategy, 5, np.random.default_rng(4))

    def test_pair_involves_the_voice_that_crosses_the_top_k_boundary(self):
        selector = self.selector()
        pair = selector.next_pair(self.model, 0)
        self.assertEqual(set(pair), {1, 2})
        selector.record(*pair)
        self.assertIn(1, selector.next_pair(self.model, 1))
        self.assertEqual(len(selector.history), 1)

    def test_blocked_voices_are_excluded_during_scoring_and_exploration(self):
        for epsilon in (0, 1):
            with self.subTest(epsilon=epsilon):
                selector = self.selector(epsilon, candidates=2)
                selector.block(1)
                selector.block(2)
                self.assertFalse(selector.seen.any())
                for trial in range(3):
                    i, j = selector.next_pair(self.model, trial)
                    self.assertEqual(len({i, j} & {1, 2}), 0)
                    self.assertFalse(selector.was_asked(i, j))
                    selector.record(i, j)
                self.assertIsNone(selector.next_pair(self.model, 3))

    def test_exhausted_pool_uses_ucb(self):
        selector = self.selector(candidates=2)
        selector.record(0, 1)
        ucb_pair = selector.ucb_pair(self.model, beta=KNOBS["ucb"]["beta"].default)
        self.assertEqual(set(selector.next_pair(self.model, 0)), set(ucb_pair))

    def test_agreed_membership_uses_bald_within_the_pool(self):
        # Every voice makes the shortlist in every draw, and voice 4 makes (3, 4) the BALD winner.
        selector = self.selector(k=5)
        self.assertEqual(set(selector.next_pair(self.model, 0)), {3, 4})

    def test_independent_memberships_have_zero_mean_information(self):
        rng = np.random.default_rng(29)
        draws, replicates = 256, 1024
        # Give some voices rare memberships and others frequent memberships, with 10 per draw.
        scores = rng.normal(size=(draws, 200)) - np.linspace(0, 4, 200)
        membership = np.zeros(scores.shape, dtype=bool)
        membership[np.arange(draws)[:, None], np.argpartition(-scores, 9, axis=1)[:, :10]] = True
        counts = membership.sum(axis=0)
        uncertain = (0 < counts) & (counts < draws)
        likelihood = 0.02 + 0.96 * ndtr(rng.normal(scale=0.55, size=(draws, replicates)))
        info = membership_information(likelihood, membership[:, uncertain].T, counts[uncertain])
        self.assertLess(abs(info.mean()), 4 * info.std(ddof=1) / np.sqrt(replicates))

    def test_singleton_correction_centers_all_possible_memberships(self):
        likelihood = np.array([[0.8, 0.0, 1.0], [0.6, 0.0, 1.0], [0.3, 0.0, 1.0], [0.2, 0.0, 1.0]])
        scores = [membership_information(likelihood, member[None, :], np.array([1]))
                  for member in np.eye(len(likelihood), dtype=bool)]
        self.assertGreater(max(score[0] for score in scores), 0)
        np.testing.assert_allclose(np.mean(scores, axis=0), 0, atol=1e-14)

    def test_batched_draws_match_single_draws_and_keep_component_lapses(self):
        models = [Model(Kernels(make_points(10)), "gp", lapse=lapse) for lapse in (0.04, 0.25)]
        for model in models:
            model.add(0, 1, True)
            posterior, root = model.posterior, model.prior_root()
            rng = np.random.default_rng(3)
            expected = [posterior.sample(rng, root) for _ in range(8)]
            draws, lapses = posterior.sample_many(np.random.default_rng(3), root, 8)
            np.testing.assert_allclose(draws, expected, atol=1e-14)
            np.testing.assert_array_equal(lapses, np.full(8, model.lapse))
        posterior = MixturePosterior([m.posterior for m in models], [0.3, 0.7])
        roots = [m.prior_root() for m in models]
        rng = np.random.default_rng(5)
        members = rng.choice(2, size=12, p=posterior.weights)
        draws, lapses = posterior.sample_many(np.random.default_rng(5), roots, 12)
        np.testing.assert_array_equal(lapses, posterior.component_lapses[members])
        for i, model in enumerate(models):
            expected = [model.posterior.sample(rng, roots[i]) for _ in range((members == i).sum())]
            np.testing.assert_allclose(draws[members == i], expected, atol=1e-14)


class EpsilonTest(unittest.TestCase):
    def test_coverage_exploration_hears_new_voices_first(self):
        points = make_points(30)
        model = make_model(points, comparisons=0)
        strategy = Strategy("cover", "gp", "ucb", epsilon=1, rule_options={"explore": "coverage"})
        pairs = play(strategy, points, model, 15)
        self.assertEqual(len({v for pair in pairs for v in pair}), 30)

    def test_decay_shrinks_exploration(self):
        strategy = Strategy("decay", "gp", "bald", epsilon=1, rule_options={"epsilon_decay": 0.5})
        selector = Selector(strategy, 30, np.random.default_rng(0))
        self.assertEqual(selector.epsilon_at(0), 1)
        self.assertEqual(selector.epsilon_at(3), 0.125)
        self.assertEqual(Selector(STRATEGIES["gp-bald"], 30, np.random.default_rng(0)).epsilon_at(99), 0.15)

        class Stub:
            posterior = None

        calls = []
        selector.best_pair = lambda posterior, rule: calls.append(rule) or (0, 1)
        selector.random_pair = lambda: calls.append("random") or (0, 1)
        for trial in range(40):
            selector.next_pair(Stub(), trial)
        self.assertEqual(calls[0], "random")
        self.assertEqual(calls[20:], ["bald"] * 20)


class ValidationTest(unittest.TestCase):
    def test_bad_options_are_rejected(self):
        bad = [
            ("thompson", {"temperature": 0}), ("thompson", {"draws": 0}), ("thompson", {"draws": 2.0}),
            ("thompson", {"temprature": 1}), ("top-two-thompson", {"beta": 1.5}),
            ("thompson-vs-best", {"k": 0}), ("maxinfo", {"draws": 1}), ("maxinfo", {"candidates": "all"}),
            ("ucb", {"beta": -1}), ("maxvar", {"top_fraction": 0}), ("maxvar", {"top_fraction": 1.2}),
            ("modes", {"radius": 0}), ("modes", {"recent": -1}), ("eubo", {"k": 0}),
            ("maxinfo", {"condition": "winner"}), ("maxinfo", {"draws": 2 * MIN_GROUP - 1}),
            ("maxinfo", {"condition": "value", "radius": 1.0}),             # radius needs cluster
            ("maxvar", {"beta": 1.0}), ("maxvar", {"top_fraction": 1.0, "beta": 1.0}),
        ]
        for rule, knobs in bad:
            with self.subTest(rule=rule, knobs=knobs):
                with self.assertRaises(ValueError):
                    Strategy("bad", "gp", rule, rule_options={rule: knobs})
        for options in ({"explore": "bald"}, {"epsilon_decay": 0}, {"epsilon_decay": 1.1},
                        {"ucb": {"beta": 1}},                        # never used by a bald strategy
                        {"mix": {"bald": 1, "nope": 1}}):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    Strategy("bad", "gp", "bald", rule_options=options)

    def test_unknown_knob_keys_raise_from_config(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "strategies.json"
            path.write_text(json.dumps([{"name": "x", "model": "gp", "rule": "modes",
                                         "rule_options": {"modes": {"radius": 0.5, "radious": 1}}}]))
            with self.assertRaisesRegex(ValueError, "unknown modes option keys: radious"):
                load_strategies(path)

    def test_options_for_rules_reached_through_mix_schedule_and_exploration(self):
        Strategy("a", "gp", "mix", rule_options={"mix": {"modes": 1}, "modes": {"radius": 1}})
        Strategy("b", "gp", "bald", rule_options={"schedule": [{"start": 5, "rule": "ucb"}], "ucb": {"beta": 1}})
        Strategy("c", "gp", "hybrid", rule_options={"thompson": {"temperature": 2.0}, "eubo": {"k": 3}})
        self.assertEqual(rules_used(Strategy("d", "gp", "ucb", rule_options={"explore": "coverage"})),
                         {"ucb", "coverage"})

    def test_example_grid_loads(self):
        path = Path(__file__).parents[1] / "configs" / "round2-acquisition-grid.json"
        registry = load_strategies(path)
        self.assertIn("random", registry)
        self.assertTrue({"thompson", "top-two-thompson", "thompson-vs-best", "maxinfo", "ucb", "maxvar",
                         "modes", "eubo", "bald", "mix"} <= {s.rule for s in registry.values()})
        self.assertTrue(all(s.model == "gp" for s in registry.values()))

    def test_every_knob_default_is_valid(self):
        for rule, knobs in KNOBS.items():
            for key, knob in knobs.items():
                self.assertTrue(knob.default is None or knob.check(knob.default), (rule, key))


class Stub:
    posterior = None


def record_rules(selector):
    """Route each pair rule to a log instead of running it."""
    calls = []
    selector.best_pair = lambda posterior, rule, top=None: calls.append(rule) or (0, 1)
    selector.random_pair = lambda: calls.append("random") or (0, 1)
    selector.coverage_pair = lambda: calls.append("coverage") or (0, 1)
    selector.RULE_METHODS = {rule: (lambda rule: lambda self, model, **knobs: calls.append(rule) or (0, 1))(rule)
                             for rule in Selector.RULE_METHODS}
    return calls


class WithLapse:
    """A model wrapper that exposes a lapse, like a model that learns one."""

    def __init__(self, model, lapse, on_posterior=False):
        self.model = model
        # Real posteriors now carry their own lapse; hide it when testing the model-level fallback.
        shown = lapse if on_posterior else None
        self.posterior = type("P", (), {"lapse": shown, "__getattr__": lambda s, k: getattr(model.posterior, k)})()
        if not on_posterior:
            self.lapse = lapse

    def prior_root(self):
        return self.model.prior_root()


class CountingModel:
    def __init__(self, model):
        self.model, self.posterior, self.calls = model, model.posterior, 0

    def prior_root(self):
        self.calls += 1
        return self.model.prior_root()


def independent_voices(seed=1, shots=40):
    """Two contenders, many long shots and an irrelevant high-variance pair, as independent
    Gaussians, with coordinates that put the contenders in different areas."""
    rng = np.random.default_rng(seed)
    mean = np.r_[2.0, 1.95, np.full(shots, 0.6), -6.0, -6.0]
    sd = np.r_[0.4, 0.4, np.full(shots, 0.55), 2.0, 2.0]
    points = np.column_stack([np.r_[0, 6, rng.uniform(-2, 8, shots), 30, 31],
                              np.r_[0, 0, rng.uniform(5, 12, shots), 0, 1]])
    return mean, sd, points


class MaxinfoTest(unittest.TestCase):
    def test_information_is_unbiased_when_the_answer_says_nothing_about_the_group(self):
        rng = np.random.default_rng(0)
        plug, jack = [], []
        for _ in range(200):
            likelihood = ndtr(rng.normal(0, 2, size=(64, 30)))   # draws vary, groups are unrelated
            groups = rng.permutation(np.arange(64) // 8)
            jack.append(information(likelihood, groups).mean())
            sizes = np.bincount(groups)
            means = np.array([likelihood[groups == g].mean(axis=0) for g in range(len(sizes))])
            plug.append((binary_entropy(likelihood.mean(axis=0)) - sizes @ binary_entropy(means) / 64).mean())
        self.assertGreater(np.mean(plug), 0.02)                 # the plug-in invents information
        self.assertLess(abs(np.mean(jack)), np.mean(plug) / 10)  # the jackknife removes it

    def test_value_bins_hold_enough_draws(self):
        rng = np.random.default_rng(0)
        for draws in (16, 17, 31, 64, 80):
            counts = np.bincount(value_groups(rng.normal(size=(draws, 12))))
            self.assertGreaterEqual(counts.min(), MIN_GROUP)
            self.assertEqual(len(counts), draws // MIN_GROUP)

    def test_area_conditioning_prefers_the_contenders_over_an_irrelevant_noisy_pair(self):
        """The reviewer's check: with S = 64 most winners are rare, and the old estimator scored
        an irrelevant high-variance pair above the two contenders."""
        mean, sd, points = independent_voices()
        n = len(mean)
        selector = Selector(strategy_for("maxinfo", {"condition": "cluster"}), n, np.random.default_rng(0), points)
        rng = np.random.default_rng(2)
        a, b = np.array([0, n - 2]), np.array([1, n - 1])   # contenders, irrelevant pair
        wins = 0
        for _ in range(40):
            f = mean + sd * rng.normal(size=(64, n))
            groups = selector.area_groups(f, mean, 0.35)
            info = information(MODEL_LAPSE / 2 + (1 - MODEL_LAPSE) * ndtr(f[:, a] - f[:, b]), groups)
            wins += info[0] > info[1]
        self.assertGreaterEqual(wins, 38)

    def test_small_areas_join_the_nearest_large_one(self):
        mean, sd, points = independent_voices()
        n = len(mean)
        selector = Selector(strategy_for("maxinfo", {"condition": "cluster"}), n, np.random.default_rng(0), points)
        f = mean + sd * np.random.default_rng(3).normal(size=(64, n))
        groups = selector.area_groups(f, mean, 0.35)
        self.assertGreaterEqual(np.bincount(groups)[np.unique(groups)].min(), MIN_GROUP)
        self.assertGreaterEqual(len(np.unique(groups)), 2)
        one_area = np.tile(f[:1], (64, 1))   # every draw has the same winner: no areas to compare
        self.assertIsNone(selector.area_groups(one_area, mean, 0.35))

    def test_candidates_rank_by_wins_then_upper_bound_then_at_random(self):
        value = strategy_for("maxinfo", {"condition": "value"})
        selector = Selector(value, 40, np.random.default_rng(0))
        wins = np.zeros(40, dtype=int)
        wins[[7, 3]] = [5, 2]
        upper = np.zeros(40)
        upper[[11, 12]] = [2.0, 1.0]
        pools = [tuple(Selector(value, 40, np.random.default_rng(seed))
                       .candidates(wins, upper, 6)) for seed in range(10)]
        for pool in pools:
            self.assertEqual(pool[:4], (7, 3, 11, 12))
        self.assertGreater(len({pool[4:] for pool in pools}), 5)   # equal voices: random, not by index
        self.assertFalse(all(set(pool[4:]) <= {0, 1, 2, 4, 5} for pool in pools))
        self.assertEqual(len(selector.candidates(wins, upper, 6)), 6)

    def test_maxinfo_uses_the_model_lapse(self):
        points = make_points(40)
        model = make_model(points, comparisons=20)
        import bench.strategies as strategies
        seen = []
        original = strategies.information
        strategies.information = lambda likelihood, groups: seen.append(likelihood) or original(likelihood, groups)
        try:
            for wrapped, lapse in ((model, MODEL_LAPSE), (WithLapse(model, 0.4), 0.4),
                                   (WithLapse(model, 0.3, on_posterior=True), 0.3)):
                seen.clear()
                Selector(strategy_for("maxinfo", {}), 40, np.random.default_rng(0), points).next_pair(wrapped, 0)
                self.assertGreaterEqual(seen[0].min(), lapse / 2 - 1e-12)
                self.assertLessEqual(seen[0].max(), 1 - lapse / 2 + 1e-12)
                self.assertLess(seen[0].min(), lapse / 2 + 0.05)
        finally:
            strategies.information = original


class ModesTest(unittest.TestCase):
    def test_default_radius_forms_areas_in_ten_dimensions(self):
        """In 10 PCs nearest neighbours sit near 0.4 x the median distance, so radius 0.5 leaves
        nearly every winner alone; the default 1.0 groups them into a few areas."""
        points = np.random.default_rng(0).normal(size=(300, 10))
        selector = Selector(strategy_for("modes", {}), 300, np.random.default_rng(0), points)
        _, median = selector.distance()
        winners = np.arange(0, 300, 3)
        mean = np.zeros(300)
        loose = len(selector.areas(winners, mean, 0.5 * median)[0])
        default = len(selector.areas(winners, mean, KNOBS["modes"]["radius"].default * median)[0])
        self.assertGreater(loose, 0.8 * len(winners))
        self.assertLess(default, 0.2 * len(winners))
        self.assertGreaterEqual(default, 2)

    def test_outside_branch_when_the_draws_agree_on_one_area(self):
        points = make_points(40)
        model = make_model(points)
        fixed = model.posterior.mean.copy()

        class Certain:
            mean = model.posterior.mean
            pair_variance = model.posterior.pair_variance

            @staticmethod
            def sample(rng, root):
                rng.normal()
                return fixed

        stub = type("M", (), {"posterior": Certain(), "prior_root": lambda self: None})()
        selector = Selector(strategy_for("modes", {"beta": 0.5}), 40, np.random.default_rng(0), points)
        calls = []
        original = selector.outside_pair
        selector.outside_pair = lambda *args: calls.append(args) or original(*args)
        pair = selector.next_pair(stub, 0)
        self.assertEqual(len(calls), 1)
        distance, median = selector.distance()
        leader = int(np.argmax(fixed))
        self.assertIn(leader, pair)
        other = pair[0] if pair[1] == leader else pair[1]
        self.assertGreater(distance[leader, other], KNOBS["modes"]["radius"].default * median)


class EpsilonWarmupTest(unittest.TestCase):
    def test_mix_warmup_explores_like_other_rules(self):
        for rule in ("mix", "hybrid"):
            with self.subTest(rule=rule):
                options = {"warmup": 5, "mix": {"ucb": 1}} if rule == "mix" else {"warmup": 5}
                selector = Selector(Strategy("e", "gp", rule, epsilon=1, rule_options=options), 30,
                                    np.random.default_rng(0))
                calls = record_rules(selector)
                for trial in range(8):
                    selector.next_pair(Stub(), trial)
                self.assertEqual(calls, ["random"] * 8)

    def test_decay_counts_from_trial_zero_through_the_warmup(self):
        strategy = Strategy("d", "gp", "mix", epsilon=0.5,
                            rule_options={"warmup": 40, "mix": {"ucb": 1}, "epsilon_decay": 0.9})
        selector = Selector(strategy, 30, np.random.default_rng(0))
        self.assertEqual(selector.epsilon_at(0), 0.5)
        self.assertAlmostEqual(selector.epsilon_at(40), 0.5 * 0.9 ** 40)
        calls = record_rules(selector)
        for trial in range(60):
            selector.next_pair(Stub(), trial)
        explored = [trial for trial, rule in enumerate(calls) if rule == "random"]
        self.assertTrue(explored and min(explored) < 40)
        self.assertEqual(set(calls[:40]) - {"random"}, {"bald"})
        self.assertEqual(set(calls[40:]) - {"random"}, {"ucb"})


class LapseAndCachingTest(unittest.TestCase):
    def test_lapse_comes_from_the_posterior_then_the_model(self):
        model = make_model(make_points(40))
        selector = Selector(strategy_for("ucb", {}), 40, np.random.default_rng(0))
        for wrapped, expected in ((model, MODEL_LAPSE), (WithLapse(model, 0.2), 0.2),
                                  (WithLapse(model, 0.1, on_posterior=True), 0.1)):
            selector._model = wrapped
            self.assertEqual(selector.lapse(), expected)

    def test_bald_with_lapse_matches_quadrature_and_its_bound(self):
        x, w = np.polynomial.hermite_e.hermegauss(80)
        w = w / w.sum()
        m, var = np.meshgrid(np.linspace(-5, 5, 101), np.geomspace(1e-4, 100, 60))
        m, var = m.ravel(), var.ravel()
        # The pilot's formula, exactly as archived: built-ins must reproduce bit for bit.
        houlsby = binary_entropy(ndtr(m / np.sqrt(1 + var))) - (
            BALD_C / np.sqrt(var + BALD_C ** 2) * np.exp(-m * m / (2 * (var + BALD_C ** 2))))
        self.assertTrue(np.array_equal(bald(m, var), houlsby))
        self.assertTrue(np.array_equal(bald(m, var, 0.0), houlsby))
        for lapse in (0.02, 0.04, 0.1, 0.3, 0.5):
            with self.subTest(lapse=lapse):
                g = m[:, None] + np.sqrt(var)[:, None] * x
                exact = (binary_entropy(lapse / 2 + (1 - lapse) * ndtr(m / np.sqrt(1 + var)))
                         - binary_entropy(lapse / 2 + (1 - lapse) * ndtr(g)) @ w)
                approx = bald(m, var, lapse)
                self.assertLess(np.abs(approx - exact).max(), 0.1)
                self.assertTrue(np.all(bald_bound(var, lapse) >= approx))

    def test_bald_uses_the_model_lapse_except_in_the_builtins(self):
        import bench.strategies as strategies
        model = make_model(make_points(40), comparisons=20)
        seen = []
        original = strategies.bald
        strategies.bald = lambda m, var, lapse=0.0: seen.append(lapse) or original(m, var, lapse)
        try:
            for strategy, wrapped, expected in ((STRATEGIES["gp-bald"], WithLapse(model, 0.2), 0.0),
                                                (Strategy("b", "gp", "bald"), WithLapse(model, 0.2), 0.2),
                                                (Strategy("b", "gp", "bald"), model, MODEL_LAPSE)):
                seen.clear()
                selector = Selector(strategy, 40, np.random.default_rng(5))
                while not seen:   # skip epsilon trials
                    selector.next_pair(wrapped, 0)
                self.assertEqual(set(seen), {expected})
        finally:
            strategies.bald = original

    def test_difference_ucb_survives_tiny_negative_variances(self):
        class Rounded:
            mean = np.linspace(0, 1, 10)

            @staticmethod
            def pair_variance(first, second):
                return np.full(len(first), -1e-15)

        selector = Selector(strategy_for("ucb", {}), 10, np.random.default_rng(0))
        score = selector.difference_ucb(Rounded(), 0, 2.0, np.arange(10) != 0)
        self.assertTrue(np.all(np.isfinite(score[1:])))

    def test_prior_root_is_fetched_once_per_pick(self):
        points = make_points(40)
        for rule, knobs in (("maxinfo", {}), ("maxinfo", {"condition": "cluster"}), ("modes", {}),
                            ("thompson", {"draws": 4}), ("top-two-thompson", {"beta": 0})):
            with self.subTest(rule=rule, knobs=knobs):
                model = CountingModel(make_model(points, mixture=True))
                selector = Selector(strategy_for(rule, knobs), 40, np.random.default_rng(0), points)
                for trial in range(3):
                    selector.record(*selector.next_pair(model, trial))
                self.assertEqual(model.calls, 3)


class CoverageOrderTest(unittest.TestCase):
    def test_new_coverage_randomizes_order_and_the_builtin_does_not(self):
        def first_positions(strategy):
            positions = set()
            for seed in range(16):
                selector = Selector(strategy, 6, np.random.default_rng(seed))
                selector.seen[:] = [0, 1, 1, 1, 1, 1]   # voice 0 is the only least-heard voice
                positions.add(selector.next_pair(None, 0).index(0))
            return positions

        self.assertEqual(first_positions(STRATEGIES["coverage"]), {0})
        self.assertEqual(first_positions(Strategy("cov", "gp", "coverage", epsilon=0)), {0, 1})


class DeadOptionTest(unittest.TestCase):
    def test_options_that_cannot_take_effect_are_rejected(self):
        cases = [
            ("bald", 0.15, {"mix": {"bald": 1}}),                       # no stage uses mix
            ("bald", 0, {"explore": "coverage"}),                       # epsilon 0
            ("bald", 0, {"epsilon_decay": 0.99}),
            ("random", 0.2, {"explore": "coverage"}),                   # random never explores
            ("coverage", 0.2, {"epsilon_decay": 0.9}),
            ("bald", 0.15, {"warmup": 20}),                             # only mix and hybrid warm up
            ("mix", 0.15, {"mix": {"bald": 1, "ucb": 0}}),              # zero weight
            ("mix", 0.15, {"mix": {"bald": 1}, "ucb": {"beta": 1}}),    # knobs for an unused rule
            ("ucb", 0.15, {"schedule": [{"start": 0, "rule": "bald"}], "ucb": {"beta": 1}}),  # shadowed
            ("maxvar", 0.15, {"maxvar": {"beta": 1}}),                  # top_fraction 1 ignores beta
            ("maxinfo", 0.15, {"maxinfo": {"condition": "value", "radius": 0.8}}),  # radius needs cluster
        ]
        for rule, epsilon, options in cases:
            with self.subTest(rule=rule, options=options):
                with self.assertRaises(ValueError):
                    Strategy("dead", "gp", rule, epsilon=epsilon, rule_options=options)
        with self.assertRaises(ValueError):
            Strategy("dead", "gp", "bald", warmup=20)
        with self.assertRaises(ValueError):
            Strategy("both", "gp", "mix", warmup=20, rule_options={"warmup": 10, "mix": {"ucb": 1}})

    def test_documented_settings_are_accepted(self):
        Strategy("k", "gp", "eubo", rule_options={"eubo": {"k": None}})
        Strategy("f", "gp", "maxvar", rule_options={"maxvar": {"top_fraction": 0.05, "beta": 1}})
        Strategy("c", "gp", "maxinfo", rule_options={"maxinfo": {"condition": "cluster", "radius": 0.8}})
        Strategy("h", "gp", "hybrid", warmup=20)
        Strategy("m", "gp", "bald", rule_options={"schedule": [{"start": 10, "rule": "mix"}],
                                                  "mix": {"ucb": 1}, "warmup": 20})
        Strategy("e", "gp", "random", epsilon=0.2,
                 rule_options={"schedule": [{"start": 20, "rule": "bald"}], "explore": "coverage"})

    def test_model_family_is_checked(self):
        for family in ("item", "ideal", "quad", "gp"):
            Strategy("ok", family, "bald")
        with self.assertRaisesRegex(ValueError, "model family"):
            Strategy("bad", "gpp", "bald")

    def test_points_must_cover_the_pool(self):
        with self.assertRaisesRegex(ValueError, "points"):
            Selector(strategy_for("modes", {}), 40, np.random.default_rng(0), make_points(39))
        for knobs in ({}, {"condition": "cluster"}):
            with self.assertRaisesRegex(ValueError, "points"):
                Selector(strategy_for("maxinfo", knobs), 40, np.random.default_rng(0))
        Selector(strategy_for("maxinfo", {"condition": "value"}), 40, np.random.default_rng(0))   # no areas


class GridTest(unittest.TestCase):
    def test_grid_gives_every_family_a_few_distinct_settings(self):
        registry = load_strategies(Path(__file__).parents[1] / "configs" / "round2-acquisition-grid.json")
        self.assertTrue(45 <= len(registry) <= 60, len(registry))
        self.assertEqual(registry["random"].rule, "random")
        families = {}
        for strategy in registry.values():
            settings = {k: v for k, v in asdict(strategy).items() if k != "name"}
            families.setdefault(strategy.rule, []).append(json.dumps(settings, sort_keys=True))
        for rule, settings in families.items():
            with self.subTest(rule=rule):
                self.assertEqual(len(set(settings)), len(settings))   # no duplicate under two names
                if rule != "random":
                    self.assertTrue(3 <= len(settings) <= 6, len(settings))

    def test_grid_covers_the_recalibrated_and_new_options(self):
        registry = load_strategies(Path(__file__).parents[1] / "configs" / "round2-acquisition-grid.json")
        by_rule = lambda rule: [s for s in registry.values() if s.rule == rule]
        knob = lambda s, rule, key: s.rule_options.get(rule, {}).get(key, KNOBS[rule][key].default)
        self.assertTrue(all(knob(s, "modes", "radius") >= 0.8 for s in by_rule("modes")))
        self.assertTrue({0.8, 1.0, 1.2} <= {knob(s, "modes", "radius") for s in by_rule("modes")})
        self.assertTrue(any(knob(s, "maxvar", "top_fraction") <= 0.05 for s in by_rule("maxvar")))
        self.assertEqual({knob(s, "maxinfo", "condition") for s in by_rule("maxinfo")}, {"value", "cluster"})
        mixes = by_rule("mix")
        self.assertTrue({"eubo", "ucb", "thompson"} <= {r for s in mixes for r in s.rule_options["mix"]})
        self.assertEqual({s.rule_options["warmup"] for s in mixes}, {20, 40})
        for rule in ("bald", "thompson", "eubo"):   # exploration varied beyond BALD
            with self.subTest(rule=rule):
                variants = {(s.epsilon, s.rule_options.get("explore"), s.rule_options.get("epsilon_decay"))
                            for s in by_rule(rule)}
                self.assertGreaterEqual(len(variants), 3)


class LegacyTest(unittest.TestCase):
    def test_legacy_needs_the_builtin_marker_not_a_matching_name(self):
        rng = np.random.default_rng(0)
        self.assertTrue(Selector(STRATEGIES["gp-thompson"], 10, rng).legacy)
        self.assertTrue(Selector(STRATEGIES["gp-hybrid"], 10, rng).legacy)
        self.assertFalse(Selector(Strategy("ts", "gp", "thompson"), 10, rng).legacy)
        lookalike = Strategy("gp-thompson", "gp", "thompson")
        self.assertEqual(lookalike, STRATEGIES["gp-thompson"])
        self.assertFalse(Selector(lookalike, 10, rng).legacy)
        with TemporaryDirectory() as root:
            path = Path(root) / "strategies.json"
            path.write_text(json.dumps([{"name": "gp-thompson", "model": "gp", "rule": "thompson"}]))
            self.assertFalse(Selector(load_strategies(path)["gp-thompson"], 10, rng).legacy)
        shipped = pickle.loads(pickle.dumps(STRATEGIES["gp-thompson"]))   # as sent to workers
        self.assertTrue(Selector(shipped, 10, rng).legacy)
        self.assertNotIn("_builtin", asdict(STRATEGIES["gp-thompson"]))

    def test_legacy_thompson_plays_the_first_draws_winner_first(self):
        points = make_points(40)
        model = make_model(points)
        strategy = STRATEGIES["gp-thompson"]
        rng = np.random.default_rng(10)
        self.assertGreater(rng.random(), strategy.epsilon)   # the epsilon draw does not explore
        winner = int(np.argmax(model.posterior.sample(rng, model.prior_root())))
        self.assertEqual(Selector(strategy, 40, np.random.default_rng(10)).next_pair(model, 0)[0], winner)


if __name__ == "__main__":
    unittest.main()
