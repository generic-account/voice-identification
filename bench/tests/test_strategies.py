import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench.model import MODEL_LAPSE, Kernels, Model
from bench.strategies import KNOBS, STRATEGIES, Selector, Strategy, load_strategies, rules_used
from scipy.special import ndtr

NEW_RULES = {
    "thompson": [{}, {"temperature": 1.5}, {"draws": 4}, {"temperature": 0.7, "draws": 3}],
    "top-two-thompson": [{}, {"beta": 0}, {"beta": 1, "temperature": 2.0}],
    "thompson-vs-best": [{}, {"k": 3}, {"k": 5, "temperature": 0.5}],
    "maxinfo": [{}, {"draws": 16, "candidates": 6}],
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
            ("modes", {"radius": 0}), ("modes", {"recent": -1}), ("eubo", {"k": None}),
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


class LegacyTest(unittest.TestCase):
    def test_only_the_archived_strategies_keep_the_pilot_thompson(self):
        rng = np.random.default_rng(0)
        self.assertTrue(Selector(STRATEGIES["gp-thompson"], 10, rng).legacy)
        self.assertTrue(Selector(STRATEGIES["gp-hybrid"], 10, rng).legacy)
        self.assertFalse(Selector(Strategy("ts", "gp", "thompson"), 10, rng).legacy)
        self.assertFalse(Selector(Strategy("gp-thompson", "gp", "thompson", epsilon=0.1), 10, rng).legacy)

    def test_legacy_thompson_plays_the_first_draws_winner_first(self):
        points = make_points(40)
        model = make_model(points)
        strategy = Strategy("gp-thompson", "gp", "thompson")   # equal to the built-in
        rng = np.random.default_rng(10)
        self.assertGreater(rng.random(), strategy.epsilon)   # the epsilon draw does not explore
        winner = int(np.argmax(model.posterior.sample(rng, model.prior_root())))
        self.assertEqual(Selector(strategy, 40, np.random.default_rng(10)).next_pair(model, 0)[0], winner)


if __name__ == "__main__":
    unittest.main()
