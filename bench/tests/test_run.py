import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from bench import run
from bench.listeners import FAMILIES
from bench.model import Model
from bench.strategies import STRATEGIES, Selector, Strategy, load_strategies
from bench.voices import Pool


class SeedsTest(unittest.TestCase):
    def test_pilot_reproduces_old_seed_sequences(self):
        parts = [8, FAMILIES.index("monotone"), 2]
        pilot = run.listener_seed_sequence("monotone", 2, 8, "pilot")
        self.assertEqual(pilot.entropy, parts)
        for old, new in zip(np.random.SeedSequence(parts).spawn(3), pilot.spawn(3), strict=True):
            np.testing.assert_array_equal(old.generate_state(8), new.generate_state(8))
        for index, name in enumerate(STRATEGIES):
            old = np.random.SeedSequence([*parts, index])
            new = run.selector_seed_sequence("monotone", 2, 8, "pilot", name)
            np.testing.assert_array_equal(old.generate_state(8), new.generate_state(8))

    def test_seed_sets_have_disjoint_listener_streams(self):
        streams = []
        for seed_set in run.SEED_SETS:
            for family in FAMILIES:
                for snr_index in range(4):
                    for rep in range(3):
                        seed = run.listener_seed_sequence(family, snr_index, rep, seed_set)
                        streams.extend(tuple(child.generate_state(4)) for child in seed.spawn(3))
        self.assertEqual(len(streams), len(set(streams)))

    def test_selector_stream_depends_on_name_not_order(self):
        configs = [{"name": name, "model": "gp", "rule": "random"} for name in ("one", "two")]

        def first_pairs(path):
            pairs = {}
            for name, strategy in load_strategies(path).items():
                seed = run.selector_seed_sequence("multi", 1, 2, "tune", name)
                selector = Selector(strategy, 857, np.random.default_rng(seed))
                pairs[name] = [selector.next_pair(None, trial) for trial in range(5)]
            return pairs

        with TemporaryDirectory() as root:
            path = Path(root) / "strategies.json"
            path.write_text(json.dumps(configs))
            original = first_pairs(path)
            path.write_text(json.dumps(configs[::-1]))
            self.assertEqual(original, first_pairs(path))
            self.assertNotEqual(original["one"], original["two"])


class StrategyConfigTest(unittest.TestCase):
    def test_unknown_keys_are_rejected(self):
        base = {"name": "custom", "model": "gp", "rule": "bald"}
        with TemporaryDirectory() as root:
            path = Path(root) / "strategies.json"
            for extra in ({"epslion": 0.1}, {"rule_options": {"warmups": 10}},
                          {"rule_options": {"schedule": [{"start": 10, "rule": "bald", "extra": 1}]}}):
                with self.subTest(extra=extra):
                    path.write_text(json.dumps([{**base, **extra}]))
                    with self.assertRaisesRegex(ValueError, "unknown"):
                        load_strategies(path)

    def test_mix_runs_bald_warmup_then_uses_weights_and_schedule(self):
        strategy = Strategy("mixed", "gp", "mix", epsilon=0, rule_options={
            "warmup": 2, "mix": {"bald": 0, "eubo": 1},
            "schedule": [{"start": 4, "rule": "coverage"}],
        })
        selector = Selector(strategy, 72, np.random.default_rng(0))
        class Stub:
            posterior = None

        with patch.object(selector, "best_pair", side_effect=lambda _, rule: rule):
            self.assertEqual([selector.next_pair(Stub(), trial) for trial in range(4)],
                             ["bald", "bald", "eubo", "eubo"])
        with patch.object(selector, "coverage_pair", return_value=(1, 2)):
            self.assertEqual(selector.next_pair(Stub(), 4), (1, 2))


class SessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(34)
        n = 72
        pool = Pool(list(range(n)), rng.normal(size=(n, 10)), rng.normal(size=(n, 88)),
                    [], rng.normal(size=(n, 88)))
        with patch.object(run, "load_pool", return_value=pool):
            run.setup()

    def test_short_session_is_deterministic(self):
        job = ("multi", 2, 0, STRATEGIES["gp-bald"], 10, "confirm")
        first, second = (run.session(job)[0] for _ in range(2))
        for row in (first, second):
            del row["seconds"]
        self.assertEqual(first, second)
        self.assertEqual(first["strategy_config"]["name"], "gp-bald")
        self.assertEqual(first["seed_set"], "confirm")
        self.assertTrue(np.isfinite(first["ceiling_raw"]))
        self.assertTrue(all("mode_coverage" in item for item in first["shortlists"].values()))

    def test_each_shortlist_has_ten_distinct_voices(self):
        model = Model(run._state["kernels"], "gp")
        model.add(0, 1, True)
        shortlists = run.shortlist_variants(model, np.random.default_rng(7))
        self.assertEqual(set(shortlists), {
            "plain", "spacing-0.4", "spacing-0.6", "spacing-0.8", "spacing-1.0", "knn-10", "knn-20", "draws",
        })
        for name, voices in shortlists.items():
            with self.subTest(variant=name):
                self.assertEqual(len(voices), 10)
                self.assertEqual(len(set(voices)), 10)
                self.assertTrue(all(0 <= voice < 72 for voice in voices))
        self.assertEqual(shortlists["plain"], np.argsort(-model.posterior.mean)[:10].tolist())


if __name__ == "__main__":
    unittest.main()
