import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import unittest

import numpy as np

from bench import run
from bench.export_parity import small_pool
from bench.export_rules_parity import (CONFIG, FINALISTS, RecordingRng, TracingSelector,
                                       taste_values)
from bench.model import Kernels, Model
from bench.strategies import Selector, load_strategies


class RecordingTest(unittest.TestCase):
    """The browser fixtures record Python's randomness and rule calls without changing them."""

    def session(self, strategy, pcs, selector, budget=45):
        model = Model(Kernels(pcs), "gp", **strategy.model_options)
        answers = np.random.default_rng(3)
        taste = taste_values(pcs)
        pairs = []
        for trial in range(budget):
            i, j = selector.next_pair(model, trial)
            selector.record(i, j)
            model.add(i, j, bool(taste[i] - taste[j] + answers.normal() > 0))
            pairs.append((i, j))
        return pairs, model

    def test_tracing_and_recording_leave_every_finalist_unchanged(self):
        pcs = small_pool()[:24]
        strategies = load_strategies(CONFIG)
        for name in FINALISTS:
            strategy = strategies[name]
            plain_rng = np.random.default_rng(11)
            plain, _ = self.session(strategy, pcs, Selector(strategy, len(pcs), plain_rng, points=pcs))
            recorded = RecordingRng(np.random.default_rng(11))
            traced = TracingSelector(strategy, len(pcs), recorded, points=pcs)
            pairs, _ = self.session(strategy, pcs, traced)
            self.assertEqual(plain, pairs, name)
            self.assertEqual(plain_rng.bit_generator.state, recorded.rng.bit_generator.state, name)
            self.assertTrue(recorded.uniforms and traced.trace, name)

    def test_mix_choice_is_one_uniform(self):
        recorded = RecordingRng(np.random.default_rng(5))
        reference = np.random.default_rng(5)
        for _ in range(50):
            self.assertEqual(recorded.choice(["bald", "modes"], p=[0.5, 0.5]),
                             reference.choice(["bald", "modes"], p=[0.5, 0.5]))
        self.assertEqual(len(recorded.uniforms), 50)

    def test_shortlist_geometry_is_what_setup_uses(self):
        pcs = small_pool()
        distance, neighbors = run.shortlist_geometry(pcs)
        np.testing.assert_array_equal(distance, run.pc_distance(pcs))
        expected = distance.copy()
        np.fill_diagonal(expected, np.inf)
        np.testing.assert_array_equal(neighbors, np.argsort(expected, axis=1, kind="stable")[:, :20])


if __name__ == "__main__":
    unittest.main()
