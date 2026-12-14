import unittest

import numpy as np

from bench.listeners import HELDOUT_FAMILIES, make_listener, wild_modes
from bench.voices import Pool


class WildListenerTest(unittest.TestCase):
    def test_wild_listeners_are_seed_deterministic(self):
        rng = np.random.default_rng(13)
        n = 240
        pool = Pool(list(range(n)), rng.normal(size=(n, 10)), rng.normal(size=(n, 20)), [],
                    rng.normal(size=(n, 20)))
        for family in HELDOUT_FAMILIES:
            with self.subTest(family=family):
                first, repeat, different = (make_listener(family, 0.7, pool, seed, 30)
                                            for seed in (37, 37, 38))
                np.testing.assert_array_equal(first.utility, repeat.utility)
                np.testing.assert_array_equal(first.drift, repeat.drift)
                self.assertFalse(np.array_equal(first.utility, different.utility))
                self.assertTrue(np.isfinite(first.utility).all())
                self.assertAlmostEqual(first.utility.std(), 1)
                self.assertEqual(len(first.modes), len(repeat.modes))
                claimed = np.zeros(n, dtype=bool)
                cutoff = np.sort(first.utility)[-24]
                for a, b in zip(first.modes, repeat.modes, strict=True):
                    np.testing.assert_array_equal(a, b)
                    self.assertEqual(a.dtype, np.dtype(bool))
                    self.assertGreaterEqual(a.sum(), 3)
                    self.assertTrue((first.utility[a] >= cutoff).all())
                    self.assertFalse((a & claimed).any())
                    claimed |= a

    def test_liked_areas_merge_plateaus_and_exclude_low_or_tiny_peaks(self):
        n = 120
        points = (np.repeat(np.arange(4) * 100, 30) + np.tile(np.arange(30), 4))[:, None]
        pool = Pool(list(range(n)), points, points, [], points)
        utility = np.zeros(n)
        utility[:4] = [10, 8, 10, 8]
        utility[30:34] = [9, 9, 8, 8]
        utility[60:63] = [3, 2.8, 2.6]
        utility[90] = 9.5
        actual = [np.flatnonzero(mask).tolist() for mask in wild_modes(pool, utility)]
        self.assertEqual(actual, [[0, 1, 2, 3], [30, 31, 32, 33]])
        self.assertEqual(wild_modes(pool, np.ones(n)), [])
