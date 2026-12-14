import unittest
from dataclasses import replace

import numpy as np

from bench.listeners import HELDOUT_FAMILIES, make_listener, wild_modes
from bench.model import LEVEL_LABELS
from bench.run import mode_coverage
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
                self.assertLessEqual(len(first.modes), 4)
                claimed = np.zeros(n, dtype=bool)
                cutoff = np.sort(first.utility)[-24]
                for a, b in zip(first.modes, repeat.modes, strict=True):
                    np.testing.assert_array_equal(a, b)
                    self.assertEqual(a.dtype, np.dtype(bool))
                    self.assertGreaterEqual(a.sum(), 3)
                    self.assertTrue((first.utility[a] >= cutoff).all())
                    self.assertFalse((a & claimed).any())
                    claimed |= a

    def test_liked_areas_merge_plateaus_and_keep_at_most_four_high_peaks(self):
        n = 240
        points = (np.repeat(np.arange(8) * 100, 30) + np.tile(np.arange(30), 8))[:, None]
        pool = Pool(list(range(n)), points, points, ["pitch"], points)
        utility = np.zeros(n)
        utility[:4] = [10, 8, 10, 8]
        utility[30:34] = [9, 9, 8, 8]
        utility[60:66] = [3, 2.8, 2.6, 2.5, 2.4, 2.3]
        utility[90] = 9.5
        utility[120:123] = [8.5, 7, 7]
        utility[150:153] = [8.4, 7, 7]
        utility[180:183] = [8.3, 7, 7]
        modes = wild_modes(pool, utility)
        self.assertEqual([np.flatnonzero(mask).tolist() for mask in modes],
                         [[0, 1, 2, 3], [30, 31, 32, 33], [120, 121, 122], [150, 151, 152]])
        self.assertEqual(mode_coverage(modes, np.argsort(-utility, kind="stable")[:10]), 1)
        self.assertEqual(mode_coverage(modes, np.arange(10)), 0.25)
        self.assertEqual(wild_modes(pool, np.ones(n)), [])

        rng = np.random.default_rng(8)
        labels = sorted(LEVEL_LABELS)
        changed = replace(pool, raw=np.column_stack((points, rng.normal(size=(n, len(labels))))),
                          raw_names=["pitch", *labels], residual=rng.normal(size=(n, len(labels) + 1)))
        np.testing.assert_array_equal(wild_modes(changed, utility), modes)

    def test_wild_taste_and_drift_ignore_loudness(self):
        rng = np.random.default_rng(41)
        n = 240
        pool = Pool(list(range(n)), rng.normal(size=(n, 10)), rng.normal(size=(n, 4)),
                    ["Pitch, mean (Hz)", "Loudness, mean", "F1, mean (Hz)", "Equivalent sound level (dB)"],
                    rng.normal(size=(n, 4)))
        raw, residual = pool.raw.copy(), pool.residual.copy()
        raw[:, [1, 3]], residual[:, [1, 3]] = rng.normal(size=(2, n, 2))
        changed = replace(pool, raw=raw, residual=residual)
        for family in HELDOUT_FAMILIES:
            with self.subTest(family=family):
                first, second = (make_listener(family, 0.7, p, 39, 30) for p in (pool, changed))
                np.testing.assert_array_equal(first.utility, second.utility)
                np.testing.assert_array_equal(first.drift, second.drift)
                np.testing.assert_array_equal(first.modes, second.modes)
