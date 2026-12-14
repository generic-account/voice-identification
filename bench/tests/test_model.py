import json
import os
import unittest

import numpy as np
from scipy.special import log_ndtr

from bench.model import LAPSES, Kernels, MixturePosterior, Model, _Data, likelihood_terms
from bench.tests import reference_model
from bench.voices import load_pool


def comparisons(pcs, count):
    rng = np.random.default_rng(1872)
    first = rng.integers(len(pcs), size=count)
    second = (first + rng.integers(1, len(pcs), size=count)) % len(pcs)
    taste = pcs[:, 0] / pcs[:, 0].std()
    choices = taste[first] - taste[second] + rng.normal(size=count) > 0
    return list(zip(first, second, choices))


class PreferenceModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(9)
        cls.pcs = rng.normal(size=(64, 10)) * np.linspace(0.25, 2, 10)
        cls.raw = rng.normal(size=(64, 18)) * np.arange(1, 19) + 2
        cls.kernels = Kernels(cls.pcs, cls.raw)

    def test_default_matches_pilot_at_every_comparison(self):
        path = os.environ.get("BENCH_VOICES")
        pcs = load_pool(path).pcs if path else self.pcs
        pilot = reference_model.Model(reference_model.Kernels(pcs), "gp")
        model = Model(Kernels(pcs), "gp")
        for trial, comparison in enumerate(comparisons(pcs, 100), 1):
            with self.subTest(trial=trial):
                pilot.add(*comparison)
                model.add(*comparison)
                np.testing.assert_array_equal(pilot.posterior.mean, model.posterior.mean)
                self.assertEqual(pilot.hyper, model.hyper)

    def assert_valid_posterior(self, model):
        p = model.posterior
        first, second = np.array([0, 7, 10]), np.array([1, 8, 11])
        self.assertTrue(np.isfinite(p.mean).all())
        covariance = p.covariance()
        self.assertTrue(np.isfinite(covariance).all())
        self.assertGreaterEqual(np.min(np.diag(covariance)), 0)
        self.assertGreaterEqual(np.linalg.eigvalsh(covariance).min(), -1e-9)
        diagonal = np.diag(covariance)
        np.testing.assert_allclose(p.pair_variance(first, second),
                                   diagonal[first] + diagonal[second] - 2 * covariance[first, second])
        probability = p.choice_probability(first, second)
        self.assertTrue(((0 < probability) & (probability < 1)).all())
        np.testing.assert_allclose(p.choice_probability(second, first), 1 - probability)
        sample = p.sample(np.random.default_rng(2), model.prior_root())
        self.assertEqual(sample.shape, p.mean.shape)
        self.assertTrue(np.isfinite(sample).all())
        json.dumps(model.hyper)

    def test_options_alone_and_combined(self):
        options = [
            {"ard": True}, {"learn_mix": True}, {"lapse": "fit"}, {"lapse": 0.0},
            {"lapse": 0.12}, {"average": "bma"}, {"inputs": "raw"},
            {"inputs": "pc10+raw"}, {"inputs": "rawpca12"}, {"additive": True},
            {"inputs": "raw", "ard": True},
            {"ard": True, "learn_mix": True, "lapse": "fit", "average": "bma",
             "inputs": "pc10+raw", "additive": True},
        ]
        for setting in options:
            with self.subTest(**setting):
                model = Model(self.kernels, "gp", **setting)
                for comparison in comparisons(self.pcs, 31):
                    model.add(*comparison)
                self.assert_valid_posterior(model)
                if setting.get("ard"):
                    dimensions = {"pc10": 10, "raw": 18, "pc10+raw": 28}
                    lengths = model.hyper["lengths"]
                    self.assertEqual(len(lengths), dimensions[setting.get("inputs", "pc10")])
                    self.assertTrue(np.isfinite(lengths).all())
                    self.assertGreater(min(lengths), 0)
                    self.assertGreater(np.ptp(lengths), 0)
                if setting.get("learn_mix"):
                    shares = [model.hyper[name] for name in ("linear", "nugget")]
                    self.assertTrue(all(0 < share < 1 for share in shares))
                    self.assertLess(sum(shares) + model.hyper.get("additive", 0), 1)
                    self.assertNotEqual(shares[0], 0.2)
                if setting.get("lapse") == "fit":
                    self.assertIn(model.hyper["lapse"], LAPSES)
                elif "lapse" in setting:
                    self.assertEqual(model.posterior.lapse, setting["lapse"])
                if setting == {"inputs": "pc10+raw"}:
                    self.assertEqual(model.hyper["split"], 0.5)
                if setting.get("average") == "bma":
                    parts = model.hyper["bma"]
                    self.assertAlmostEqual(sum(part["weight"] for part in parts), 1)
                    if setting.get("ard"):
                        self.assertTrue(all("lengths" in part for part in parts))

    def test_bma_prediction_and_sampling_use_component_weights(self):
        model = Model(self.kernels, "gp", average="bma", bma_min=0)
        for comparison in comparisons(self.pcs, 21):
            model.add(*comparison)
        p = model.posterior
        self.assertIsInstance(p, MixturePosterior)
        self.assertEqual(len(p.parts), 4)
        self.assertAlmostEqual(p.weights.sum(), 1)
        evidence = np.array([part.evidence for part in p.parts])
        weight = np.exp(evidence - evidence.max())
        np.testing.assert_allclose(p.weights, weight / weight.sum())
        means = np.array([part.mean for part in p.parts])
        np.testing.assert_allclose(p.mean, p.weights @ means)
        np.testing.assert_allclose(p.choice_probability(0, 3), p.weights @ [
            part.choice_probability(0, 3) for part in p.parts
        ])
        within = p.weights @ [part.pair_variance(0, 3) for part in p.parts]
        between = p.weights @ (means[:, 0] - means[:, 3] - (p.mean[0] - p.mean[3])) ** 2
        self.assertGreater(between, 0)
        self.assertAlmostEqual(p.pair_variance(0, 3), within + between)
        roots = model.prior_root()
        rng = np.random.default_rng(18)
        index = rng.choice(len(p.parts), p=p.weights)
        expected = p.parts[index].sample(rng, roots[index])
        np.testing.assert_array_equal(p.sample(np.random.default_rng(18), roots), expected)

    def test_raw_inputs_are_standardized_before_projection(self):
        block = self.kernels.space("raw").blocks[0]
        np.testing.assert_allclose(block.x.std(axis=0), 1)
        projected = self.kernels.space("rawpca12").blocks[0].x
        singular = np.linalg.svd(block.x, compute_uv=False)
        np.testing.assert_allclose((projected ** 2).sum(axis=0), singular[:12] ** 2)
        with self.assertRaises(ValueError):
            Model(Kernels(self.pcs), "gp", inputs="raw")
        with self.assertRaises(ValueError):
            Model(self.kernels, "gp", inputs="rawpca100")

    def test_zero_lapse_keeps_the_probit_tail(self):
        g = np.array([-30.0, 30.0])
        y = np.array([1.0, -1.0])
        log_p, gradient, fisher = likelihood_terms(g, y, lapse=0)
        self.assertAlmostEqual(log_p, 2 * log_ndtr(-30.0))
        self.assertTrue((np.abs(gradient) > 30).all())
        self.assertTrue((fisher > 0).all())

    def test_continuous_evidence_gradient(self):
        model = Model(self.kernels, "gp", inputs="pc10+raw", ard=True, learn_mix=True, additive=True)
        f, s, choices = map(np.asarray, zip(*comparisons(self.pcs, 16)))
        data = _Data(f, s, np.where(choices, 1.0, -1.0))
        rng = np.random.default_rng(27)
        for lapse in (0, 0.04, 0.15):
            with self.subTest(lapse=lapse):
                base = {**model.hyper, "lapse": lapse}
                theta = model._to_theta(base)
                theta += rng.normal(0, 0.1, len(theta))
                direction = rng.normal(size=len(theta))
                direction /= np.linalg.norm(direction)
                _, gradient = model._evidence_gradient(theta, data, base, {})
                step = 1e-4
                above = model._evidence_gradient(theta + step * direction, data, base, {})[0]
                below = model._evidence_gradient(theta - step * direction, data, base, {})[0]
                self.assertAlmostEqual(gradient @ direction, (above - below) / (2 * step), places=5)
