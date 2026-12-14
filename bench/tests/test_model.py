import json
import os
import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtr

from bench.model import (
    LAPSES, MODEL_LAPSE, NUGGETS, SCALES, Kernels, MixturePosterior, Model, Posterior, _fit_mode,
    _Data, _ObservedFactor, _evidence_at_mode, laplace, likelihood_terms, matern52,
)
from bench.tests import reference_model
from bench.voices import Pool, load_pool, standardize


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
        self.assertEqual(model.evidence, "fisher")
        self.assertEqual(model.lapse, MODEL_LAPSE)
        self.assertEqual(Model(Kernels(pcs), "gp", lapse=MODEL_LAPSE).evidence, "hessian")
        for trial, comparison in enumerate(comparisons(pcs, 100), 1):
            with self.subTest(trial=trial):
                pilot.add(*comparison)
                model.add(*comparison)
                np.testing.assert_array_equal(pilot.posterior.mean, model.posterior.mean)
                np.testing.assert_array_equal(pilot.posterior.v, model.posterior.v)
                self.assertEqual(pilot.posterior.evidence, model.posterior.evidence)
                self.assertEqual({**pilot.hyper, "lapse": MODEL_LAPSE}, model.hyper)

    def test_refit_lag_applies_prefix_winners_in_order_with_a_cold_posterior(self):
        votes = comparisons(self.pcs, 16)
        options = dict(evidence="ep", lapse=0.04)
        for lag in (2, 3):
            with self.subTest(lag=lag), patch.object(Model, "REFIT_AT", set()):
                winners = {}
                for at in (4, 6, 8):
                    prefix = Model(self.kernels, "gp", **options)
                    for vote in votes[:at]:
                        prefix.add(*vote)
                    prefix.refit(*prefix.arrays())
                    winners[at + lag] = prefix.hyper
                ref = Model(self.kernels, "gp", **options)
                model = Model(self.kernels, "gp", refit_lag=lag, **options)
                with patch.object(model, "REFIT_AT", {4, 6, 8}):
                    for count, vote in enumerate(votes, 1):
                        model.add(*vote)
                        ref.add(*vote)
                        if count in winners:
                            hyper = winners[count]
                            ref._set_members([hyper], *ref.arrays(), evidence="fisher")
                        self.assertEqual(model.hyper, ref.hyper)
                        np.testing.assert_array_equal(model.posterior.a, ref.posterior.a)
                        np.testing.assert_array_equal(model.posterior.mean, ref.posterior.mean)
                        self.assertEqual(model.posterior.evidence, ref.posterior.evidence)
                self.assertEqual(model.refit_applications, [
                    dict(refit_at=at, applied_at=at + lag) for at in (4, 6, 8)
                ])

    def test_learn_mix_lag_keeps_the_search_chain_and_applies_a_cold_fit(self):
        options = dict(evidence="ep", lapse=0.04, inputs="pc10+raw", learn_mix=True)
        baseline = Model(self.kernels, "gp", **options)
        zero = Model(self.kernels, "gp", refit_lag=0, **options)
        lagged = Model(self.kernels, "gp", refit_lag=3, **options)
        cold = Model(self.kernels, "gp", **options)
        winners = {}
        with patch.object(Model, "REFIT_AT", {4, 6, 8}):
            for count, vote in enumerate(comparisons(self.pcs, 12), 1):
                baseline.add(*vote)
                zero.add(*vote)
                lagged.add(*vote)
                cold.first.append(vote[0])
                cold.second.append(vote[1])
                cold.y.append(1.0 if vote[2] else -1.0)
                self.assertEqual(zero.hyper, baseline.hyper)
                np.testing.assert_array_equal(zero.posterior.mean, baseline.posterior.mean)
                self.assertEqual(zero.posterior.evidence, baseline.posterior.evidence)
                if count in Model.REFIT_AT:
                    self.assertEqual(lagged._isotropic, baseline._isotropic)
                    self.assertEqual(lagged._previous, baseline._previous)
                    self.assertEqual(lagged._pending_refits[-1][1], baseline.hyper)
                    winners[count + 3] = baseline.hyper
                if count in winners:
                    cold._set_members([winners[count]], *cold.arrays(), evidence="fisher")
                    self.assertEqual(lagged.hyper, cold.hyper)
                    np.testing.assert_array_equal(lagged.posterior.mean, cold.posterior.mean)
                    self.assertEqual(lagged.posterior.evidence, cold.posterior.evidence)

    def test_refit_lag_preserves_pilot_grid_when_evidence_is_unspecified(self):
        votes = comparisons(self.pcs, 13)
        model = Model(self.kernels, "gp", refit_lag=3)
        prefix = Model(self.kernels, "gp", refit_lag=0)
        for count, vote in enumerate(votes, 1):
            model.add(*vote)
            if count <= 10:
                prefix.add(*vote)
            if count < 13:
                self.assertEqual(model.hyper, {**self.kernels.default("gp"), "lapse": MODEL_LAPSE})
        self.assertEqual(model.hyper, prefix.hyper)
        self.assertEqual(prefix.refit_applications, [dict(refit_at=10, applied_at=10)])
        self.assertEqual(model.refit_applications, [dict(refit_at=10, applied_at=13)])
        cold = Posterior(model.K, model.KA, *model.arrays())
        np.testing.assert_array_equal(model.posterior.a, cold.a)

    def test_refit_lag_validation(self):
        for lag in (-1, True, 1.0, 2.5, "3", None):
            with self.subTest(lag=lag), self.assertRaisesRegex(ValueError, "nonnegative integer"):
                Model(self.kernels, "gp", refit_lag=lag)
        for options in [dict(average="bma"), dict(ard=True), dict(lapse="fit")]:
            with self.subTest(**options), self.assertRaisesRegex(ValueError, "fixed lapse"):
                Model(self.kernels, "gp", refit_lag=3, **options)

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
                    self.assertEqual(model.hyper["lapse"], model.lapse)
                    if setting.get("average") != "bma":
                        self.assertIn(model.lapse, LAPSES)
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

    def test_raw_input_spaces_exclude_exactly_the_pca_level_columns(self):
        excluded = [
            "Loudness, mean", "Loudness, 20th percentile", "Loudness, median",
            "Loudness, 80th percentile", "Loudness, 20–80 range", "Loudness, rising slope",
            "Loudness, rising slope variation", "Loudness, falling slope",
            "Loudness, falling slope variation", "Equivalent sound level (dB)",
        ]
        kept = ["Pitch, mean (Hz)", "Loudness, variation", "Loudness peaks per second"]
        names = [*excluded[:5], *kept, *excluded[5:]]
        raw = self.raw[:, :len(names)].copy()
        pool = Pool(list(range(len(raw))), self.pcs, raw, names, np.zeros_like(raw))
        kernels = Kernels(pool)
        expected = standardize(raw[:, 5:8])
        np.testing.assert_allclose(kernels.raw, expected, atol=1e-14)
        np.testing.assert_array_equal(kernels.space("pc10+raw").blocks[1].x,
                                      kernels.space("raw").blocks[0].x)
        projected = kernels.space("rawpca3").blocks[0].x
        np.testing.assert_allclose(projected @ projected.T, expected @ expected.T, atol=1e-13)
        np.testing.assert_array_equal(pool.raw, self.raw[:, :len(names)])
        if path := os.environ.get("BENCH_VOICES"):
            real = load_pool(path)
            self.assertTrue(set(excluded) <= set(real.raw_names))
            self.assertEqual(real.raw.shape[1] - Kernels(real).raw.shape[1], len(excluded))

    def test_additive_uses_axis_variance_and_pc_raw_split(self):
        gp = Model(self.kernels, "gp", additive=True, inputs="pc10+raw", learn_mix=True)
        pc, raw = gp.space.blocks
        variances = pc.x.var(axis=0)
        expected = sum(weight * matern52(np.abs(x[:, None] - x), sd)
                       for weight, x, sd in zip(variances / variances.sum(), pc.x.T, pc.sd))
        np.testing.assert_allclose(pc.additive(1.0), expected)
        for split in (0.2, 0.8):
            _, parts = gp._unit({**gp.hyper, "split": split}, parts=True)
            np.testing.assert_allclose(parts["additive"], split * expected + (1 - split) * raw.additive(1.0))

    def test_mixture_exposes_component_and_weighted_lapses(self):
        model = Model(self.kernels, "gp", average="bma", lapse="fit")
        hypers = [{**model.members[0].hyper, "lapse": value} for value in (0.0, 0.15)]
        model._set_members(hypers, *model.arrays())
        for comparison in comparisons(self.pcs, 4):
            model.add(*comparison)
        np.testing.assert_array_equal(model.posterior.component_lapses, [0.0, 0.15])
        self.assertAlmostEqual(model.lapse, 0.15 * model.posterior.weights[1])
        self.assertEqual(model.hyper["lapse"], model.posterior.lapse)

    def test_bma_learn_mix_retains_isotropic_length_diversity_and_map_weights(self):
        model = Model(self.kernels, "gp", average="bma", learn_mix=True, bma_min=0)
        for comparison in comparisons(self.pcs, 11):
            model.add(*comparison)
        self.assertGreater(len({member.hyper["length"] for member in model.members}), 1)
        self.assertTrue(any(member.log_prior < 0 for member in model.members))
        score = np.array([member.posterior.evidence + member.log_prior for member in model.members])
        weights = np.exp(score - score.max())
        np.testing.assert_allclose(model.posterior.weights, weights / weights.sum())

    def test_bma_discrete_strata_receive_identical_grids(self):
        model = Model(self.kernels, "gp", average="bma", lapse="fit", lapses=(0.0, 0.15))
        model._lapse_now = 0.15
        f, s, choices = map(np.asarray, zip(*comparisons(self.pcs, 10)))
        y = np.where(choices, 1.0, -1.0)
        with patch("bench.model._fit_mode", wraps=_fit_mode) as evaluate:
            model.refit(f, s, y)
        data = _Data(f, s, y)
        expected = [scale**2 * data.sandwich(model._unit(
            {**model.members[0].hyper, "nugget": nugget, "length": length}, data.index))
            for length, nugget, scale in product(self.kernels.lengths, NUGGETS, SCALES)]
        grids = {0.0: [], 0.15: []}
        for call in evaluate.call_args_list[:2 * len(expected)]:
            Kg, _, _, lapse = call.args[:4]
            grids[lapse].append(Kg)
        for actual in grids.values():
            np.testing.assert_array_equal(actual, expected)

    def test_covariance_cache_refreshes_on_add_and_refit(self):
        for options in ({}, {"average": "bma"}):
            with self.subTest(options=options):
                model = Model(self.kernels, "gp", **options)
                for comparison in comparisons(self.pcs, 10):
                    previous = model.posterior.covariance()
                    self.assertIs(previous, model.posterior.covariance())
                    model.add(*comparison)
                    self.assertIsNot(previous, model.posterior.covariance())
                previous = model.posterior.covariance()
                model.refit(*model.arrays())
                self.assertIsNot(previous, model.posterior.covariance())
                self.assert_valid_posterior(model)

    def test_hessian_and_fisher_evidence_on_one_comparison(self):
        variance, lapse = 8.0, 0.15
        y = np.array([1.0])

        def terms(g):
            p = lapse / 2 + (1 - lapse) * ndtr(g)
            slope = (1 - lapse) * np.exp(-g**2 / 2) / np.sqrt(2 * np.pi)
            return p, slope

        g = brentq(lambda x: x / variance - terms(x)[1] / terms(x)[0], 0, variance)
        p, slope = terms(g)
        gradient = slope / p
        mode = np.log(p) - g**2 / (2 * variance)
        for name, curvature in {"hessian": gradient * (g + gradient),
                                "fisher": slope**2 / (p * (1 - p))}.items():
            with self.subTest(evidence=name):
                a, _, _, _, evidence = laplace(np.array([[variance]]), y, lapse=lapse,
                                               fast=True, evidence=name)
                self.assertAlmostEqual(variance * a[0], g, places=7)
                self.assertAlmostEqual(evidence, mode - 0.5 * np.log1p(variance * curvature), places=8)

    def test_signed_hessian_factor_and_fallback(self):
        Kg = np.array([[3.0, 1.0], [1.0, 2.0]])
        curvature = np.array([0.5, -0.15])
        system = np.eye(2) + curvature[:, None] * Kg
        factor = _ObservedFactor(Kg, curvature)
        self.assertAlmostEqual(factor.half_logdet, 0.5 * np.linalg.slogdet(system)[1])
        np.testing.assert_allclose(factor.precision_update(), np.linalg.solve(system, np.diag(curvature)))
        # Positive determinant alone cannot detect two negative eigenvalues.
        g = np.full(2, -3.0)
        y = np.ones(2)
        Kg = np.eye(2) * 100
        log_p, gradient, fisher = likelihood_terms(g, y, 0.15)
        fit = g / 100, g, log_p, gradient, fisher
        model = Model(self.kernels, "gp", lapse=0.15)
        evidence, factor = _evidence_at_mode(Kg, fit, "hessian", model._count_evidence_fallback)
        self.assertIsNone(factor)
        self.assertEqual(model.evidence_fallbacks, 1)
        self.assertEqual(evidence, _evidence_at_mode(Kg, fit, "fisher")[0])

    def test_mode_converges_with_negative_observed_curvature_on_a_lapsed_point(self):
        Kg = np.full((10, 10), 16.0)
        y = np.array([1.0] * 9 + [-1.0])
        a, gradient, *_ = laplace(Kg, y, lapse=0.15, fast=True)
        g = Kg @ a
        self.assertLess((gradient * (g + gradient))[-1], 0)
        np.testing.assert_allclose(g, Kg @ gradient, atol=1e-8, rtol=0)

    def test_invalid_lapse_values_are_rejected(self):
        for value in (True, False, np.bool_(True), 1e-320, np.nan, np.inf, -0.1, 1.1, None):
            with self.subTest(lapse=value):
                with self.assertRaises(ValueError):
                    Model(self.kernels, "gp", lapse=value)
                with self.assertRaises(ValueError):
                    Model(self.kernels, "gp", lapse="fit", lapses=(value,))

    def test_zero_lapse_keeps_the_probit_tail(self):
        g = np.array([-30.0, 30.0])
        y = np.array([1.0, -1.0])
        log_p, gradient, fisher = likelihood_terms(g, y, lapse=0)
        self.assertAlmostEqual(log_p, 2 * log_ndtr(-30.0))
        self.assertTrue((np.abs(gradient) > 30).all())
        self.assertTrue((fisher > 0).all())

    def test_continuous_evidence_gradient(self):
        f, s, choices = map(np.asarray, zip(*comparisons(self.pcs, 16)))
        data = _Data(f, s, np.where(choices, 1.0, -1.0))
        rng = np.random.default_rng(27)
        for evidence in ("hessian", "fisher"):
            model = Model(self.kernels, "gp", inputs="pc10+raw", ard=True, learn_mix=True,
                          additive=True, evidence=evidence)
            for lapse in (0, 0.04, 0.15):
                with self.subTest(lapse=lapse, evidence=evidence):
                    base = {**model.hyper, "lapse": lapse}
                    theta = model._to_theta(base)
                    theta += rng.normal(0, 0.1, len(theta))
                    _, gradient = model._evidence_gradient(theta, data, base, {})
                    step = 1e-4
                    finite_difference = [
                        (model._evidence_gradient(theta + offset, data, base, {})[0]
                         - model._evidence_gradient(theta - offset, data, base, {})[0]) / (2 * step)
                        for offset in step * np.eye(len(theta))
                    ]
                    np.testing.assert_allclose(gradient, finite_difference, atol=1e-6, rtol=1e-4)

    def test_single_scale_matches_the_model_before_multiscale(self):
        # Recorded from the model before the scales option (commit fd75092) on this pool.
        # The same code on the real pool matched it bit for bit over 105 votes.
        expected = [
            (dict(evidence="ep", lapse=0.04, inputs="pc10+raw", learn_mix=True),
             {"scale": 4.0, "length": 0.35, "nugget": 0.35, "lapse": 0.04, "linear": 0.2, "split": 0.25},
             -29.29220290651284,
             [0.9936706600399381, -1.2408231916252659, -0.594869333690087, 1.3510575914655636,
              0.6508942767958283, -0.05451600543024941]),
            (dict(evidence="hessian", lapse=0.04, inputs="pc10+raw", learn_mix=True, additive=True),
             {"scale": 0.8510164153321068, "length": 0.35, "nugget": 0.34904438684899114, "lapse": 0.04,
              "linear": 0.21610382482058585, "additive": 0.14060903286833032, "additive_length": 0.5,
              "split": 0.23016269698311428},
             -30.170538181774674,
             [0.3596186065629989, -0.2553339837014675, -0.1118918481342776, 0.59385617249233,
              0.08608550134389661, -0.01998972298487577]),
        ]
        votes = comparisons(self.pcs, 46)
        for options, hyper, evidence, mean in expected:
            for explicit in ({}, {"scales": "single", "scale_ratio": 5.0, "fine_inputs": "raw"}):
                with self.subTest(**options, **explicit):
                    model = Model(self.kernels, "gp", **options, **explicit)
                    for vote in votes:
                        model.add(*vote)
                    self.assertEqual(model.hyper.keys(), hyper.keys())
                    for name, value in hyper.items():
                        self.assertAlmostEqual(model.hyper[name], value, delta=1e-12 * max(1, abs(value)))
                    self.assertAlmostEqual(model.posterior.evidence, evidence, delta=1e-10)
                    np.testing.assert_allclose(model.posterior.mean[:6], mean, rtol=1e-10, atol=1e-12)

    def test_multiscale_options_are_validated(self):
        for options, message in [
            (dict(scales="two"), "scales must be"),
            (dict(scales="multi", ard=True), "without ARD"),
            (dict(scales="multi", fine_inputs="raw"), "non-PC block"),
            (dict(scales="multi", fine_inputs="pcs"), "fine_inputs"),
            (dict(scales="multi", scale_ratio=1.0), "scale_ratio"),
            (dict(scales="multi", scale_ratio=True), "scale_ratio"),
            (dict(scales="multi", scale_ratio=np.inf), "scale_ratio"),
            (dict(scales="multi", scale_ratio=np.nan), "scale_ratio"),
            (dict(scales="multi", scale_ratio=0.5), "scale_ratio"),
            (dict(scales="multi", scale_ratio=100.5), "scale_ratio"),
            (dict(scales="multi3", scale_ratio=1e155), "scale_ratio"),
        ]:
            with self.subTest(**options), self.assertRaisesRegex(ValueError, message):
                Model(self.kernels, "gp", **options)
        with self.assertRaisesRegex(ValueError, "gp family"):
            Model(self.kernels, "ideal", scales="multi")
        # The largest allowed ratio still gives a finite kernel and a fit at L / ratio^2.
        model = Model(self.kernels, "gp", scales="multi3", scale_ratio=100, learn_mix=True)
        for comparison in comparisons(self.pcs, 10):
            model.add(*comparison)
        self.assertTrue(np.all(np.isfinite(model._unit(model.hyper))))
        self.assert_valid_posterior(model)

    def test_multiscale_grid_hands_on_the_best_length_and_fine_pair(self):
        # Page-model options on 10 and 30 votes. Before the pair was re-profiled, the grid
        # stage kept (0.35, 0.40) at 10 votes (EP -6.9164) and (0.7, 0.05) at 30 (-18.2631)
        # while (1.4, 0.05) at the same final settings scored -6.9013 and -17.9435.
        from bench.model import FINE_SHARES
        for count in (10, 30):
            with self.subTest(count=count):
                model = Model(self.kernels, "gp", evidence="ep", inputs="pc10+raw", learn_mix=True,
                              scales="multi")
                handed_on = []
                original = model._continuous_candidates

                def capture(data, base, *rest):
                    handed_on.append(dict(base))
                    return original(data, base, *rest)

                votes = comparisons(self.pcs, count)
                f, s, choices = map(np.asarray, zip(*votes))
                y = np.where(choices, 1.0, -1.0)
                with patch.object(model, "_continuous_candidates", capture):
                    model._refit_options(f, s, y, select_only=True)
                base = handed_on[-1]
                data = _Data(f, s, y)

                def ep(hyper):
                    Kg = hyper["scale"] ** 2 * data.sandwich(model._unit(hyper, data.index))
                    fit = _fit_mode(Kg, data.y, None, hyper["lapse"], fast=True)
                    return model._refit_score(Kg, data.y, hyper["lapse"], fit)

                scores = {(length, fine): ep({**base, "length": length, "fine": fine})
                          for length in self.kernels.lengths for fine in FINE_SHARES}
                self.assertEqual(max(scores, key=scores.get), (base["length"], base["fine"]))
                self.assertEqual((base["length"], base["fine"]), (1.4, 0.05))
                self.assertEqual(model.evidence_fallbacks, 0)

    def test_multiscale_unit_kernel_splits_the_matern_part(self):
        model = Model(self.kernels, "gp", inputs="pc10+raw", scales="multi3", scale_ratio=2.0)
        pc, raw = model.space.blocks
        hyper = dict(model.hyper, length=1.4, nugget=0.1, linear=0.2, split=0.3, fine=0.25, fine2=0.15)
        unit = model._unit(hyper)

        def iso(multiple):
            return 0.3 * pc.iso(multiple) + 0.7 * raw.iso(multiple)

        linear = 0.3 * pc.linear + 0.7 * raw.linear
        expected = 0.7 * (0.6 * iso(1.4) + 0.25 * iso(0.7) + 0.15 * iso(0.35)) + 0.2 * linear + 0.1 * np.eye(64)
        np.testing.assert_allclose(unit, expected, atol=1e-14)
        raw_only = Model(self.kernels, "gp", inputs="pc10+raw", scales="multi", fine_inputs="raw")
        hyper = dict(raw_only.hyper, length=0.7, nugget=0.1, linear=0.2, split=0.3, fine=0.4)
        expected = (0.7 * (0.6 * (0.3 * pc.iso(0.7) + 0.7 * raw.iso(0.7)) + 0.4 * raw.iso(0.7 / 3))
                    + 0.2 * linear + 0.1 * np.eye(64))
        np.testing.assert_allclose(raw_only._unit(hyper), expected, atol=1e-14)

    def test_multiscale_models_fit_and_predict(self):
        for setting in (dict(scales="multi"), dict(scales="multi", learn_mix=True, average="bma"),
                        dict(scales="multi3", learn_mix=True, inputs="pc10+raw", fine_inputs="raw",
                             evidence="ep", lapse=0.04, refit_lag=3)):
            with self.subTest(**setting):
                model = Model(self.kernels, "gp", **setting)
                for comparison in comparisons(self.pcs, 31):
                    model.add(*comparison)
                self.assert_valid_posterior(model)
                for name in model.fine_names:
                    self.assertTrue(0 < model.hyper[name] < 1)
                if not setting.get("learn_mix"):
                    from bench.model import FINE_SHARES
                    self.assertIn(model.hyper["fine"], FINE_SHARES)

    def test_fine_share_follows_detail_in_the_votes(self):
        # Tastes drawn from a long Matern, alone or plus a component at 1/6 of its length,
        # on 80 voices spread over two axes. Votes at high signal to noise.
        def fitted_fine(kind, seed):
            rng = np.random.default_rng(seed)
            pcs = rng.normal(size=(80, 10)) * np.r_[1.0, 1.0, np.full(8, 0.05)]
            kernels = Kernels(pcs)
            block = kernels.block("pc10")
            draw = lambda length: np.linalg.cholesky(  # noqa: E731
                matern52(block.distance, length * block.median_distance) + 1e-8 * np.eye(80)) @ rng.normal(size=80)
            u = draw(1.4)
            if kind == "detail":
                u = 0.8 * u + 0.6 * draw(1.4 / 6)
            u = 3 * (u - u.mean()) / u.std()
            first = rng.integers(80, size=300)
            second = (first + rng.integers(1, 80, size=300)) % 80
            chose = u[first] - u[second] + rng.normal(size=300) > 0
            model = Model(kernels, "gp", evidence="hessian", lapse=0.04, learn_mix=True,
                          scales="multi", scale_ratio=6.0)
            model.first, model.second, model.y = list(first), list(second), list(np.where(chose, 1.0, -1.0))
            model.refit(*model.arrays())
            return model.hyper["fine"]

        # Starts at FINE_SHARES[1] = 0.2 in the grid stage, so both directions are learned.
        smooth = [fitted_fine("smooth", seed) for seed in range(5)]
        detail = [fitted_fine("detail", seed) for seed in range(5)]
        self.assertLess(max(smooth), 0.05)
        self.assertGreater(np.mean(detail), 4 * np.mean(smooth))
        # Detail is not always identifiable from 300 votes; most draws show it.
        self.assertGreaterEqual(sum(fine > 2 * max(smooth) for fine in detail), 3)

    def test_multiscale_evidence_gradient(self):
        f, s, choices = map(np.asarray, zip(*comparisons(self.pcs, 16)))
        data = _Data(f, s, np.where(choices, 1.0, -1.0))
        rng = np.random.default_rng(31)
        settings = [
            dict(scales="multi", fine_inputs="all", additive=True),
            dict(scales="multi", fine_inputs="raw"),
            dict(scales="multi3", fine_inputs="all", scale_ratio=2.0),
            dict(scales="multi3", fine_inputs="raw", additive=True),
        ]
        for setting, evidence in product(settings, ("hessian", "fisher")):
            model = Model(self.kernels, "gp", inputs="pc10+raw", learn_mix=True, evidence=evidence,
                          **setting)
            self.assertEqual(len(model._to_theta(model.hyper)), 5 + len(model.fine_names)
                             + setting.get("additive", False))
            for lapse in (0, 0.04):
                with self.subTest(lapse=lapse, evidence=evidence, **setting):
                    # The longest grid length keeps the short components well away from a nugget.
                    base = {**model.hyper, "lapse": lapse, "length": 1.4}
                    theta = model._to_theta(base)
                    np.testing.assert_allclose(model._to_theta(model._from_theta(theta, base)), theta,
                                               atol=1e-12)
                    theta += rng.normal(0, 0.1, len(theta))
                    _, gradient = model._evidence_gradient(theta, data, base, {})
                    step = 1e-4
                    finite_difference = [
                        (model._evidence_gradient(theta + offset, data, base, {})[0]
                         - model._evidence_gradient(theta - offset, data, base, {})[0]) / (2 * step)
                        for offset in step * np.eye(len(theta))
                    ]
                    np.testing.assert_allclose(gradient, finite_difference, atol=1e-6, rtol=1e-4)
