import io
import json
import unittest
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import ndtr

from bench.ep import fit_ep
from bench.evidence_check import METHODS, importance_reference, main
from bench.model import LAPSES, SCALES, Kernels, MixturePosterior, Model, _fit_mode, _Data
from bench.tests.test_model import comparisons
from bench.voices import Pool


def quadrature(basis, y, lapse):
    nodes, weights = hermgauss(80)
    indices = np.array(list(product(range(len(nodes)), repeat=basis.shape[1])))
    g = np.sqrt(2) * nodes[indices] @ basis.T
    likelihood = np.prod(lapse / 2 + (1 - lapse) * ndtr(y * g), axis=1)
    return np.log(np.prod(weights[indices] / np.sqrt(np.pi), axis=1) @ likelihood)


class EvidenceTests(unittest.TestCase):
    def test_ep_and_importance_evidence_against_quadrature(self):
        cases = [
            (np.array([[3.0]]), [1.0], 0.15),
            (np.array([[1.3], [-0.7]]), [1.0, 1.0], 0.15),  # singular prior
            (np.array([[1.2, 0, 0], [0.7, 0.9, 0], [-0.4, 0.5, 1.1]]), [1.0, -1.0, 1.0], 0.0),
            (np.array([[2.0], [3.0], [3.0]]), [1.0, 1.0, -1.0], 0.15),  # skipped site
        ]
        for basis, y, lapse in cases:
            with self.subTest(trials=len(y), lapse=lapse, dimension=basis.shape[1]):
                y = np.asarray(y)
                expected = quadrature(basis, y, lapse)
                ep = fit_ep(basis @ basis.T, y, lapse)
                self.assertTrue(ep.converged)
                self.assertEqual(len(ep.mean), basis.shape[1])
                self.assertLess(abs(ep.log_evidence - expected), 0.02)
                reference = importance_reference(ep, y, lapse, np.random.default_rng(18),
                                                 min_samples=16384, max_samples=16384, target_se=0.02)
                self.assertTrue(reference["target_met"])
                self.assertLess(abs(reference["log_evidence"] - expected), 4 * reference["mc_se"])

    def test_ep_refit_argmax_and_hessian_fallback(self):
        pcs = np.random.default_rng(17).normal(size=(20, 10))
        kernels = Kernels(pcs)
        model = Model(kernels, "item", lapse="fit", evidence="ep")
        for comparison in comparisons(pcs, 10):
            model.add(*comparison)
        f, s, y = model.arrays()
        data = _Data(f, s, y)
        unit = data.sandwich(np.eye(len(data.index)))
        expected = max((fit_ep(scale**2 * unit, y, lapse).log_evidence, scale, lapse)
                       for scale, lapse in product(SCALES, LAPSES))
        self.assertEqual((model.hyper["scale"], model.lapse), expected[1:])
        self.assertAlmostEqual(model.posterior.evidence, expected[0])
        same_kernel = model.members[0]
        baseline = Model(kernels, "item", lapse=model.lapse, evidence="hessian")
        baseline._set_members([same_kernel.hyper], f, s, y)
        np.testing.assert_allclose(model.posterior.mean, baseline.posterior.mean, atol=1e-8)
        np.testing.assert_allclose(model.posterior.v, baseline.posterior.v, atol=1e-8)

        with patch("bench.model.fit_ep", side_effect=lambda *args: fit_ep(*args, max_sweeps=1)):
            fallback = model._refit_score(unit, y, 0.04, _fit_mode(unit, y, None, 0.04, fast=True))
        self.assertEqual(model.evidence_fallbacks, 1)
        baseline._set_members([dict(scale=1.0, lapse=0.04)], f, s, y)
        self.assertEqual(fallback, baseline.posterior.evidence)

    def test_ep_continuous_bma_runs_only_at_refits(self):
        pcs = np.random.default_rng(17).normal(size=(30, 10))
        model = Model(Kernels(pcs), "gp", ard=True, learn_mix=True, lapse="fit",
                      average="bma", evidence="ep", fit_iterations=3)
        choices = comparisons(pcs, 11)
        with patch("bench.model.fit_ep", wraps=fit_ep) as evaluate:
            for comparison in choices[:10]:
                model.add(*comparison)
            self.assertTrue(evaluate.called)
            count = evaluate.call_count
            self.assertIsInstance(model.posterior, MixturePosterior)
            self.assertGreater(len(model.members), 1)
            self.assertTrue(all("lengths" in member.hyper for member in model.members))
            f, s, y = model.arrays()
            for member in model.members:
                Kg = member.KA[f] - member.KA[s]
                self.assertAlmostEqual(member.posterior.evidence, fit_ep(Kg, y, member.lapse).log_evidence)
            score = np.array([m.posterior.evidence + m.log_prior for m in model.members])
            weights = np.exp(score - score.max())
            np.testing.assert_allclose(model.posterior.weights, weights / weights.sum())
            model.add(*choices[-1])
            self.assertEqual(evaluate.call_count, count)

    def test_evidence_check_tiny_run_and_summary(self):
        rng = np.random.default_rng(9)
        pcs, raw = rng.normal(size=(32, 10)), rng.normal(size=(32, 6))
        pool = Pool(list(range(len(pcs))), pcs, raw, [], raw.copy())
        with TemporaryDirectory() as directory, patch("bench.evidence_check.load_pool", return_value=pool):
            output = Path(directory) / "results.jsonl"
            main(["--families", "monotone", "--snr", "3", "--lapses", "0.03", "--trials", "3",
                  "--first-rep", "7", "--reps", "1", "--min-samples", "256", "--max-samples", "256",
                  "--out", str(output)])
            row = json.loads(output.read_text())
            summary = io.StringIO()
            with redirect_stdout(summary):
                main(["--summarize", str(output)])
        self.assertEqual((row["trial"], row["true_lapse"], row["rep"], row["seed_set"]), (3, 0.03, 7, "tune"))
        self.assertEqual(len(row["candidates"]), len(LAPSES) * len(SCALES))
        for candidate in row["candidates"]:
            reference = candidate["scores"]["reference"]
            self.assertEqual(reference["samples"], 256)
            self.assertTrue(np.isfinite(reference["mc_se"]))
        for method in METHODS:
            self.assertIn(f"| {method} | 3 | 0.03 |", summary.getvalue())
            result = row["methods"][method]
            self.assertGreaterEqual(result["regret"], 0)
            self.assertGreater(result["seconds_per_candidate"], 0)
