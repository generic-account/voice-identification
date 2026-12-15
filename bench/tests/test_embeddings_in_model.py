"""Speaker-embedding inputs for the model, embedding tastes, and their ceilings."""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import io
import json
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from bench import run
from bench.listeners import ALL_FAMILIES, make_listener
from bench.model import EMB_COMPONENTS, LEVEL_LABELS, Kernels, Model, _Data
from bench.strategies import load_strategies
from bench.tests.test_explorer_embeddings import BASE, build_fixture
from bench.tests.test_model import comparisons
from bench.voices import MIXED_PCS, Pool, load_pool, standardize, taste_pool

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "embeddings-in-model.json"


def synthetic_pool(n=72, seed=5):
    rng = np.random.default_rng(seed)
    names = ["Pitch, mean (Hz)", "F1, mean (Hz)", "F2, mean (Hz)", "F3, mean (Hz)",
             "Loudness, mean", "Equivalent sound level (dB)", *(f"m{i}" for i in range(14))]
    raw = standardize(rng.normal(size=(n, len(names))))
    pcs = rng.normal(size=(n, 10)) * np.linspace(3, 1, 10)
    emb = standardize(rng.normal(size=(n, 20)))
    design = np.column_stack([np.ones(n), pcs])
    coefficients, *_ = np.linalg.lstsq(design, raw, rcond=None)
    residual = standardize(raw - design @ coefficients)
    return Pool(list(range(n)), pcs, raw, names, residual, emb=emb,
                emb_names=[f"ECAPA {i}" for i in range(1, 21)])


class PoolLoadingTests(unittest.TestCase):
    def test_embedding_block_is_optional_and_leaves_the_pool_alone(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "voices-emb.json"
            path.write_text(json.dumps(build_fixture()))
            plain, extended = load_pool(path), load_pool(path, embedding="ECAPA")
            base = load_pool(BASE)
            self.assertIsNone(plain.emb)
            self.assertIsNone(plain.emb_names)
            self.assertEqual(extended.ids, base.ids)
            for field in ("pcs", "raw", "residual"):
                np.testing.assert_array_equal(getattr(extended, field), getattr(base, field))
                np.testing.assert_array_equal(getattr(plain, field), getattr(base, field))
            self.assertEqual(extended.emb.shape, (len(base.ids), 4))
            self.assertEqual(extended.emb_names, [f"ECAPA {i}" for i in range(1, 5)])
            self.assertEqual(load_pool(path, embedding="WavLM speaker").emb.shape, (len(base.ids), 3))
            # Rows follow the pool's voice order and the component order.
            data = build_fixture()
            columns = [i for i, axis in enumerate(data["axes"]) if axis.get("embedding") == "ECAPA"]
            by_id = {voice["id"]: voice["values"]["grandfather"] for voice in data["voices"]
                     if "grandfather" in voice["values"]}
            for row, voice in zip(extended.emb, extended.ids):
                if voice in by_id:
                    np.testing.assert_array_equal(row, [by_id[voice][i] for i in columns])
            with self.assertRaisesRegex(ValueError, "no 'Nope' embedding"):
                load_pool(path, embedding="Nope")

    @unittest.skipUnless(os.environ.get("BENCH_VOICES_EMB"), "set BENCH_VOICES_EMB to check the real file")
    def test_real_file_has_twenty_ecapa_components(self):
        pool = load_pool(os.environ["BENCH_VOICES_EMB"], embedding="ECAPA")
        self.assertEqual(pool.emb.shape, (len(pool.ids), 20))
        np.testing.assert_allclose(pool.emb.std(axis=0), 1, atol=1e-3)


class EmbeddingInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = synthetic_pool(64)
        cls.kernels = Kernels(cls.pool)

    def test_emb_block_reads_leading_components(self):
        block = self.kernels.space("emb").blocks[0]
        self.assertEqual(block.d, EMB_COMPONENTS)
        np.testing.assert_allclose(block.x, standardize(self.pool.emb[:, :EMB_COMPONENTS]))
        self.assertEqual(self.kernels.space("emb4").blocks[0].d, 4)
        three = self.kernels.space("pc10+raw+emb").blocks
        self.assertEqual([block.d for block in three], [10, 18, 10])  # raw drops two level labels
        self.assertIs(three[0], self.kernels.space("pc10").blocks[0])
        self.assertIs(three[2], block)
        for inputs in ("pc10+emb", "raw+emb", "emb20"):
            self.assertEqual(len(self.kernels.space(inputs).blocks), inputs.count("+") + 1)

    def test_bad_embedding_inputs_are_rejected(self):
        for inputs in ("emb+pc10", "emb0", "emb+raw", "pc10+emb+raw", "embx", "pc10+pc10"):
            with self.subTest(inputs=inputs), self.assertRaisesRegex(ValueError, "unknown inputs"):
                Model(self.kernels, "gp", inputs=inputs)
        with self.assertRaisesRegex(ValueError, "asks for 21 components"):
            Model(self.kernels, "gp", inputs="emb21")
        with self.assertRaisesRegex(ValueError, "need an embedding block"):
            Model(Kernels(self.pool.pcs, self.pool.raw), "gp", inputs="emb")
        with self.assertRaisesRegex(ValueError, "at most two input blocks"):
            Model(self.kernels, "gp", inputs="pc10+raw+emb", scales="multi", fine_inputs="raw")

    def test_three_blocks_equal_without_learn_mix_and_fitted_with_it(self):
        fixed = Model(self.kernels, "gp", inputs="pc10+raw+emb")
        learned = Model(self.kernels, "gp", inputs="pc10+raw+emb", learn_mix=True, evidence="ep", lapse=0.04)
        for comparison in comparisons(self.pool.pcs, 31):
            fixed.add(*comparison)
            learned.add(*comparison)
        np.testing.assert_allclose(fixed.hyper["blocks"], [1 / 3] * 3)
        weights = learned.hyper["blocks"]
        self.assertEqual(len(weights), 3)
        self.assertAlmostEqual(sum(weights), 1)
        self.assertTrue(all(0 < weight < 1 for weight in weights))
        self.assertNotEqual(tuple(weights), (1 / 3,) * 3)
        json.dumps(learned.hyper)
        mean = learned.posterior.mean
        self.assertTrue(np.isfinite(mean).all())

    def test_three_block_kernel_is_the_weighted_sum_of_blocks(self):
        model = Model(self.kernels, "gp", inputs="pc10+raw+emb", learn_mix=True)
        hyper = {**model.hyper, "blocks": (0.5, 0.3, 0.2), "length": 0.7}
        unit = model._unit(hyper)
        blocks = model.space.blocks
        w_matern = 1 - hyper["linear"] - hyper["nugget"]
        expected = sum(w * (w_matern * b.iso(0.7) + hyper["linear"] * b.linear)
                       for w, b in zip(hyper["blocks"], blocks))
        expected[np.diag_indices(len(expected))] += hyper["nugget"]
        np.testing.assert_allclose(unit, expected)
        # The grid profiles equal weights and each block at three times each other's weight.
        self.assertEqual(model._block_grid(), [(1 / 3,) * 3, (0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6)])

    def test_two_blocks_still_use_the_split(self):
        model = Model(self.kernels, "gp", inputs="pc10+emb", learn_mix=True)
        for comparison in comparisons(self.pool.pcs, 21):
            model.add(*comparison)
        self.assertIn("split", model.hyper)
        self.assertNotIn("blocks", model.hyper)

    def test_three_block_evidence_gradient(self):
        f, s, choices = map(np.asarray, zip(*comparisons(self.pool.pcs, 16)))
        data = _Data(f, s, np.where(choices, 1.0, -1.0))
        rng = np.random.default_rng(31)
        settings = (dict(evidence="hessian", learn_mix=True),
                    dict(evidence="fisher", learn_mix=True, ard=True, additive=True),
                    dict(evidence="hessian", learn_mix=True, scales="multi"))
        for setting in settings:
            model = Model(self.kernels, "gp", inputs="pc10+raw+emb4", **setting)
            base = {**model.hyper, "lapse": 0.04}
            theta = model._to_theta(base)
            theta += rng.normal(0, 0.1, len(theta))
            with self.subTest(**setting):
                _, gradient = model._evidence_gradient(theta, data, base, {})
                step = 1e-4
                finite_difference = [
                    (model._evidence_gradient(theta + offset, data, base, {})[0]
                     - model._evidence_gradient(theta - offset, data, base, {})[0]) / (2 * step)
                    for offset in step * np.eye(len(theta))
                ]
                np.testing.assert_allclose(gradient, finite_difference, atol=1e-6, rtol=1e-4)

    def test_votes_that_ignore_the_embedding_shrink_its_weight(self):
        rng = np.random.default_rng(3)
        pool = synthetic_pool(90, seed=8)
        kernels = Kernels(pool)
        taste = pool.pcs[:, 0] / pool.pcs[:, 0].std() + 0.5 * pool.pcs[:, 1] / pool.pcs[:, 1].std()
        model = Model(kernels, "gp", inputs="pc10+raw+emb", learn_mix=True, evidence="ep", lapse=0.04)
        for _ in range(160):
            i, j = rng.choice(len(taste), size=2, replace=False)
            model.add(i, j, 2 * (taste[i] - taste[j]) + rng.normal() > 0)
        pcs, raw, emb = model.hyper["blocks"]
        self.assertGreater(pcs, max(raw, emb))
        self.assertLess(emb, 0.2)


class TastePoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = synthetic_pool()

    def test_acoustic_is_the_pool_and_others_need_an_embedding(self):
        self.assertIs(taste_pool(self.pool), self.pool)
        plain = Pool(self.pool.ids, self.pool.pcs, self.pool.raw, self.pool.raw_names, self.pool.residual)
        with self.assertRaisesRegex(ValueError, "need an embedding block"):
            taste_pool(plain, "emb")
        with self.assertRaisesRegex(ValueError, "taste features"):
            taste_pool(self.pool, "wavlm")

    def test_emb_tastes_see_only_the_embedding(self):
        taste = taste_pool(self.pool, "emb")
        emb = standardize(self.pool.emb)
        np.testing.assert_allclose(taste.pcs, emb[:, :10])
        np.testing.assert_allclose(taste.raw, emb)
        self.assertEqual(taste.raw_names, self.pool.emb_names)
        # Components 1..10 are the pcs, so only 11..20 are left in the residual.
        np.testing.assert_array_equal(taste.residual[:, :10], 0)
        np.testing.assert_allclose(taste.residual[:, 10:].std(axis=0), 1)
        self.assertIsNotNone(taste.common)
        acoustic = self.pool.raw[:, :4].sum(axis=1)
        fitted = np.column_stack([np.ones(len(emb)), emb])
        projection = fitted @ np.linalg.lstsq(fitted, acoustic, rcond=None)[0]
        self.assertAlmostEqual(np.corrcoef(taste.common, projection)[0, 1], 1)

    def test_mixed_tastes_see_both_halves(self):
        taste = taste_pool(self.pool, "mixed")
        np.testing.assert_array_equal(taste.pcs[:, :MIXED_PCS], self.pool.pcs[:, :MIXED_PCS])
        halves = taste.pcs[:, :MIXED_PCS].var(axis=0).sum(), taste.pcs[:, MIXED_PCS:].var(axis=0).sum()
        self.assertAlmostEqual(*halves)
        self.assertEqual(taste.raw.shape[1], self.pool.raw.shape[1] + 20)
        self.assertEqual(taste.raw_names[:len(self.pool.raw_names)], self.pool.raw_names)
        offset = len(self.pool.raw_names)
        np.testing.assert_array_equal(taste.residual[:, offset:offset + MIXED_PCS], 0)
        self.assertIsNone(taste.common)
        self.assertTrue(LEVEL_LABELS & set(taste.raw_names))

    def test_every_family_is_defined_on_every_taste_source(self):
        for features in ("acoustic", "emb", "mixed"):
            taste = taste_pool(self.pool, features)
            for family in ALL_FAMILIES:
                with self.subTest(features=features, family=family):
                    listener = make_listener(family, 0.5, taste, np.random.SeedSequence([4, len(family)]), 50)
                    self.assertEqual(listener.utility.shape, (len(self.pool.ids),))
                    self.assertTrue(np.isfinite(listener.utility).all())
                    if family != "null":
                        self.assertGreater(listener.utility.std(), 0)

    def test_emb_tastes_live_in_the_embedding(self):
        # Monotone tastes are linear in their directions, whichever kind was drawn.
        taste = taste_pool(self.pool, "emb")
        design = np.column_stack([np.ones(len(taste.ids)), self.pool.emb])
        kinds = set()
        for seed in range(12):
            listener = make_listener("monotone", 0.5, taste, np.random.SeedSequence([9, seed]), 50)
            kinds.add(listener.description.split()[-2])
            fitted = design @ np.linalg.lstsq(design, listener.utility, rcond=None)[0]
            np.testing.assert_allclose(fitted, listener.utility, atol=1e-8)
        self.assertEqual(kinds, {"pc", "sparse", "dense"})


class RunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = synthetic_pool()
        cls.strategies = load_strategies(CONFIG)

    def test_config_holds_the_four_variants(self):
        inputs = [strategy.model_options["inputs"] for strategy in self.strategies.values()]
        self.assertEqual(inputs, ["pc10+raw", "pc10", "emb", "pc10+raw+emb"])
        reference, *others = self.strategies.values()
        self.assertEqual(reference.name, "mix-bald50-modes50-w40+ep-rawmix-lag18")
        page = load_strategies(CONFIG.parent / "round2-rawmix-lag.json")[reference.name]
        self.assertEqual(reference, page)
        for strategy in others:
            self.assertEqual({**strategy.model_options, "inputs": "pc10+raw"}, reference.model_options)
            self.assertEqual((strategy.rule, strategy.epsilon, strategy.rule_options),
                             (reference.rule, reference.epsilon, reference.rule_options))

    def test_sessions_record_taste_ceilings_and_block_weights(self):
        names = list(self.strategies)
        for features in ("acoustic", "mixed", "emb"):
            pools = (self.pool, taste_pool(self.pool, features))
            with self.subTest(features=features), patch.dict(run._state):
                run.setup(pools, features)
                job = ("multi", 0, 0, self.strategies[names[3]], 25, "tune", True)
                rows = run.session(job)
                for row in rows:
                    self.assertEqual(len(row["block_weights"]), 3)
                    self.assertAlmostEqual(sum(row["block_weights"]), 1)
                    self.assertTrue(np.isfinite(row["ceiling_emb"]))
                    if features == "acoustic":
                        self.assertNotIn("ceiling_taste", row)
                        self.assertNotIn("taste_features", row)
                    else:
                        self.assertTrue(np.isfinite(row["ceiling_taste"]))
                        self.assertEqual(row["taste_features"], features)
                wild = run.session(("wild-mix", 0, 0, self.strategies[names[2]], 10, "holdout", True))
                self.assertNotIn("block_weights", wild[0])

    def test_emb_ceiling_matches_the_taste_ceiling_for_emb_tastes(self):
        # An emb taste's own features are ECAPA 1..20; the emb ceiling sees 1..10 only.
        pools = (self.pool, taste_pool(self.pool, "emb"))
        with patch.dict(run._state):
            run.setup(pools, "emb")
            utility = standardize(self.pool.emb[:, :1])[:, 0]
            taste = run.ridge_ceiling(utility, run.taste_ceiling_kernels("monotone"))
            emb = run.ridge_ceiling(utility, run.emb_ceiling_kernels())
            self.assertGreater(taste, 0.9)
            self.assertGreater(emb, 0.9)

    def test_cli_requires_an_embedding_for_embedding_inputs_and_tastes(self):
        for argv, message in (
                (["--config", str(CONFIG), "--seed-set", "tune"], "need --embedding"),
                (["--taste-features", "emb", "--seed-set", "tune"], "needs --embedding")):
            errors = io.StringIO()
            with self.subTest(argv=argv), redirect_stderr(errors), self.assertRaises(SystemExit):
                run.main(argv)
            self.assertIn(message, errors.getvalue())


class ReportTests(unittest.TestCase):
    def rows(self):
        from bench.embeddings_report import BLOCKS_VARIANT, REFERENCE
        out = []
        for rep, (spearmans, weights) in enumerate((((0.4, 0.5), (0.3, 0.3, 0.4)),
                                                    ((0.6, 0.3), (0.5, 0.45, 0.05)))):
            for name, spearman in zip((REFERENCE, BLOCKS_VARIANT), spearmans):
                row = {"family": "monotone", "snr": 0.5, "rep": rep, "seed_set": "tune", "trial": 200,
                       "budget": 400, "strategy": name, "spearman": spearman, "taste_features": "emb",
                       "overconfidence": 0.1, "shortlists": {"plain": {"shortlist_regret": 0.1}}}
                if name == REFERENCE:
                    row.update(ceiling_raw=0.2, ceiling_taste=0.8)
                else:
                    row["block_weights"] = list(weights)
                out.append(row)
        return out

    def test_accuracy_uses_the_taste_ceiling_for_every_variant(self):
        from bench.embeddings_report import BLOCKS_VARIANT, report
        result = report(self.rows())["emb"]["standard"][200]
        self.assertAlmostEqual(result["scores"][BLOCKS_VARIANT]["accuracy"], 0.8 / 2 / 0.8)
        diff = result["differences"][BLOCKS_VARIANT]
        self.assertAlmostEqual(diff["accuracy"]["difference"], -0.2 / 2 / 0.8)
        self.assertAlmostEqual(diff["spearman"]["difference"], -0.1)
        weights = result["block_weights"][BLOCKS_VARIANT]
        np.testing.assert_allclose(weights["mean"], [0.4, 0.375, 0.225])
        self.assertEqual(weights["last_below_0.1"], 0.5)


if __name__ == "__main__":
    unittest.main()
