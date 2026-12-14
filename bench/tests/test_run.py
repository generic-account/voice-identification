import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from bench import run
from bench.listeners import FAMILIES, HELDOUT_FAMILIES, Listener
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

    def test_all_seed_streams_and_their_children_are_disjoint(self):
        states = {}
        for seed_set in run.SEED_SETS:
            for family in (*FAMILIES, *HELDOUT_FAMILIES):
                for snr_index in range(4):
                    for rep in (0, 1, 2, 7, 32, 103, 1000, 2**32):
                        args = (family, snr_index, rep, seed_set)
                        parent = run.listener_seed_sequence(*args)
                        streams = [*parent.spawn(3), run.shortlist_seed_sequence(*args)]
                        for name in (*STRATEGIES, "custom"):
                            streams.append(run.selector_seed_sequence(*args, name))
                        for stream in streams:
                            for seed in (stream, *stream.spawn(2)):
                                state = tuple(seed.generate_state(4))
                                previous = states.setdefault(state, seed_set)
                                # Within-pilot child aliases are part of the legacy seed scheme.
                                self.assertEqual(previous, seed_set, (args, seed.entropy, seed.spawn_key))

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
            "warmup": 2, "mix": {"eubo": 1},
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
        cls.pool = Pool(list(range(n)), rng.normal(size=(n, 10)), rng.normal(size=(n, 88)),
                        [], rng.normal(size=(n, 88)))
        with patch.object(run, "load_pool", return_value=cls.pool):
            run.setup()

    def test_seed_set_restrictions_apply_at_cli_and_session_entry_points(self):
        cases = [
            *(("wild-gp", seed_set, "held-out families require --seed-set holdout")
              for seed_set in ("pilot", "tune", "confirm")),
            ("monotone", "holdout", "--seed-set holdout is reserved for held-out families"),
        ]
        for family, seed_set, message in cases:
            errors = io.StringIO()
            with self.subTest(family=family, seed_set=seed_set):
                with redirect_stderr(errors), self.assertRaises(SystemExit) as failure:
                    run.main(["--seed-set", seed_set, "--families", family])
                self.assertEqual(failure.exception.code, 2)
                self.assertIn(message, errors.getvalue())
                with self.assertRaisesRegex(ValueError, message):
                    run.session((family, 0, 0, STRATEGIES["random"], 10, seed_set, False))

    def test_all_wild_families_run_on_a_voice_fixture(self):
        config = Path(__file__).resolve().parents[1] / "configs" / "round2-rawmix-lag.json"
        page = "mix-bald50-modes50-w40+ep-rawmix-lag18"
        fixture = {
            "axes": [{"group": group, "label": str(i)}
                     for group, matrix in (("PCA", self.pool.pcs), ("Measurements", self.pool.raw))
                     for i in range(matrix.shape[1])],
            "voices": [{"id": i, "values": {"grandfather": values.tolist()}}
                       for i, values in enumerate(np.column_stack((self.pool.pcs, self.pool.raw)))],
        }
        with TemporaryDirectory() as root:
            voices, output = Path(root) / "voices.json", Path(root) / "results.jsonl"
            voices.write_text(json.dumps(fixture))
            with patch.dict(os.environ, BENCH_VOICES=str(voices)), redirect_stdout(io.StringIO()):
                run.main(["--seed-set", "holdout", "--families", *HELDOUT_FAMILIES, "--snr", "0",
                          "--reps", "1", "--budget", "30", "--strategies", page, "random",
                          "--config", str(config), "--workers", "2", "--out", str(output)])
            rows = list(run.read_rows(output))
        self.assertCountEqual([(row["family"], row["strategy"], row["trial"]) for row in rows],
                              [(family, strategy, trial) for family in HELDOUT_FAMILIES
                               for strategy in (page, "random") for trial in (10, 25)])
        for row in rows:
            self.assertEqual((row["seed_set"], row["budget"]), ("holdout", 30))
            self.assertTrue(np.isfinite(row["spearman"]))
            self.assertTrue(np.isfinite(row["shortlist_regret"]))
            if "mode_coverage" in row:
                self.assertIn("mode_coverage_oracle", row)
            if row["strategy"] == page:
                self.assertTrue(np.isfinite(row["ceiling"]))
                self.assertTrue(np.isfinite(row["ceiling_raw"]))

    def test_short_session_is_deterministic(self):
        job = ("multi", 2, 0, STRATEGIES["gp-bald"], 10, "confirm", True)
        first, second = (run.session(job)[0] for _ in range(2))
        for row in (first, second):
            del row["seconds"]
            del row["ceiling_seconds"]
        self.assertEqual(first, second)
        self.assertEqual(first["strategy_config"]["name"], "gp-bald")
        self.assertEqual(first["seed_set"], "confirm")
        self.assertTrue(np.isfinite(first["ceiling_raw"]))
        self.assertTrue(all("mode_coverage" in item for item in first["shortlists"].values()))

    def test_separate_taste_pool_preserves_model_inputs_and_requires_ordered_ids(self):
        taste = replace(self.pool, pcs=-self.pool.pcs, raw=-self.pool.raw)
        job = ("monotone", 0, 0, STRATEGIES["gp-bald"], 10, "tune", False)
        with (patch.dict(run._state), patch.dict(os.environ, BENCH_TASTE_VOICES="taste.json"),
              patch.object(run, "load_pool", side_effect=[self.pool, taste]),
              patch.object(run, "make_listener", wraps=run.make_listener) as make_listener):
            run.setup()
            run.session(job)
            self.assertIs(make_listener.call_args.args[2], taste)
            self.assertIs(run._state["pool"], self.pool)
        reversed_ids = replace(taste, ids=taste.ids[::-1])
        with (patch.dict(os.environ, BENCH_TASTE_VOICES="taste.json"),
              patch.object(run, "load_pool", side_effect=[self.pool, reversed_ids])):
            with self.assertRaisesRegex(ValueError, "identical ordered voice IDs"):
                run.load_pools()

    def test_oracle_scores_one_mode_against_utility_at_the_checkpoint(self):
        utility = np.arange(len(self.pool.ids), dtype=float)
        listener = Listener("multi", 0.5, utility, -2 * utility, 1, 0, 0, 0, 20,
                            modes=[utility < 10])
        model = Model(run._state["kernels"], "gp")
        model.add(0, 1, True)
        pairs = (np.array([0]), np.array([1]))
        row = run.measure(listener, model, 20, pairs, np.random.default_rng(0))
        self.assertEqual(row["mode_coverage_oracle"], 1)
        self.assertNotIn("mode_coverage", row)

    def test_ceilings_are_calculated_once_by_first_requested_strategy(self):
        with TemporaryDirectory() as root:
            output = Path(root) / "results.jsonl"
            with (patch.object(run, "Workers") as pool,
                  patch.object(run, "ceiling", return_value=0.6) as pc,
                  patch.object(run, "ridge_ceiling", return_value=0.8) as raw,
                  patch.object(run.time, "perf_counter", side_effect=[0, 1, 2, 3, 4, 8])):
                workers = pool.return_value.__enter__.return_value
                workers.imap_unordered.side_effect = lambda run_job, jobs: map(run_job, jobs)
                run.main(["--families", "monotone", "--snr", "2", "--reps", "1", "--budget", "10",
                          "--strategies", "random", "gp-bald", "--workers", "2", "--seed-set", "confirm",
                          "--out", str(output)])
            rows = list(run.read_rows(output))
        pc.assert_called_once()
        raw.assert_called_once()
        candidate, reference = rows  # The worker queue puts gp-bald first.
        self.assertEqual(candidate["strategy"], "gp-bald")
        self.assertEqual(candidate["seconds"], 1)
        for field in ("ceiling", "ceiling_raw", "ceiling_seconds"):
            self.assertIsNone(candidate[field])
        self.assertEqual(reference["strategy"], "random")
        self.assertEqual(reference["ceiling"], 0.6)
        self.assertEqual(reference["ceiling_raw"], 0.8)
        self.assertEqual(reference["seconds"], 1)
        self.assertEqual(reference["ceiling_seconds"], 4)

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
