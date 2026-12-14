import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from bench.results import resume_key
from bench.summarize import accuracy_rows, agreement, main, paired_differences, print_report, summarize


def row(strategy, rep, accuracy, *, family="multi", seed_set="tune", trial=100):
    return dict(family=family, snr=0.7000000000000001, rep=rep, seed_set=seed_set,
                strategy=strategy, trial=trial, ceiling=0.5, spearman=accuracy / 2,
                shortlists={"plain": {"mode_coverage": 0.5, "shortlist_regret": 0.25}})


class SummaryTest(unittest.TestCase):
    def test_paired_diff_through_json_cli(self):
        rows = [
            row("random", 0, 0.25), row("candidate", 0, 0.5),
            row("random", 1, 0.5), row("candidate", 1, 0.75),
            row("candidate", 2, 1.0),
            row("random", 2, 0.25, seed_set="confirm"),
            row("candidate", 2, 0.25, seed_set="confirm"),
        ]
        self.assertEqual(agreement(0.7000000000000001), "75%")
        with TemporaryDirectory() as root:
            paths = [Path(root) / f"{i}.jsonl" for i in range(2)]
            for path, group in zip(paths, (rows[:3], rows[3:]), strict=True):
                path.write_text("".join(json.dumps(item) + "\n" for item in group))
            output = io.StringIO()
            with redirect_stdout(output):
                main([*map(str, paths), "--seed-set", "tune", "--strategies", "candidate", "--json"])
        seeds = json.loads(output.getvalue())["seed_sets"]
        self.assertEqual(set(seeds), {"tune"})
        at_100 = seeds["tune"]["checkpoints"]["100"]
        self.assertEqual(set(at_100["strategies"]), {"candidate"})
        self.assertEqual(at_100["paired_differences"]["candidate"]["accuracy"],
                         {"difference": 0.25, "low": 0.25, "high": 0.25, "n": 2})

    def test_composite_weights_families_equally(self):
        rows = []
        for trial in (100, 200):
            for family, count, accuracy, coverage, regret, recall in (
                ("multi", 4, 0.75, 0.25, 0.5, 0.875),
                ("shared", 1, 0.5, 0.75, 0.25, 0.5),
                ("peak", 1, 0.25, None, 0, 0.125),
            ):
                for rep in range(count):
                    rows.append({**row("candidate", rep, accuracy, family=family, trial=trial),
                                 "shortlists": {"plain": {"mode_coverage": coverage, "shortlist_regret": regret}},
                                 "top20_recall": recall, "excess_logloss": recall, "shortlist_regret": regret,
                                 "mode_coverage": coverage})
                    rows.append({**row("random", rep, 0.25, family=family, trial=trial),
                                 "shortlists": {"plain": {"mode_coverage": 0 if coverage is not None else None,
                                                          "shortlist_regret": 0}}})
            rows.extend({**row(name, 0, 1, family="null", trial=trial), "overconfidence": honesty}
                        for name, honesty in (("candidate", 0.375), ("random", 0.125)))
        report, display = summarize(rows)
        checkpoint = report["tune"]["checkpoints"][100]
        candidate = checkpoint["strategies"]["candidate"]
        self.assertEqual(candidate["accuracy"], 0.5)
        self.assertEqual(candidate["worst_family"], "peak")
        self.assertEqual(candidate["honesty"], 0.375)
        self.assertEqual(candidate["shortlists"]["plain"]["mode_coverage"], 0.5)
        self.assertEqual(candidate["shortlists"]["plain"]["shortlist_regret"], 0.25)
        self.assertEqual(report["tune"]["tuning_composite"]["candidate"]["plain"], 0.5)
        for metric, expected, n in (
            ("accuracy", 0.25, 6), ("worst_family_accuracy", 0, 6), ("honesty", 0.25, 1),
            ("plain mode_coverage", 0.5, 5), ("plain shortlist_regret", 0.25, 6),
        ):
            with self.subTest(metric=metric):
                self.assertEqual(checkpoint["paired_differences"]["candidate"][metric],
                                 {"difference": expected, "low": expected, "high": expected, "n": n})

        output = io.StringIO()
        with redirect_stdout(output):
            print_report(report, display)
        for heading, value in (("Top-20 recall", "0.500"), ("Excess log-loss on held-out pairs (bits)", "0.500"),
                               ("Shortlist regret for the original diverse top 10", "0.250"),
                               ("Liked areas found with the original diverse top 10", "0.500")):
            with self.subTest(heading=heading):
                section = output.getvalue().split(f"### {heading}\n")[1].split("### ")[0]
                self.assertIn(f"| candidate | {value} | {value} |", section)

    def test_heldout_scorecard_is_separate_from_standard_composite(self):
        standard, wild = [], []
        for trial in (100, 200):
            for strategy in ("random", "candidate"):
                standard.append(row(strategy, 0, 0.5, family="multi", seed_set="holdout", trial=trial))
                for family, accuracy in (("wild-gp", 0.25), ("wild-net", 0.75)):
                    wild.append({**row(strategy, 0, accuracy if strategy == "candidate" else 0.5,
                                       family=family, seed_set="holdout", trial=trial),
                                 "ceiling_raw": 0.875, "mode_coverage": 0.625,
                                 "mode_coverage_oracle": 0.75 if family == "wild-gp" else 1.0,
                                 "shortlists": {"plain": {"mode_coverage": 0.625, "shortlist_regret": 0.125}}})
        report, display = summarize(standard + wild)
        card = report["holdout"]
        ordinary = summarize(standard)[0]["holdout"]
        for key in ("checkpoints", "tuning_composite"):
            self.assertEqual(card[key], ordinary[key])
        checkpoint = card["heldout"]["checkpoints"][200]
        scores = checkpoint["strategies"]["candidate"]
        self.assertEqual(scores["worst_family"], "wild-gp")
        self.assertEqual(scores["per_family"], {"wild-gp": 0.25, "wild-net": 0.75})
        self.assertEqual(scores["shortlists"]["plain"]["mode_coverage"], 0.625)
        self.assertEqual(scores["mode_coverage_oracle"], 0.875)
        self.assertIsNone(scores["shortlists"]["plain"]["composite"])
        self.assertEqual(checkpoint["paired_differences"]["candidate"]["accuracy"]["n"], 2)
        self.assertEqual(summarize(wild)[0]["holdout"]["tuning_composite"], {})

        output = io.StringIO()
        with redirect_stdout(output):
            print_report(report, display)
        standard_md, wild_md = output.getvalue().split("## Held-out wild tastes")
        self.assertNotIn("wild-gp", standard_md)
        self.assertNotIn("Liked areas found by the true top 10", standard_md)
        self.assertIn("| wild-gp | 0.500 | 0.500 | 0.500 | 0.875 |", wild_md)
        self.assertIn("| candidate | 0.500 | wild-gp | 0.250 |", wild_md)
        self.assertIn("Liked areas found by the true top 10", wild_md)
        self.assertIn("| candidate | plain | 0.625 | 0.875 | 0.125 |", wild_md)
        self.assertNotIn("Composite", wild_md)

    def test_paired_intervals_are_deterministic_when_rows_are_shuffled(self):
        rows = []
        for family, count in (("shared", 3), ("multi", 5)):
            for rep in range(count):
                rows.extend([row("random", rep, rep / 10, family=family),
                             {**row("candidate", rep, rep / 5, family=family),
                              "shortlists": {"plain": {"shortlist_regret": rep / 10, "mode_coverage": rep / 5}}}])
        self.assertEqual(summarize(rows)[0], summarize(reversed(rows))[0])

    def test_budget_selection_and_isolation(self):
        archived = row("random", 0, 0.5, seed_set="pilot")
        other_budget = {**archived, "rep": 1, "budget": 400}
        cases = ([archived, other_budget], [archived, {**other_budget, "strategy": "candidate"}])
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, r"pilot.*200, 400.*--budget"):
                summarize(rows)
        with TemporaryDirectory() as root:
            path = Path(root) / "results.jsonl"
            path.write_text("".join(json.dumps(item) + "\n" for item in cases[0]))
            output, errors = io.StringIO(), io.StringIO()
            with redirect_stderr(errors), self.assertRaises(SystemExit) as failure:
                main([str(path), "--json"])
            self.assertNotEqual(failure.exception.code, 0)
            self.assertIn("Select one with --budget", errors.getvalue())
            with redirect_stdout(output):
                main([str(path), "--budget", "200", "--json"])
            report = json.loads(output.getvalue())["seed_sets"]["pilot"]
            self.assertEqual(report["budget"], 200)
            self.assertEqual(report["checkpoints"]["100"]["strategies"]["random"]["accuracy"], 0.5)
        report, _ = summarize([archived, {**other_budget, "seed_set": "confirm"}])
        self.assertEqual({seed: card["budget"] for seed, card in report.items()}, {"pilot": 200, "confirm": 400})

    def test_pairing_uses_archived_budget_without_a_wildcard(self):
        reference = {**row("random", 0, 0.5, seed_set="pilot"), "accuracy": 0.5}
        candidate = {**reference, "strategy": "candidate", "accuracy": 0.75}
        for budget in (50, 400):
            self.assertEqual(paired_differences([{**candidate, "budget": budget}], [reference]), {})
        paired = paired_differences([{**candidate, "budget": 200}], [reference])
        self.assertEqual(paired["accuracy"]["difference"], 0.25)

    def test_strategy_config_identity_normalizes_nested_numbers_and_key_order(self):
        original = {**row("random", 0, 0.5), "strategy_config": {"epsilon": 0, "options": [4, {"x": 1.5}]}}
        equivalent = {**original, "strategy_config": {"options": [4.0, {"x": 1.5}], "epsilon": -0.0}}
        self.assertEqual(resume_key(original), resume_key(equivalent))
        _, display = summarize([original, equivalent])
        self.assertEqual(len(display["tune"]), 1)
        for config in ({"options": [4, {"x": 1.5}], "epsilon": False}, {"epsilon": 0.1}):
            with self.assertRaisesRegex(ValueError, "multiple configs"):
                summarize([original, {**original, "rep": 1, "strategy_config": config}])

    def test_archived_and_configured_rows_for_the_same_name_are_rejected(self):
        archived = row("random", 0, 0.5, seed_set="pilot")
        configured = {**archived, "rep": 1, "strategy_config": {"epsilon": 0}, "budget": 200}
        with self.assertRaisesRegex(ValueError, "random.*both with and without strategy_config"):
            summarize([archived, configured])
        report, _ = summarize([archived, {**configured, "seed_set": "confirm"}])
        self.assertEqual(set(report), {"pilot", "confirm"})

    def test_both_ceilings_join_across_filtered_strategies_without_crossing_seed_sets(self):
        reference = {**row("random", 0, 0.5, seed_set="pilot"), "ceiling": None,
                     "ceiling_pcs": 0.5, "ceiling_raw": 0.75}
        candidate = {**row("candidate", 0, 0.5, seed_set="pilot"), "ceiling": None, "ceiling_raw": None}
        _, display = summarize([candidate, reference, {**candidate, "seed_set": "tune"}], ["candidate"])
        joined, = display["pilot"]
        self.assertEqual((joined["accuracy"], joined["ceiling_pc"], joined["ceiling_raw"]), (0.5, 0.5, 0.75))
        self.assertIsNone(display["tune"][0]["ceiling_raw"])

    def test_accuracy_requires_a_positive_ceiling(self):
        for cap in (None, float("nan"), 0, -0.5):
            with self.subTest(cap=cap):
                result, = accuracy_rows([{**row("candidate", 0, 0.5), "ceiling": cap}])
                self.assertIsNone(result["accuracy"])


if __name__ == "__main__":
    unittest.main()
