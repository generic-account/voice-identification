import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from bench.summarize import agreement, main, summarize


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
        rows = [row("candidate", rep, 0.75, trial=trial)
                for rep in range(4) for trial in (100, 200)]
        rows.extend(row("candidate", 0, 0.25, family="peak", trial=trial) for trial in (100, 200))
        report, _ = summarize(rows)
        score = report["tune"]["checkpoints"][100]["strategies"]["candidate"]
        self.assertEqual(score["accuracy"], 0.5)
        self.assertEqual(score["worst_family"], "peak")
        self.assertEqual(report["tune"]["tuning_composite"]["candidate"]["plain"], 0.5)


if __name__ == "__main__":
    unittest.main()
