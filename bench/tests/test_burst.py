import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from bench.merge import merge
from bench.run import burst_arguments
from bench.shard import Shard, split_shards, task_arguments


class BurstTest(unittest.TestCase):
    def test_shards_preserve_rep_ranges(self):
        root = Shard(9, 5, ("multi", "monotone", "peak", "shared"))
        factors = {"multi": 4, "shared": 2}

        def keys(shard):
            for family in shard.families:
                for rep in range(shard.first_rep, shard.first_rep + shard.family_reps(family, factors)):
                    yield family, rep

        for count in range(1, 12):
            shards = split_shards(root, count, factors)
            self.assertEqual(len(shards), count)
            self.assertCountEqual([key for shard in shards for key in keys(shard)], list(keys(root)))
        expanded = split_shards(Shard(3, 1, ("multi",)), 4, factors)
        self.assertEqual([key for shard in expanded for key in keys(shard)],
                         [("multi", rep) for rep in range(3, 7)])

    def test_burst_passes_grid_args_as_one_argument(self):
        args = task_arguments(Shard(7, 3, ("multi",)), "a config.json", "confirm", 400, {"multi": 4})
        env = {"BURST_TASK": "t0000", "BURST_PARAMS": json.dumps({"args": args})}
        with patch.dict("os.environ", env):
            self.assertEqual(burst_arguments(["--out", "out.jsonl", args]),
                             ["--out", "out.jsonl", "--config", "a config.json", "--seed-set", "confirm",
                              "--reps", "3", "--first-rep", "7", "--budget", "400", "--families",
                              "multi", "--family-reps", "multi=4"])

    def test_merge_deduplicates_checkpoints_without_mixing_seed_sets(self):
        row = dict(family="multi", snr=0.7, rep=0, trial=10, strategy="random",
                   seed_set="tune", budget=50)
        with TemporaryDirectory() as root:
            directory = Path(root)
            for task, rows in enumerate(((row, {**row, "trial": 25}),
                                         (row, {**row, "seed_set": "confirm"}))):
                path = directory / f"tasks/{task}/out/results.jsonl"
                path.parent.mkdir(parents=True)
                path.write_text("".join(json.dumps(item) + "\n" for item in rows))
            output = directory / "merged.jsonl"
            self.assertEqual(merge(directory, output), (2, 3))
            self.assertEqual([json.loads(line) for line in output.read_text().splitlines()],
                             [row, {**row, "trial": 25}, {**row, "seed_set": "confirm"}])


if __name__ == "__main__":
    unittest.main()
