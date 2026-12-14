import io
import json
import os
import tomllib
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from bench.merge import main as merge_main, merge
from bench.run import burst_arguments
from bench.shard import Shard, main as shard_main, split_shards, task_arguments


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

    def test_empty_burst_params_leaves_direct_args_intact(self):
        with patch.dict("os.environ", {"BURST_TASK": "t0000", "BURST_PARAMS": ""}):
            self.assertEqual(burst_arguments(["--budget", "50"]), ["--budget", "50"])
            self.assertEqual(burst_arguments(["--budget", "50", "{args}"]), ["--budget", "50"])

    def test_shard_relativizes_config_when_cwd_is_a_symlink(self):
        with TemporaryDirectory() as root:
            directory = Path(root) / "repo"
            directory.mkdir()
            alias = Path(root) / "alias"
            alias.symlink_to(directory, target_is_directory=True)
            config = alias / "strategy.json"
            config.write_text('[{"name": "random", "model": "gp", "rule": "random"}]')
            output = alias / "grid.toml"
            # getcwd() usually resolves the link already. Emulate a cwd reported through it.
            with chdir(alias), patch("bench.shard.Path.cwd", return_value=alias):
                shard_main(["--config", str(config), "--reps", "1", "--shards", "1",
                            "--families", "monotone", "--out", str(output)])
            self.assertTrue(tomllib.loads(output.read_text())["tasks"][0]["args"].startswith(
                "--config strategy.json "))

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

    def test_merge_checks_missing_and_failed_tasks_in_manifest(self):
        with TemporaryDirectory() as root:
            directory = Path(root)
            manifest = directory / "results.jsonl"
            task = directory / "tasks/t0000/out/results.jsonl"
            task.parent.mkdir(parents=True)
            row = dict(family="multi", snr=0.7, rep=0, trial=10, strategy="random")
            task.write_text(json.dumps(row) + "\n")
            output = directory / "merged.jsonl"
            args = [root, "--out", str(output)]
            completed = dict(task="t0000", exit_code=0)
            for results, problem in (
                ([completed, dict(task="t0001", exit_code=0)], "missing results.jsonl for tasks t0001"),
                ([dict(task="t0000", exit_code=1)], "failed tasks t0000 (exit 1)"),
            ):
                with self.subTest(problem=problem):
                    manifest.write_text("".join(json.dumps(result) + "\n" for result in results))
                    output.write_text("existing output")
                    errors = io.StringIO()
                    with redirect_stderr(errors), self.assertRaises(SystemExit) as failure:
                        merge_main(args)
                    self.assertNotEqual(failure.exception.code, 0)
                    self.assertIn(f"WARNING: incomplete Burst collection: {problem}", errors.getvalue())
                    self.assertEqual(output.read_text(), "existing output")
                    errors = io.StringIO()
                    with redirect_stderr(errors), redirect_stdout(io.StringIO()):
                        merge_main([*args, "--allow-partial"])
                    self.assertIn(problem, errors.getvalue())
                    self.assertEqual(json.loads(output.read_text()), row)
            manifest.write_text(json.dumps(completed) + "\n")
            self.assertEqual(merge(directory, output), (1, 1))

    def test_burst_config_pins_threads_and_uses_setup_script(self):
        """Workers build the env with uv (Colab's Python cannot make venvs with pip)."""
        repo = Path(__file__).resolve().parents[2]
        config = tomllib.loads((repo / "burst.toml").read_text())
        self.assertIn("OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1", config["run"]["command"])
        self.assertEqual(config["env"]["setup"], "bash bench/burst-setup.sh")
        self.assertIn("bench/burst-setup.sh", config["env"]["files"])
        script = (repo / "bench/burst-setup.sh").read_text()
        self.assertIn("-r requirements-bench.txt", script)
        self.assertIn('"$BURST_ENV/venv"', script)


if __name__ == "__main__":
    unittest.main()
