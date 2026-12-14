import io
import json
import os
import subprocess
import sys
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

    def test_setup_recreates_broken_venv_and_installs_only_for_wrong_pins(self):
        repo = Path(__file__).resolve().parents[2]
        config = tomllib.loads((repo / "burst.toml").read_text())
        self.assertIn("OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1", config["run"]["command"])
        with TemporaryDirectory() as root:
            directory = Path(root)
            worker_python = directory / "python3"
            worker_python.write_text(f"""#!{sys.executable}
import os
import shutil
import sys
from pathlib import Path

args = sys.argv[1:]
if args[:2] == ["-m", "venv"]:
    target = Path(args[2]) / "bin"
    target.mkdir(parents=True)
    shutil.copy2(sys.argv[0], target / "python")
elif args[:2] == ["-m", "pip"]:
    if args[2] == "--version":
        sys.exit(Path(sys.argv[0]).with_name("broken").exists())
    with Path("pip-installs").open("a") as log:
        print("install", file=log)
else:
    os.execv(sys.executable, [sys.executable, *args])
""")
            worker_python.chmod(0o755)
            pins = (repo / "requirements-bench.txt").read_text()
            (directory / "requirements-bench.txt").write_text(pins)
            packages = directory / "packages"
            packages.mkdir()
            for pin in pins.splitlines():
                name, version = pin.split("==")
                (packages / f"{name}.py").write_text(f"__version__ = {version!r}\n")
            venv_bin = directory / "venv/bin"
            venv_bin.mkdir(parents=True)
            (venv_bin / "python").symlink_to(worker_python)
            broken = venv_bin / "broken"
            broken.touch()
            env = {**os.environ, "BURST_ENV": root, "PATH": root + os.pathsep + os.environ["PATH"],
                   "PYTHONPATH": str(packages), "PYTHONDONTWRITEBYTECODE": "1"}

            def setup():
                subprocess.run(["sh", "-c", config["env"]["setup"]], cwd=directory, env=env, check=True)

            setup()
            self.assertFalse(broken.exists())
            installs = directory / "pip-installs"
            self.assertFalse(installs.exists())
            setup()
            self.assertFalse(installs.exists())
            (packages / "scipy.py").write_text("__version__ = '0.0'\n")
            setup()
            self.assertEqual(installs.read_text(), "install\n")


if __name__ == "__main__":
    unittest.main()
