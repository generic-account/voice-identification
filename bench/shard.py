"""Write a burst grid whose tasks partition the requested listener sessions."""

import argparse
import json
import shlex
from dataclasses import dataclass, replace
from pathlib import Path

from .listeners import FAMILIES
from .results import SEED_SETS
from .run import CHECKPOINTS, family_multipliers
from .strategies import load_strategies


@dataclass(frozen=True)
class Shard:
    first_rep: int
    reps: int
    families: tuple
    expanded: bool = False

    def family_reps(self, family, multipliers):
        return self.reps if self.expanded else self.reps * multipliers.get(family, 1)

    def size(self, multipliers):
        return sum(self.family_reps(family, multipliers) for family in self.families)

    def splits(self, multipliers):
        for cut in range(1, len(self.families)):
            yield replace(self, families=self.families[:cut]), replace(self, families=self.families[cut:])
        lengths = {self.family_reps(family, multipliers) for family in self.families}
        if len(lengths) == 1:
            total = lengths.pop()
            if total > 1:
                half = total // 2
                yield (replace(self, reps=half, expanded=True),
                       replace(self, first_rep=self.first_rep + half, reps=total - half, expanded=True))


def split_shards(root, count, multipliers):
    """Split the largest partition where possible, keeping each task rectangular."""
    shards = [root]
    while len(shards) < count:
        candidates = sorted(range(len(shards)), key=lambda i: -shards[i].size(multipliers))
        for index in candidates:
            split = min(shards[index].splits(multipliers),
                        key=lambda pair: abs(pair[0].size(multipliers) - pair[1].size(multipliers)),
                        default=None)
            if split is not None:
                shards[index:index + 1] = split
                break
        else:
            raise ValueError(f"at most {len(shards)} shards for these rep and family ranges")
    return shards


def task_arguments(shard, config, seed_set, budget, multipliers):
    args = ["--config", str(config), "--seed-set", seed_set, "--reps", str(shard.reps),
            "--first-rep", str(shard.first_rep), "--budget", str(budget), "--families", *shard.families]
    factors = [f"{family}={multipliers[family]}" for family in shard.families if family in multipliers]
    if factors and not shard.expanded:
        args.extend(["--family-reps", ",".join(factors)])
    return shlex.join(args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed-set", choices=SEED_SETS, default="pilot")
    parser.add_argument("--reps", type=int, required=True)
    parser.add_argument("--first-rep", type=int, default=0)
    parser.add_argument("--budget", type=int, default=200)
    parser.add_argument("--family-reps", type=family_multipliers, default={})
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.first_rep < 0 or args.reps < 1 or args.shards < 1 or args.budget < CHECKPOINTS[0]:
        parser.error(f"need first rep ≥ 0, reps and shards ≥ 1, and budget ≥ {CHECKPOINTS[0]}")

    try:
        config = args.config.resolve().relative_to(Path.cwd().resolve())
        load_strategies(config)
        root = Shard(args.first_rep, args.reps, tuple(dict.fromkeys(args.families)))
        shards = split_shards(root, args.shards, args.family_reps)
        lines = ["tasks = ["]
        for shard in shards:
            command = task_arguments(shard, config, args.seed_set, args.budget, args.family_reps)
            lines.append("  { args = " + json.dumps(command, ensure_ascii=False) + " },")
        args.out.write_text("\n".join([*lines, "]", ""]))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
