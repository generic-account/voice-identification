"""Time one pair pick per rule on the full pool after a given number of comparisons.

Usage:
  python -m bench.time_rules --trials 400 --repeats 5

Builds one GP posterior from random pairs answered by a simple taste, then times
`Selector.next_pair` with epsilon 0 for each rule at its default settings plus the
heaviest settings in the example grid. The prior Cholesky is cached on the model
beforehand (it is model work, shared by every Thompson-style rule) and timed separately.
"""

import argparse
import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from .model import Kernels, Model
from .strategies import Selector, Strategy
from .voices import load_pool

CASES = [
    ("bald", {}), ("eubo", {}), ("eubo", {"k": 5}), ("random", {}), ("coverage", {}),
    ("thompson", {}), ("thompson", {"temperature": 1.5}), ("thompson", {"draws": 8}),
    ("top-two-thompson", {}), ("top-two-thompson", {"beta": 0.0}),
    ("thompson-vs-best", {}), ("thompson-vs-best", {"k": 10}),
    ("maxinfo", {}), ("maxinfo", {"draws": 64, "candidates": 64}),
    ("maxinfo", {"draws": 80, "candidates": 48}), ("maxinfo", {"draws": 128, "candidates": 64}),
    ("ucb", {}), ("maxvar", {}), ("maxvar", {"top_fraction": 0.2}),
    ("modes", {}), ("modes", {"draws": 80, "radius": 0.3}), ("modes", {"draws": 128, "radius": 0.3}),
]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=400)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--voices", help="voices.json path (default: as bench.run finds it)")
    args = parser.parse_args(argv)

    pool = load_pool(args.voices)
    n = len(pool.ids)
    rng = np.random.default_rng(args.seed)
    taste = pool.pcs[:, 0] - 0.5 * pool.pcs[:, 2] ** 2
    model = Model(Kernels(pool.pcs), "gp")
    pairs, started = [], time.perf_counter()
    while len(pairs) < args.trials:
        i, j = (int(v) for v in rng.choice(n, size=2, replace=False))
        if {i, j} in [set(p) for p in pairs]:
            continue
        pairs.append((i, j))
        model.add(i, j, bool(taste[i] - taste[j] + rng.normal() > 0))
    print(f"n={n}, T={len(pairs)}: model built in {time.perf_counter() - started:.1f} s, hyper {model.hyper}")
    started = time.perf_counter()
    model.prior_root()
    print(f"prior Cholesky (cached per kernel setting): {1000 * (time.perf_counter() - started):.0f} ms")

    print(f"{'rule':18} {'options':38} {'median ms':>9} {'max ms':>7}")
    for rule, knobs in CASES:
        strategy = Strategy("timing", "gp", rule, epsilon=0, rule_options={rule: knobs} if knobs else {})
        selector = Selector(strategy, n, np.random.default_rng(args.seed), points=pool.pcs)
        for i, j in pairs:
            selector.record(i, j)
        times = []
        for repeat in range(args.repeats):
            started = time.perf_counter()
            selector.next_pair(model, args.trials + repeat)
            times.append(1000 * (time.perf_counter() - started))
        print(f"{rule:18} {str(knobs):38} {np.median(times):9.0f} {max(times):7.0f}", flush=True)


if __name__ == "__main__":
    main()
