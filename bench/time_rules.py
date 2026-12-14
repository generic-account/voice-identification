"""Time one pair pick per rule on the full pool after a given number of comparisons.

Usage:
  python -m bench.time_rules --trials 400 --repeats 5
  python -m bench.time_rules --trials 400 --config bench/configs/round2-acquisition-grid.json

Builds one GP posterior from random pairs answered by a simple taste, then times
`Selector.next_pair` with epsilon 0. Without --config it times each rule at its default
settings plus the heaviest settings in the example grid. With --config it times every pair
rule each configured strategy can reach (mix parts, schedule stages, exploration), with that
strategy's knobs, and reports the slowest per strategy. The prior Cholesky is cached on the
model beforehand (it is model work, shared by every Thompson-style rule) and timed separately.
"""

import argparse
import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from .model import Kernels, Model
from .strategies import KNOBS, Selector, Strategy, load_strategies, rules_used
from .voices import load_pool

CASES = [
    ("bald", {}), ("eubo", {}), ("eubo", {"k": 5}), ("random", {}), ("coverage", {}),
    ("thompson", {}), ("thompson", {"temperature": 1.5}), ("thompson", {"draws": 8}),
    ("top-two-thompson", {}), ("top-two-thompson", {"beta": 0.0}),
    ("thompson-vs-best", {}), ("thompson-vs-best", {"k": 10}),
    ("maxinfo", {}), ("maxinfo", {"condition": "value"}),
    ("maxinfo", {"draws": 80}), ("maxinfo", {"candidates": 48}), ("maxinfo", {"draws": 80, "candidates": 48}),
    ("ucb", {}), ("maxvar", {}), ("maxvar", {"top_fraction": 0.03}),
    ("modes", {}), ("modes", {"draws": 80, "radius": 1.2}),
]


def cases_from_config(path):
    """(strategy name, rule, knobs) for every pair rule a configured strategy can reach."""
    for name, strategy in load_strategies(path).items():
        for rule in sorted(rules_used(strategy)):
            yield name, rule, strategy.rule_options.get(rule, {}) if rule in KNOBS else {}


def time_case(rule, knobs, pairs, model, pool, seed, trials, repeats):
    strategy = Strategy("timing", "gp", rule, epsilon=0, rule_options={rule: knobs} if knobs else {})
    selector = Selector(strategy, len(pool.ids), np.random.default_rng(seed), points=pool.pcs)
    for i, j in pairs:
        selector.record(i, j)
    times = []
    for repeat in range(repeats):
        started = time.perf_counter()
        selector.next_pair(model, trials + repeat)
        times.append(1000 * (time.perf_counter() - started))
    return float(np.median(times)), max(times)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=400)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--voices", help="voices.json path (default: as bench.run finds it)")
    parser.add_argument("--config", help="time every strategy in this config instead of CASES")
    args = parser.parse_args(argv)

    pool = load_pool(args.voices)
    n = len(pool.ids)
    rng = np.random.default_rng(args.seed)
    taste = pool.pcs[:, 0] - 0.5 * pool.pcs[:, 2] ** 2
    model = Model(Kernels(pool), "gp")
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

    timed = {}
    if args.config:
        print(f"{'strategy':24} {'slowest rule':18} {'options':44} {'median ms':>9} {'max ms':>7}")
        slowest = {}
        for name, rule, knobs in cases_from_config(args.config):
            key = (rule, repr(sorted(knobs.items())))
            if key not in timed:
                timed[key] = time_case(rule, knobs, pairs, model, pool, args.seed, args.trials, args.repeats)
            if name not in slowest or timed[key][0] > slowest[name][2][0]:
                slowest[name] = (rule, knobs, timed[key])
        for name, (rule, knobs, (median, worst)) in slowest.items():
            print(f"{name:24} {rule:18} {str(knobs):44} {median:9.0f} {worst:7.0f}", flush=True)
        return
    print(f"{'rule':18} {'options':52} {'median ms':>9} {'max ms':>7}")
    for rule, knobs in CASES:
        median, worst = time_case(rule, knobs, pairs, model, pool, args.seed, args.trials, args.repeats)
        print(f"{rule:18} {str(knobs):52} {median:9.0f} {worst:7.0f}", flush=True)


if __name__ == "__main__":
    main()
