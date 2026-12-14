"""Run simulated listening sessions and score how well each strategy learned the taste.

Usage:
  python -m bench.run --reps 4 --budget 200 --workers 5 --out data/bench/pilot.jsonl

Every strategy meets the same listeners (same taste, same noise settings, same
random answer stream), so differences come from the strategies, not luck of the draw.
Rows are appended per finished session; a rerun skips sessions already in the file.
"""

import argparse
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process
import time
from multiprocessing import Pool as Workers
from pathlib import Path

import numpy as np

from .listeners import FAMILIES, SIGNAL_TO_NOISE, make_listener
from .model import Kernels, Model
from .strategies import STRATEGIES, Selector
from .voices import load_pool

CHECKPOINTS = [10, 25, 50, 100, 150, 200, 300, 400]
HELD_OUT_PAIRS = 3000
SHORTLIST = 10

_state = {}


def setup():
    pool = load_pool()
    kernels = Kernels(pool.pcs)
    x = pool.pcs
    squared = (x * x).sum(axis=1)
    distance = np.sqrt(np.maximum(squared[:, None] + squared[None, :] - 2 * x @ x.T, 0))
    _state.update(pool=pool, kernels=kernels, distance=distance,
                  spacing=0.4 * kernels.median_distance)


def ranks(values):
    order = np.argsort(values, kind="stable")
    r = np.empty(len(values))
    r[order] = np.arange(len(values))
    return r


def spearman(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def ceiling(utility):
    """Best ranking any model on the components could reach, if it saw every voice's true score.

    Cross-validated kernel ridge over the same kernels the models use. A strategy's
    Spearman is read against this, since taste outside the components is unreachable.
    """
    if np.std(utility) == 0:
        return float("nan")
    kernels = _state["kernels"]
    n = len(utility)
    folds = np.random.default_rng(0).permutation(n) % 5
    best = -1.0
    for length in kernels.lengths:
        K = 0.8 * kernels.matern[length] + 0.2 * kernels.linear
        for ridge in (0.01, 0.1, 1.0):
            predicted = np.empty(n)
            for fold in range(5):
                train, test = folds != fold, folds == fold
                centered = utility[train] - utility[train].mean()
                weights = np.linalg.solve(K[np.ix_(train, train)] + ridge * np.eye(train.sum()), centered)
                predicted[test] = K[np.ix_(test, train)] @ weights
            best = max(best, spearman(predicted, utility))
    return best


def diverse_shortlist(mean, distance, spacing, size=SHORTLIST):
    """Best voices by estimate, skipping any too close to one already listed."""
    chosen = []
    for i in np.argsort(-mean):
        if all(distance[i, j] >= spacing for j in chosen):
            chosen.append(int(i))
            if len(chosen) == size:
                break
    return chosen


def measure(listener, posterior, trial, held_out):
    u = listener.utility_at(trial)
    mean = posterior.mean
    best = u.max()
    gap = best - u.mean() if best > u.mean() else float("nan")
    plain = list(np.argsort(-mean)[:SHORTLIST])
    diverse = diverse_shortlist(mean, _state["distance"], _state["spacing"])
    top20_true = set(np.argsort(-u)[:20])
    first, second = held_out
    p_true = np.clip(listener.probability_first(first, second, trial, with_bias=False), 1e-9, 1 - 1e-9)
    p_model = np.clip(posterior.choice_probability(first, second), 1e-9, 1 - 1e-9)
    kl = p_true * np.log2(p_true / p_model) + (1 - p_true) * np.log2((1 - p_true) / (1 - p_model))
    row = {
        "trial": trial,
        "spearman": spearman(mean, u),
        "top20_recall": len(top20_true & set(np.argsort(-mean)[:20])) / 20,
        "top1_regret": float((best - u[int(np.argmax(mean))]) / gap),
        "shortlist_regret": float((best - u[diverse].max()) / gap),
        "excess_logloss": float(kl.mean()),
        "overconfidence": float(np.abs(p_model - 0.5).mean()),
    }
    if len(listener.modes) > 1:
        row["mode_coverage"] = float(np.mean([mask[diverse].any() for mask in listener.modes]))
        row["mode_coverage_plain"] = float(np.mean([mask[plain].any() for mask in listener.modes]))
    return row


def session(job):
    family, snr_index, rep, strategy_name, budget = job
    pool, kernels = _state["pool"], _state["kernels"]
    n = len(pool.ids)
    seed = np.random.SeedSequence([rep, FAMILIES.index(family), snr_index])
    listener_seed, answer_seed, held_seed = seed.spawn(3)
    listener = make_listener(family, SIGNAL_TO_NOISE[snr_index], pool, listener_seed, budget)
    answers = np.random.default_rng(answer_seed).random(budget)
    held_rng = np.random.default_rng(held_seed)
    first = held_rng.integers(n, size=HELD_OUT_PAIRS)
    second = (first + held_rng.integers(1, n, size=HELD_OUT_PAIRS)) % n
    strategy = STRATEGIES[strategy_name]
    selector_seed = np.random.SeedSequence([rep, FAMILIES.index(family), snr_index,
                                            list(STRATEGIES).index(strategy_name)])
    selector = Selector(strategy, n, np.random.default_rng(selector_seed))
    model = Model(kernels, strategy.model)
    rows, started = [], time.time()
    for trial in range(budget):
        i, j = selector.next_pair(model, trial)
        selector.record(i, j)
        chose_first = answers[trial] < listener.probability_first(np.array([i]), np.array([j]), trial)[0]
        model.add(i, j, chose_first)
        if trial + 1 in CHECKPOINTS:
            rows.append(measure(listener, model.posterior, trial + 1, (first, second)))
    base = {"family": family, "snr": listener.snr, "rep": rep, "strategy": strategy_name,
            "description": listener.description, "lapse": float(listener.lapse),
            "position_bias": float(listener.position_bias), "drift": float(listener.drift_size),
            "fatigue": float(listener.fatigue), "seconds": round(time.time() - started, 1),
            # Depends on the listener only, so one session per listener computes it.
            "ceiling": ceiling(listener.utility) if strategy_name == "random" else None,
            "hyper": model.hyper}
    return [{**base, **row} for row in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=4)
    parser.add_argument("--first-rep", type=int, default=0)
    parser.add_argument("--budget", type=int, default=200)
    parser.add_argument("--families", nargs="*", default=FAMILIES)
    parser.add_argument("--strategies", nargs="*", default=list(STRATEGIES))
    parser.add_argument("--snr", nargs="*", type=int, default=list(range(len(SIGNAL_TO_NOISE))),
                        help="indexes into SIGNAL_TO_NOISE")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--out", type=Path, default=Path("data/bench/results.jsonl"))
    args = parser.parse_args()

    done = set()
    if args.out.is_file():
        for line in args.out.read_text().splitlines():
            row = json.loads(line)
            done.add((row["family"], SIGNAL_TO_NOISE.index(row["snr"]), row["rep"], row["strategy"]))
    jobs = [(f, s, r, name, args.budget)
            for r in range(args.first_rep, args.first_rep + args.reps)
            for f in args.families for s in args.snr for name in args.strategies
            if (f, s, r, name) not in done]
    # Slow strategies first, so the pool does not end on one long straggler.
    jobs.sort(key=lambda job: STRATEGIES[job[3]].rule in ("random", "coverage"))
    print(f"{len(jobs)} sessions to run, {len(done)} already done", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with Workers(args.workers, initializer=setup) as workers, args.out.open("a") as out:
        for count, rows in enumerate(workers.imap_unordered(session, jobs), start=1):
            for row in rows:
                out.write(json.dumps(row) + "\n")
            out.flush()
            if count % 10 == 0 or count == len(jobs):
                elapsed = time.time() - started
                print(f"{count}/{len(jobs)} sessions, {elapsed / 60:.1f} min, "
                      f"about {elapsed / count * (len(jobs) - count) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
