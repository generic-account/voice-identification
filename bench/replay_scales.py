"""Fixed-vote replay: single- vs multi-scale Matern on the same votes.

Diagnostic only, not part of the benchmark or the tests. For each listener, one
session runs with the reference strategy (the page model by default) to collect
its votes. Each model in --models then gets one cold refit on exactly those votes,
so differences come from the kernel, not from which pairs were asked.

Reported per model, paired over listeners:
- accuracy (Spearman), liked areas found by the kNN-20 and spaced shortlists, and
  shortlist regret, as in bench.run.measure;
- for each liked area: the distance from its best voice to the nearest compared voice,
  how many of its voices were compared, and whether the kNN-20 shortlist covers it;
- calibration by distance to the compared voices: held-out pairs binned by the
  larger of the two voices' distances (in median pool distances), with excess
  log loss (bits) and mean |p - 0.5| for the model and the listener.

Usage (defaults to reps 90-93, which the exploratory multi-scale check already used):
  python -m bench.replay_scales --families multi --reps 4 --first-rep 90 --snr 1 2
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from . import run
from .listeners import ALL_FAMILIES, SIGNAL_TO_NOISE, make_listener
from .model import Model
from .results import SEED_SETS
from .strategies import Selector, load_strategies

PAGE = "mix-bald50-modes50-w40+ep-rawmix-lag18"
CONFIG = Path("bench/configs/round3-multiscale-tune.json")
# Bins of distance to the nearest compared voice, in median pool distances: compared (0),
# (0, 0.4], (0.4, 0.5], (0.5, 0.6], above 0.6.
EDGES = (0.0, 0.4, 0.5, 0.6)
LABELS = ("0", "<=0.4", "<=0.5", "<=0.6", ">0.6")


def bin_of(distance):
    return int(np.searchsorted(EDGES, distance, side="left"))


def collect_votes(strategy, listener, family, snr_index, rep, seed_set, budget):
    """Run the reference session and return its votes and the listener."""
    n = len(run._state["pool"].ids)
    seed = run.listener_seed_sequence(family, snr_index, rep, seed_set)
    _, answer_seed, _ = seed.spawn(3)
    answers = np.random.default_rng(answer_seed).random(budget)
    selector_seed = run.selector_seed_sequence(family, snr_index, rep, seed_set, strategy.name)
    selector = Selector(strategy, n, np.random.default_rng(selector_seed), points=run._state["pool"].pcs)
    model = Model(run._state["kernels"], strategy.model, **strategy.model_options)
    votes = []
    for trial in range(budget):
        i, j = selector.next_pair(model, trial)
        selector.record(i, j)
        chose = answers[trial] < listener.probability_first(np.array([i]), np.array([j]), trial)[0]
        model.add(i, j, chose)
        votes.append((int(i), int(j), bool(chose)))
    return votes


def refit_on(strategy, votes):
    options = {k: v for k, v in strategy.model_options.items() if k != "refit_lag"}
    model = Model(run._state["kernels"], strategy.model, **options)
    model.first = [v[0] for v in votes]
    model.second = [v[1] for v in votes]
    model.y = [1.0 if v[2] else -1.0 for v in votes]
    model.refit(*model.arrays())
    return model


def calibration(listener, model, trial, nearest, pairs):
    first, second = pairs
    p_true = np.clip(listener.probability_first(first, second, trial, with_bias=False), 1e-9, 1 - 1e-9)
    p_model = np.clip(model.posterior.choice_probability(first, second), 1e-9, 1 - 1e-9)
    kl = p_true * np.log2(p_true / p_model) + (1 - p_true) * np.log2((1 - p_true) / (1 - p_model))
    far = np.searchsorted(EDGES, np.maximum(nearest[first], nearest[second]), side="left")
    out = []
    for b in range(len(EDGES) + 1):
        inside = far == b
        out.append(dict(pairs=int(inside.sum()),
                        excess_logloss=float(kl[inside].mean()) if inside.any() else None,
                        model_confidence=float(np.abs(p_model[inside] - 0.5).mean()) if inside.any() else None,
                        true_confidence=float(np.abs(p_true[inside] - 0.5).mean()) if inside.any() else None))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--reference", default=PAGE, help="strategy that chooses the pairs")
    parser.add_argument("--models", nargs="+", help="strategies whose models refit the votes (default: all)")
    parser.add_argument("--families", nargs="+", choices=ALL_FAMILIES, default=["multi"])
    parser.add_argument("--snr", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--reps", type=int, default=4)
    parser.add_argument("--first-rep", type=int, default=90)
    parser.add_argument("--seed-set", choices=SEED_SETS, default="tune")
    parser.add_argument("--budget", type=int, default=200)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    registry = load_strategies(args.config)
    names = args.models or list(registry)
    run.setup()
    n = len(run._state["pool"].ids)
    distance = run._state["distance"] / run._state["kernels"].median_distance
    rows = []
    for family in args.families:
        run.check_seed_set(family, args.seed_set)
        for snr_index in args.snr:
            for rep in range(args.first_rep, args.first_rep + args.reps):
                seed = run.listener_seed_sequence(family, snr_index, rep, args.seed_set)
                listener_seed, _, held_seed = seed.spawn(3)
                listener = make_listener(family, SIGNAL_TO_NOISE[snr_index], run._state["pool"],
                                         listener_seed, args.budget)
                votes = collect_votes(registry[args.reference], listener, family, snr_index, rep,
                                      args.seed_set, args.budget)
                compared = np.unique([v[:2] for v in votes])
                nearest = distance[:, compared].min(axis=1)
                held_rng = np.random.default_rng(held_seed)
                first = held_rng.integers(n, size=run.HELD_OUT_PAIRS)
                second = (first + held_rng.integers(1, n, size=run.HELD_OUT_PAIRS)) % n
                for name in names:
                    model = refit_on(registry[name], votes)
                    shortlist_rng = np.random.default_rng(
                        run.shortlist_seed_sequence(family, snr_index, rep, args.seed_set))
                    row = run.measure(listener, model, args.budget, (first, second), shortlist_rng)
                    knn = row["shortlists"]["knn-20"]
                    shortlist = run.knn_shortlist(np.argsort(-model.posterior.mean), 20)
                    utility = listener.utility_at(args.budget)
                    modes = []
                    for mask in listener.modes:
                        members = np.flatnonzero(mask)
                        peak = members[np.argmax(utility[members])]
                        modes.append(dict(size=len(members), compared=int(np.isin(members, compared).sum()),
                                          distance=float(nearest[peak]), covered=bool(mask[shortlist].any())))
                    rows.append(dict(family=family, snr=SIGNAL_TO_NOISE[snr_index], rep=rep, model=name,
                                     spearman=row["spearman"], shortlist_regret=row["shortlist_regret"],
                                     knn20_coverage=knn.get("mode_coverage"),
                                     spaced_coverage=row.get("mode_coverage"),
                                     excess_logloss=row["excess_logloss"],
                                     fine=model.hyper.get("fine"), length=model.hyper["length"],
                                     modes=modes,
                                     calibration=calibration(listener, model, args.budget, nearest,
                                                             (first, second))))
                    print(json.dumps({k: rows[-1][k] for k in ("family", "snr", "rep", "model", "spearman",
                                                               "knn20_coverage", "fine", "length")}),
                          flush=True)
    if args.out:
        args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report(rows, names)


def report(rows, names):
    print("\nmodel | spearman | kNN-20 liked areas | spaced liked areas | regret | excess log loss")
    for name in names:
        mine = [r for r in rows if r["model"] == name]
        mean = lambda key: np.nanmean([np.nan if r[key] is None else r[key] for r in mine])  # noqa: E731
        print(f"{name} | {mean('spearman'):.3f} | {mean('knn20_coverage'):.3f} | {mean('spaced_coverage'):.3f}"
              f" | {mean('shortlist_regret'):.3f} | {mean('excess_logloss'):.4f}")
    print("\nliked areas covered by kNN-20, by distance from the area's best voice to the nearest compared voice")
    for name in names:
        areas = [m for r in rows if r["model"] == name for m in r["modes"]]
        parts = []
        for b, label in enumerate(LABELS):
            hits = [m["covered"] for m in areas if bin_of(m["distance"]) == b]
            parts.append(f"{label}: {np.mean(hits):.2f} of {len(hits)}" if hits else f"{label}: -")
        print(f"{name}: " + "; ".join(parts))
    print("\ncalibration by distance to compared voices (larger of the pair): excess log loss bits"
          " / model |p-0.5| / listener |p-0.5|")
    for name in names:
        mine = [r for r in rows if r["model"] == name]
        parts = []
        for b, label in enumerate(LABELS):
            cells = [r["calibration"][b] for r in mine if r["calibration"][b]["pairs"]]
            if not cells:
                continue
            w = np.array([c["pairs"] for c in cells], float)
            avg = lambda key: float(np.average([c[key] for c in cells], weights=w))  # noqa: E731
            parts.append(f"{label}: {avg('excess_logloss'):.3f} / {avg('model_confidence'):.3f}"
                         f" / {avg('true_confidence'):.3f} (n={int(w.sum())})")
        print(f"{name}: " + "; ".join(parts))


if __name__ == "__main__":
    main()
