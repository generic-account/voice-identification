"""Run simulated listening sessions and score how well each strategy learned the taste.

Usage:
  python -m bench.run --reps 4 --budget 200 --workers 5 --out data/bench/pilot.jsonl
  BENCH_VOICES and BENCH_TASTE_VOICES can point to separate catalogs with identical
  ordered voice IDs. Use a separate --out for each model/taste catalog combination.
  --embedding ECAPA loads that embedding's axes (needed by "emb" model inputs), and
  --taste-features emb|mixed draws tastes from them (bench.voices.taste_pool); use a
  separate --out per taste source. With a distinct taste pool, ceiling_taste is the
  ceiling over the taste's own features; with an embedding, ceiling_emb is the
  ceiling over the embedding block the "emb" input reads.

Every strategy meets the same listeners (same taste, same noise settings, same
random answer stream), so differences come from the strategies, not luck of the draw.
Rows are appended per finished session; a rerun skips sessions already in the file.
Seconds measures the comparison loop, including checkpoint scoring. Ceiling
calculations are timed separately in ceiling_seconds on the strategy that runs them.
"""

import argparse
import hashlib
import json
import os
import shlex
import sys
import time
from dataclasses import asdict
from multiprocessing import Pool as Workers
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process

import numpy as np

from .listeners import (ALL_FAMILIES, FAMILIES, HELDOUT_FAMILIES, SIGNAL_TO_NOISE,
                        make_listener, without_loudness)
from .model import EMB_COMPONENTS, Kernels, Model, matern52
from .results import SEED_SETS, read_rows, resume_key
from .strategies import STRATEGIES, Selector, load_strategies
from .voices import TASTE_FEATURES, load_pool, standardize, taste_pool as build_taste_pool

CHECKPOINTS = [10, 25, 50, 100, 150, 200, 300, 400]
HELD_OUT_PAIRS = 3000
SHORTLIST = 10
SPACINGS = (0.4, 0.6, 0.8, 1.0)
NEIGHBORS = (10, 20)
SEED_SET_TAG = 0xB28ADEED
SHORTLIST_TAG = 0x53484F52
# These IDs are part of the archived pilot's random streams.
PILOT_SELECTORS = {
    "random": 0, "coverage": 1, "item-coverage": 2, "ideal-bald": 3,
    "quad-bald": 4, "gp-bald": 5, "gp-thompson": 6, "gp-eubo": 7,
    "gp-hybrid": 8, "gp-bald-pure": 9,
}

_state = {}


def pc_distance(x):
    squared = (x * x).sum(axis=1)
    return np.sqrt(np.maximum(squared[:, None] + squared[None, :] - 2 * x @ x.T, 0))


def shortlist_geometry(pcs):
    """Distances between voices and each voice's nearest other voices, for the shortlists."""
    distance = pc_distance(pcs)
    neighbors = distance.copy()
    np.fill_diagonal(neighbors, np.inf)
    neighbors = np.argsort(neighbors, axis=1, kind="stable")[:, :min(max(NEIGHBORS), len(neighbors) - 1)]
    return distance, neighbors


def load_pools(embedding=None, taste_features="acoustic"):
    options = {"embedding": embedding} if embedding else {}
    pool = load_pool(**options)
    taste_path = os.environ.get("BENCH_TASTE_VOICES")
    taste_pool = load_pool(taste_path, **options) if taste_path else pool
    taste_pool = build_taste_pool(taste_pool, taste_features)
    if taste_pool.ids != pool.ids:
        raise ValueError("model and taste pools must have identical ordered voice IDs")
    return pool, taste_pool


def setup(pools=None, taste_features="acoustic"):
    pool, taste_pool = load_pools() if pools is None else pools
    kernels = Kernels(pool)
    distance, neighbors = shortlist_geometry(pool.pcs)
    _state.update(pool=pool, taste_pool=taste_pool, kernels=kernels, distance=distance, neighbors=neighbors,
                  taste_features=taste_features,
                  spacing=0.4 * kernels.median_distance,
                  raw_kernels=all_input_kernels(pool.pcs, pool.raw, kernels.lengths),
                  wild_raw_kernels=None, taste_kernels={}, emb_kernels=None)


def all_input_kernels(pcs, raw, lengths):
    return feature_kernels(np.column_stack([pcs, raw]), lengths)


def feature_kernels(features, lengths):
    """Ceiling kernels over standardized features: 0.8 Matern at each length + 0.2 linear."""
    x = standardize(features)
    raw_distance = pc_distance(x)
    median = np.median(raw_distance[np.triu_indices(len(x), 1)])
    linear = x @ x.T / np.trace(x.T @ x) * len(x)
    return [0.8 * matern52(raw_distance, length * median) + 0.2 * linear for length in lengths]


def ceiling_kernels(family):
    if family not in HELDOUT_FAMILIES:
        return _state["raw_kernels"]
    if _state["wild_raw_kernels"] is None:
        pool = without_loudness(_state["pool"])
        _state["wild_raw_kernels"] = all_input_kernels(pool.pcs, pool.raw, _state["kernels"].lengths)
    return _state["wild_raw_kernels"]


def taste_ceiling_kernels(family):
    """Ceiling kernels over the features the taste generator saw (None: same as the model pool)."""
    if _state["taste_pool"] is _state["pool"]:
        return None
    wild = family in HELDOUT_FAMILIES
    if wild not in _state["taste_kernels"]:
        taste = without_loudness(_state["taste_pool"]) if wild else _state["taste_pool"]
        _state["taste_kernels"][wild] = all_input_kernels(taste.pcs, taste.raw, _state["kernels"].lengths)
    return _state["taste_kernels"][wild]


def emb_ceiling_kernels():
    """Ceiling kernels over the embedding block the plain "emb" model input reads."""
    pool = _state["pool"]
    if getattr(pool, "emb", None) is None or pool.emb.shape[1] < EMB_COMPONENTS:
        return None
    if _state["emb_kernels"] is None:
        _state["emb_kernels"] = feature_kernels(pool.emb[:, :EMB_COMPONENTS], _state["kernels"].lengths)
    return _state["emb_kernels"]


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
    kernels = _state["kernels"]
    return ridge_ceiling(utility, (0.8 * kernels.matern[length] + 0.2 * kernels.linear
                                  for length in kernels.lengths))


def ridge_ceiling(utility, matrices):
    if np.std(utility) == 0:
        return float("nan")
    n = len(utility)
    folds = np.random.default_rng(0).permutation(n) % 5
    best = -1.0
    for K in matrices:
        for ridge in (0.01, 0.1, 1.0):
            predicted = np.empty(n)
            for fold in range(5):
                train, test = folds != fold, folds == fold
                centered = utility[train] - utility[train].mean()
                weights = np.linalg.solve(K[np.ix_(train, train)] + ridge * np.eye(train.sum()), centered)
                predicted[test] = K[np.ix_(test, train)] @ weights
            best = max(best, spearman(predicted, utility))
    return best


def spaced(ranking, distance, spacing, size):
    chosen = []
    for i in ranking:
        if all(distance[i, j] >= spacing for j in chosen):
            chosen.append(int(i))
            if len(chosen) == size:
                break
    return chosen


def diverse_shortlist(mean, distance, spacing, size=SHORTLIST):
    """Best voices by estimate, skipping any too close to one already listed."""
    return spaced(np.argsort(-mean), distance, spacing, size)


def top_up(chosen, plain):
    seen = set(chosen)
    return (list(chosen) + [int(i) for i in plain if i not in seen])[:SHORTLIST]


def knn_shortlist(plain, k):
    """Local maxima of the estimate among each voice's k nearest voices, best first."""
    # Resolve equal means in plain-ranking order so ties on a plateau are reproducible.
    position = np.empty(len(plain), dtype=int)
    position[plain] = np.arange(len(plain))
    neighbors = _state["neighbors"][:, :k]
    maxima = (position[:, None] < position[neighbors]).all(axis=1)
    return top_up(plain[maxima[plain]][:SHORTLIST], plain)


def shortlist_variants(model, rng, legacy=None):
    """Use the same fitted posterior for each shortlist and a separate draw stream."""
    mean = model.posterior.mean
    plain = np.argsort(-mean)
    distance = _state["distance"]
    median = _state["kernels"].median_distance
    variants = {"plain": plain[:SHORTLIST].tolist()}
    for spacing in SPACINGS:
        chosen = legacy if spacing == 0.4 and legacy is not None else spaced(
            plain, distance, spacing * median, SHORTLIST)
        variants[f"spacing-{spacing}"] = top_up(chosen, plain)

    for k in NEIGHBORS:
        variants[f"knn-{k}"] = knn_shortlist(plain, k)

    root = model.prior_root()
    wins = np.bincount([model.posterior.sample(rng, root).argmax() for _ in range(64)],
                       minlength=len(mean))
    winners = plain[wins[plain] > 0]
    winners = winners[np.argsort(-wins[winners], kind="stable")]
    variants["draws"] = top_up(spaced(winners, distance, 0.4 * median, SHORTLIST), plain)
    return variants


def mode_coverage(modes, shortlist):
    return float(np.mean([mask[shortlist].any() for mask in modes]))


def measure(listener, model, trial, held_out, shortlist_rng):
    posterior = model.posterior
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
    if listener.modes:
        oracle = np.argsort(-u, kind="stable")[:SHORTLIST]
        row["mode_coverage_oracle"] = mode_coverage(listener.modes, oracle)
    measure_modes = len(listener.modes) > (0 if listener.family in HELDOUT_FAMILIES else 1)
    if measure_modes:
        row["mode_coverage"] = mode_coverage(listener.modes, diverse)
        row["mode_coverage_plain"] = mode_coverage(listener.modes, plain)
    row["shortlists"] = {}
    for name, shortlist in shortlist_variants(model, shortlist_rng, diverse).items():
        metrics = {"shortlist_regret": float((best - u[shortlist].max()) / gap)}
        if measure_modes:
            metrics["mode_coverage"] = mode_coverage(listener.modes, shortlist)
        row["shortlists"][name] = metrics
    return row


def listener_entropy(family, snr_index, rep, seed_set):
    entropy = [rep, ALL_FAMILIES.index(family), snr_index]
    if seed_set != "pilot":
        entropy.extend([SEED_SET_TAG, SEED_SETS.index(seed_set)])
    return entropy


def listener_seed_sequence(family, snr_index, rep, seed_set):
    return np.random.SeedSequence(listener_entropy(family, snr_index, rep, seed_set))


def shortlist_seed_sequence(family, snr_index, rep, seed_set):
    # Include the set index on pilot too: shortlist draws were added after the archive.
    return np.random.SeedSequence([rep, ALL_FAMILIES.index(family), snr_index,
                                   SEED_SET_TAG, SEED_SETS.index(seed_set), SHORTLIST_TAG])


def selector_seed_sequence(family, snr_index, rep, seed_set, name):
    if seed_set == "pilot" and name in PILOT_SELECTORS:
        name_key = [PILOT_SELECTORS[name]]
    else:
        digest = hashlib.blake2b(name.encode(), digest_size=16).digest()
        name_key = [int.from_bytes(digest[i:i + 4], "little") for i in range(0, len(digest), 4)]
    return np.random.SeedSequence([*listener_entropy(family, snr_index, rep, seed_set), *name_key])


def check_seed_set(family, seed_set):
    if family in HELDOUT_FAMILIES and seed_set != "holdout":
        raise ValueError("held-out families require --seed-set holdout")
    if seed_set == "holdout" and family not in HELDOUT_FAMILIES:
        raise ValueError("--seed-set holdout is reserved for held-out families")


def session(job):
    family, snr_index, rep, strategy, budget, seed_set, compute_ceilings = job
    check_seed_set(family, seed_set)
    pool, kernels = _state["pool"], _state["kernels"]
    n = len(pool.ids)
    seed = listener_seed_sequence(family, snr_index, rep, seed_set)
    listener_seed, answer_seed, held_seed = seed.spawn(3)
    listener = make_listener(family, SIGNAL_TO_NOISE[snr_index], _state["taste_pool"], listener_seed, budget)
    answers = np.random.default_rng(answer_seed).random(budget)
    held_rng = np.random.default_rng(held_seed)
    first = held_rng.integers(n, size=HELD_OUT_PAIRS)
    second = (first + held_rng.integers(1, n, size=HELD_OUT_PAIRS)) % n
    shortlist_rng = np.random.default_rng(shortlist_seed_sequence(family, snr_index, rep, seed_set))
    selector_seed = selector_seed_sequence(family, snr_index, rep, seed_set, strategy.name)
    selector = Selector(strategy, n, np.random.default_rng(selector_seed), points=pool.pcs)
    model = Model(kernels, strategy.model, **strategy.model_options)
    rows, started = [], time.perf_counter()
    for trial in range(budget):
        i, j = selector.next_pair(model, trial)
        selector.record(i, j)
        chose_first = answers[trial] < listener.probability_first(np.array([i]), np.array([j]), trial)[0]
        model.add(i, j, chose_first)
        if trial + 1 in CHECKPOINTS:
            rows.append(measure(listener, model, trial + 1, (first, second), shortlist_rng))
            if weights := block_weights(model.hyper):
                rows[-1]["block_weights"] = weights
    seconds = round(time.perf_counter() - started, 1)
    ceiling_pc = ceiling_raw = ceiling_seconds = None
    extra_ceilings = {}
    if compute_ceilings:
        started = time.perf_counter()
        ceiling_pc = ceiling(listener.utility)
        ceiling_raw = ridge_ceiling(listener.utility, ceiling_kernels(family))
        if (kernels := taste_ceiling_kernels(family)) is not None:
            extra_ceilings["ceiling_taste"] = ridge_ceiling(listener.utility, kernels)
        if (kernels := emb_ceiling_kernels()) is not None:
            extra_ceilings["ceiling_emb"] = ridge_ceiling(listener.utility, kernels)
        ceiling_seconds = round(time.perf_counter() - started, 3)
    legacy_pilot = seed_set == "pilot" and strategy.name in PILOT_SELECTORS and strategy.name != "random"
    base = {"family": family, "snr": listener.snr, "rep": rep, "strategy": strategy.name,
            "seed_set": seed_set, "budget": budget, "strategy_config": asdict(strategy),
            "description": listener.description, "lapse": float(listener.lapse),
            "position_bias": float(listener.position_bias), "drift": float(listener.drift_size),
            "fatigue": float(listener.fatigue), "seconds": seconds, "ceiling_raw": ceiling_raw,
            "ceiling_seconds": ceiling_seconds,
            "ceiling": None if legacy_pilot else ceiling_pc,
            "hyper": model.hyper, "evidence_fallbacks": getattr(model, "evidence_fallbacks", 0),
            "refit_applications": model.refit_applications, **extra_ceilings}
    if _state.get("taste_features", "acoustic") != "acoustic":
        base["taste_features"] = _state["taste_features"]
    if legacy_pilot and compute_ceilings:
        # Preserve the archive's random-only ceiling column for built-in pilot strategies.
        base["ceiling_pcs"] = ceiling_pc
    return [{**base, **row} for row in rows]


def block_weights(hyper):
    """Input-block weights of a several-block gp (PC, raw, embedding order), else None."""
    if "blocks" in hyper:
        return [float(weight) for weight in hyper["blocks"]]
    if "split" in hyper:
        return [float(hyper["split"]), float(1 - hyper["split"])]
    return None


def family_multipliers(value):
    multipliers = {}
    for part in value.split(","):
        family, sep, count = part.partition("=")
        if not sep or family not in ALL_FAMILIES or family in multipliers or not count.isdecimal() or int(count) < 1:
            raise argparse.ArgumentTypeError(f"expected unique family=positive-integer entries, got {part!r}")
        multipliers[family] = int(count)
    return multipliers


def burst_arguments(argv):
    """Burst shell-quotes {args} into one argument, so unpack that argument here."""
    if "BURST_TASK" in os.environ and argv:
        params = json.loads(os.environ.get("BURST_PARAMS") or "{}")
        if argv[-1] == params.get("args"):
            return [*argv[:-1], *shlex.split(argv[-1])]
        if argv[-1] == "{args}":
            return argv[:-1]
    return argv


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=4)
    parser.add_argument("--first-rep", type=int, default=0)
    parser.add_argument("--budget", type=int, default=200)
    parser.add_argument("--families", nargs="+", choices=ALL_FAMILIES, default=FAMILIES)
    parser.add_argument("--family-reps", type=family_multipliers, default={})
    parser.add_argument("--seed-set", choices=SEED_SETS, default="pilot")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--strategies", nargs="+")
    parser.add_argument("--snr", nargs="+", type=int, choices=range(len(SIGNAL_TO_NOISE)),
                        default=list(range(len(SIGNAL_TO_NOISE))),
                        help="indexes into SIGNAL_TO_NOISE")
    cpus = os.cpu_count() or 1
    parser.add_argument("--workers", type=int, default=cpus if "BURST_TASK" in os.environ else max(1, cpus - 2))
    parser.add_argument("--out", type=Path, default=Path("data/bench/results.jsonl"))
    parser.add_argument("--embedding", help='embedding axes to load from the catalog, e.g. "ECAPA"')
    parser.add_argument("--taste-features", choices=TASTE_FEATURES, default="acoustic",
                        help="features the simulated tastes are drawn from (bench.voices.taste_pool)")
    args = parser.parse_args(burst_arguments(sys.argv[1:] if argv is None else argv))
    if args.taste_features != "acoustic" and not args.embedding:
        parser.error(f"--taste-features {args.taste_features} needs --embedding")
    try:
        for family in args.families:
            check_seed_set(family, args.seed_set)
    except ValueError as error:
        parser.error(str(error))
    if args.first_rep < 0 or args.reps < 1 or args.workers < 1 or args.budget < CHECKPOINTS[0]:
        parser.error(f"need first rep ≥ 0, reps and workers ≥ 1, and budget ≥ {CHECKPOINTS[0]}")
    try:
        configured = load_strategies(args.config) if args.config else STRATEGIES
    except (OSError, ValueError) as error:
        parser.error(str(error))
    registry = {**STRATEGIES, **configured}
    names = list(dict.fromkeys(args.strategies or configured))
    if unknown := set(names) - registry.keys():
        parser.error(f"unknown strategies: {', '.join(sorted(unknown))}")
    if not args.embedding and any("emb" in str(registry[name].model_options.get("inputs", ""))
                                  for name in names):
        parser.error("strategies with embedding inputs need --embedding")

    done = {resume_key(row) for row in read_rows(args.out)} if args.out.is_file() else set()
    trials = [trial for trial in CHECKPOINTS if trial <= args.budget]
    jobs = []
    skipped = 0
    for family in dict.fromkeys(args.families):
        for rep in range(args.first_rep, args.first_rep + args.reps * args.family_reps.get(family, 1)):
            for snr_index in dict.fromkeys(args.snr):
                for name in names:
                    strategy = registry[name]
                    base = dict(seed_set=args.seed_set, family=family, snr=SIGNAL_TO_NOISE[snr_index],
                                rep=rep, strategy=name, budget=args.budget, strategy_config=asdict(strategy))
                    if all(resume_key({**base, "trial": trial}) in done for trial in trials):
                        skipped += 1
                    else:
                        jobs.append((family, snr_index, rep, strategy, args.budget, args.seed_set,
                                     name == names[0]))
    # Slow strategies first, so the pool does not end on one long straggler.
    jobs.sort(key=lambda job: job[3].rule in ("random", "coverage"))
    print(f"{len(jobs)} sessions to run, {skipped} already done", flush=True)
    if not jobs:
        return
    try:
        separate = os.environ.get("BENCH_TASTE_VOICES") or args.embedding
        pools = load_pools(args.embedding, args.taste_features) if separate else None
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with (Workers(min(args.workers, len(jobs)), initializer=setup,
                  initargs=(pools, args.taste_features)) as workers,
          args.out.open("a") as out):
        for count, rows in enumerate(workers.imap_unordered(session, jobs), start=1):
            for row in rows:
                if resume_key(row) not in done:
                    out.write(json.dumps(row) + "\n")
            out.flush()
            if count % 10 == 0 or count == len(jobs):
                elapsed = time.time() - started
                print(f"{count}/{len(jobs)} sessions, {elapsed / 60:.1f} min, "
                      f"about {elapsed / count * (len(jobs) - count) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
