"""Held-out choice prediction on a downloaded votes file with the live GP model, by input blocks.

Usage: python scripts/cv_owner_votes.py data/owner-votes/<file>.json [repeats]. Aggregates only."""
import json, sys, time
import numpy as np
sys.path.insert(0, ".")
from bench.voices import load_pool
from bench.model import Kernels, Model

votes = json.load(open(sys.argv[1]))["votes"]
repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 3
pool = load_pool("data/explorer/voices-emb.json", embedding="ECAPA")
kernels = Kernels(pool)
index = {v: i for i, v in enumerate(pool.ids)}
rows = [(index[v["a"]["voice"][5:]], index[v["b"]["voice"][5:]], v["answer"] == "a")
        for v in votes if v["answer"] in ("a", "b")
        and v["a"]["voice"][5:] in index and v["b"]["voice"][5:] in index]
f = np.array([r[0] for r in rows]); s = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows])
print(len(rows), "decisive votes in the pool")
variants = {"current pc10+raw": "pc10+raw", "pc10+raw+emb": "pc10+raw+emb", "pc10": "pc10", "emb": "emb"}

def fit(inputs, idx):
    model = Model(kernels, "gp", evidence="ep", learn_mix=True, inputs=inputs)
    for i in idx:
        model.add(int(f[i]), int(s[i]), bool(y[i]))
    model.refit(f[idx], s[idx], y[idx])
    return model

rng = np.random.default_rng(5)
results = {name: [] for name in variants}
for rep in range(repeats):
    order = rng.permutation(len(y)); folds = [order[k::5] for k in range(5)]
    for test in folds:
        train = np.setdiff1d(np.arange(len(y)), test)
        for name, inputs in variants.items():
            t = time.time()
            p = np.clip(fit(inputs, train).posterior.choice_probability(f[test], s[test]), 1e-6, 1 - 1e-6)
            results[name].append((np.mean((p > .5) == y[test]), -np.mean(y[test] * np.log(p) + (1 - y[test]) * np.log(1 - p)), len(test)))
    print("rep", rep, "done", flush=True)
base = np.array([l for _, l, _ in results["current pc10+raw"]])
for name, r in results.items():
    d = np.array([l for _, l, _ in r]) - base
    boots = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    print(f"{name:18s} log loss change vs current {d.mean():+.3f} [{np.percentile(boots, 2.5):+.3f}, {np.percentile(boots, 97.5):+.3f}] (folds)")
for name, r in results.items():
    acc = np.average([a for a, _, n in r], weights=[n for *_, n in r]); ll = np.average([l for _, l, n in r], weights=[n for *_, n in r])
    print(f"{name:18s} held-out accuracy {acc:.3f}  log loss {ll:.3f}  (chance 0.500 / 0.693)")
full = fit("pc10+raw+emb", np.arange(len(y)))
print("fitted block weights on all votes (PC, raw, ECAPA):", full.hyper.get("blocks"))
cur = fit("pc10+raw", np.arange(len(y)))
print("current model split (PC share):", cur.hyper.get("split"))
