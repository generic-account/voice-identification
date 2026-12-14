"""Offline look at a downloaded votes file: how predictable are the choices, and from which features?

Reads a session JSON from the page's "Download votes" button and the explorer catalog with
embedding axes. Decisive votes (A or B) become paired differences x_a - x_b; each side is the
voice's values for the passage that was played. Logistic ridge models are scored by repeated
stratified cross-validation, with the penalty chosen inside each training fold, and compared
with a sign-flip permutation null. Prints aggregate tables only; keep vote files out of git.

  python scripts/analyze_owner_votes.py data/owner-votes/<file>.json
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, norm

PENALTIES = np.logspace(-3, 3, 13)


def fit_logistic(x, y, penalty, steps=60):
    """Ridge logistic regression without intercept (the model is symmetric in A and B)."""
    w = np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(x @ w)))
        gradient = x.T @ (p - y) + penalty * w
        hessian = (x * (p * (1 - p))[:, None]).T @ x + penalty * np.eye(x.shape[1])
        step = np.linalg.solve(hessian, gradient)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def log_loss(x, y, w):
    p = np.clip(1 / (1 + np.exp(-(x @ w))), 1e-9, 1 - 1e-9)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def folds(n, k, rng):
    order = rng.permutation(n)
    return [order[i::k] for i in range(k)]


def cv_score(x, y, rng, repeats=20, k=5):
    """Mean held-out accuracy and log loss; penalty picked by inner CV on each training fold."""
    accuracy, loss = [], []
    for _ in range(repeats):
        for test in folds(len(y), k, rng):
            train = np.setdiff1d(np.arange(len(y)), test)
            inner = folds(len(train), 4, rng)
            scores = []
            for penalty in PENALTIES:
                total = 0.0
                for valid in inner:
                    fit = np.setdiff1d(np.arange(len(train)), valid)
                    w = fit_logistic(x[train][fit], y[train][fit], penalty)
                    total += log_loss(x[train][valid], y[train][valid], w)
                scores.append(total)
            w = fit_logistic(x[train], y[train], PENALTIES[int(np.argmin(scores))])
            accuracy.append(np.mean(((x[test] @ w) > 0) == y[test]))
            loss.append(log_loss(x[test], y[test], w))
    return float(np.mean(accuracy)), float(np.mean(loss))



def standardize_by_catalog(matrix):
    mean, sd = np.nanmean(matrix, axis=0), np.nanstd(matrix, axis=0)
    return mean, np.where(sd > 0, sd, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("votes", type=Path)
    parser.add_argument("--voices", type=Path, default=Path("data/explorer/voices-emb.json"))
    parser.add_argument("--quality", type=Path, default=Path("data/readings/quality.json"))
    parser.add_argument("--permutations", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    session = json.loads(args.votes.read_text())
    votes = session["votes"]
    catalog = json.loads(args.voices.read_text())
    axes = catalog["axes"]
    values = {voice["id"]: voice["values"] for voice in catalog["voices"]}
    quality = json.loads(args.quality.read_text())
    q_names = [n for n in quality["descriptors"] if n not in ("speech_level_dbfs",)]

    print(f"{len(votes)} votes:", dict(Counter(v["answer"] for v in votes)))
    for name, part in (("first 40", votes[:40]), ("after 40", votes[40:])):
        a = sum(v["answer"] == "a" for v in part)
        b = sum(v["answer"] == "b" for v in part)
        if a + b:
            print(f"  {name}: A {a}, B {b} (A share {a / (a + b):.2f}, p={binomtest(a, a + b).pvalue:.3f})")

    repeats = [(v, votes[v["repeat_of"]]) for v in votes if isinstance(v.get("repeat_of"), int)]
    if repeats:
        # Compare the voice picked each time; the sides were swapped, so the letters differ.
        picked = lambda vote: vote[vote["answer"]]["voice"]
        decisive = [(r, o) for r, o in repeats if r["answer"] in ("a", "b")]
        same = sum(picked(r) == picked(o) for r, o in decisive)
        decisive = len(decisive)
        print(f"  repeats: {len(repeats)}; same choice {same}/{decisive} decisive repeats")

    def column_indices(predicate):
        return [i for i, axis in enumerate(axes) if predicate(axis)]

    pitch = column_indices(lambda a: a["id"].startswith("F0semitoneFrom27.5Hz_sma3nz_percentile50"))
    sets = {
        "pitch (median F0)": pitch,
        "PCA pc1-3": column_indices(lambda a: a["group"] == "PCA")[:3],
        "PCA pc10": column_indices(lambda a: a["group"] == "PCA"),
        "raw measurements (88)": column_indices(lambda a: a["group"] == "Measurements"),
        "ECAPA 1-10": column_indices(lambda a: a.get("embedding") == "ECAPA")[:10],
        "ECAPA 1-20": column_indices(lambda a: a.get("embedding") == "ECAPA"),
        "WavLM speaker 1-10": column_indices(lambda a: a.get("embedding") == "WavLM speaker")[:10],
        "PCA pc10 + ECAPA 1-10": (column_indices(lambda a: a["group"] == "PCA")
                                  + column_indices(lambda a: a.get("embedding") == "ECAPA")[:10]),
    }

    all_rows = np.array([row for v in values.values() for row in v.values() if row], dtype=float)
    mean, sd = standardize_by_catalog(all_rows)
    q_rows = np.array([[d[n] for n in q_names] for v in quality["voices"].values() for d in v.values()])
    q_mean, q_sd = standardize_by_catalog(q_rows)

    decisive = [v for v in votes if v["answer"] in ("a", "b")]
    y = np.array([v["answer"] == "a" for v in decisive], dtype=float)

    def side(entry, task):
        voice = entry["voice"].removeprefix("clac:")
        row = np.array(values[voice][task], dtype=float)
        q = quality["voices"][voice][task]
        return (row - mean) / sd, (np.array([q[n] for n in q_names]) - q_mean) / q_sd

    diffs, q_diffs = [], []
    for v in decisive:
        (xa, qa), (xb, qb) = side(v["a"], v["task"]), side(v["b"], v["task"])
        diffs.append(xa - xb)
        q_diffs.append(qa - qb)
    diffs, q_diffs = np.array(diffs), np.array(q_diffs)

    print(f"\nHeld-out prediction of {len(y)} decisive votes "
          "(5-fold CV x20, ridge tuned inside; chance = 0.50, log loss at chance = 0.693)")
    print(f"{'features':28s} {'accuracy':>8s} {'log loss':>8s} {'perm. p':>8s}")
    feature_sets = {name: diffs[:, idx] for name, idx in sets.items()}
    feature_sets["recording quality"] = q_diffs
    for name, x in feature_sets.items():
        x = np.nan_to_num(x)
        acc, loss = cv_score(x, y, rng)
        # The model has no intercept, so flipping a label is the null of "no preference" for that pair.
        null = []
        for _ in range(args.permutations):
            flip = rng.random(len(y)) < .5
            null.append(cv_score(x, np.where(flip, 1 - y, y), rng, repeats=2)[1])
        p = (1 + sum(n <= loss for n in null)) / (1 + len(null))
        print(f"{name:28s} {acc:8.3f} {loss:8.3f} {p:8.3f}")

    print("\nSingle features (sign: + means you tend to pick the voice that is higher on it)")
    rows = []
    for i, axis in enumerate(axes):
        x = np.nan_to_num(diffs[:, i])
        if not np.any(x):
            continue
        z = np.corrcoef(x, 2 * y - 1)[0, 1] if np.std(x) else 0
        rows.append((abs(z), z, axis.get("title") or axis["label"], axis["group"]))
    for i, name in enumerate(q_names):
        z = np.corrcoef(q_diffs[:, i], 2 * y - 1)[0, 1]
        rows.append((abs(z), z, name, "Recording quality"))
    rows.sort(reverse=True)
    threshold = norm.ppf(1 - .025 / len(rows)) / np.sqrt(len(y))
    print(f"(|r| above {threshold:.2f} would survive a Bonferroni correction over {len(rows)} features)")
    for _, z, name, group in rows[:12]:
        print(f"  {z:+.2f}  {name}  [{group}]")

    stars = {entry["voice"].removeprefix("clac:") for entry in session.get("bookmarks", [])}
    if stars:
        print(f"\nStarred voices ({len(stars)}) vs the catalog, mean z-score on the PCA and pitch")
        idx = sets["PCA pc10"][:5] + pitch
        starred = np.array([(np.array(values[s].get("grandfather") or values[s]["rainbow"], dtype=float) - mean) / sd
                            for s in stars])[:, idx]
        for column, j in zip(starred.T, idx):
            t = column.mean() / (column.std(ddof=1) / np.sqrt(len(column)))
            print(f"  {axes[j].get('title') or axes[j]['label']:40s} mean z {column.mean():+.2f} (t {t:+.1f})")


if __name__ == "__main__":
    main()
