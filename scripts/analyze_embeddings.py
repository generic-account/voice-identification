"""Measure channel leakage, clean speaker embeddings and compare them with the benchmark pool."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy import linalg

# Support both python scripts/analyze_embeddings.py and python -m scripts.analyze_embeddings.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.model import LEVEL_LABELS, squared_distances
from bench.voices import load_pool, standardize

PASSAGES = ("grandfather", "rainbow")
METHODS = ("original", "residual", "nap")
WAVLM_GROUPS = {"early": range(0, 5), "middle": range(5, 9), "late": range(9, 13)}
COMPONENTS = 20
# Stronger penalties come first so an effectively flat validation loss favors shrinkage.
RIDGE_GRID = np.r_[np.inf, np.logspace(10, -8, 37)]


def spread(matrix):
    sd = matrix.std(axis=0)
    return np.where(sd > 1e-12, sd, 1.0)


def ridge_path(x, y, test, penalties):
    """Predict all requested penalties per target using one spectral decomposition."""
    center, scale = x.mean(axis=0), spread(x)
    fit = (x - center) / scale
    test = (test - center) / scale
    mean = y.mean(axis=0)
    if fit.shape[1] > len(fit):
        values, vectors = linalg.eigh(fit @ fit.T)
        keep = values > np.finfo(float).eps * max(fit.shape) * values[-1]
        vectors = vectors[:, keep]
        left, right = (test @ fit.T) @ vectors, vectors.T @ (y - mean)
    else:
        values, vectors = linalg.eigh(fit.T @ fit)
        keep = values > np.finfo(float).eps * max(fit.shape) * values[-1]
        vectors = vectors[:, keep]
        left, right = test @ vectors, (fit @ vectors).T @ (y - mean)
    # alpha = normalized penalty times training rows. Infinity gives the training-mean model.
    coefficients = right[:, None, :] / (values[keep, None, None] + len(fit) * penalties)
    return (left @ coefficients.reshape(len(right), penalties.shape[0] * y.shape[1])).reshape(
        len(test), penalties.shape[0], y.shape[1]
    ) + mean


def ridge_predict(x, y, test):
    if len(x) < 2:
        return np.broadcast_to(y.mean(axis=0), (len(test), y.shape[1]))
    losses = np.zeros((len(RIDGE_GRID), y.shape[1]))
    for valid in folds(len(x), min(3, len(x)), seed=71):
        train = np.setdiff1d(np.arange(len(x)), valid)
        error = ridge_path(x[train], y[train], x[valid], RIDGE_GRID[:, None]) - y[valid, None, :]
        losses += np.sum(error ** 2, axis=0)
    penalties = RIDGE_GRID[np.argmin(losses, axis=0)]
    return ridge_path(x, y, test, penalties[None, :])[:, 0, :]


def probe(x, y, test_x, test_y):
    estimate = ridge_predict(x, y, test_x)
    error = np.sum((test_y - estimate) ** 2, axis=0)
    baseline = np.sum((test_y - y.mean(axis=0)) ** 2, axis=0)
    return np.stack([error, baseline])


def r2(totals):
    error, baseline = totals
    score = np.full_like(baseline, np.nan)
    np.divide(error, baseline, out=score, where=baseline > 1e-18)
    return 1 - score


def folds(n, count, seed):
    return np.array_split(np.random.default_rng(seed).permutation(n), count)


def split_three(n, count, seed):
    """Partition speakers independently for cleaner fitting, probe fitting and evaluation."""
    for i, test in enumerate(folds(n, count, seed)):
        # Split the outer training voices into two disjoint groups.
        remainder = np.setdiff1d(np.arange(n), test)
        cleaner, predictor = np.array_split(np.random.default_rng(seed + i + 1).permutation(remainder), 2)
        yield cleaner, predictor, test


@dataclass(frozen=True)
class Cleaner:
    center: np.ndarray
    quality_center: np.ndarray
    quality_scale: np.ndarray
    coefficients: np.ndarray
    directions: np.ndarray

    def apply(self, x, q, method, k=0):
        x = x - self.center
        if method == "residual":
            return x - ((q - self.quality_center) / self.quality_scale) @ self.coefficients
        if method == "nap":
            basis = self.directions[:k]
            return x - (x @ basis.T) @ basis
        return x


def fit_cleaner(x, quality):
    center, q_center, scale = x.mean(axis=0), quality.mean(axis=0), spread(quality)
    q = (quality - q_center) / scale
    u, singular, vt = linalg.svd(q, full_matrices=False)
    keep = singular > 1e-10 * singular.max(initial=0.0)
    cross = u[:, keep].T @ (x - center)
    coefficients = (vt[keep].T / singular[keep]) @ cross
    # Right singular vectors of the quality-fitted embeddings, in the original embedding space.
    # Using the orthonormal basis of Q gives the same directions without materializing Q @ B.
    _, strength, directions = linalg.svd(cross, full_matrices=False)
    directions = directions[strength > 1e-10 * strength.max(initial=0.0)]
    return Cleaner(center, q_center, scale, coefficients, directions)


def choose_k(x, q, seed):
    splits = list(split_three(len(x), 3, seed))
    cleaners = [fit_cleaner(x[clean], q[clean]) for clean, _, _ in splits]
    rank = min(len(cleaner.directions) for cleaner in cleaners)
    candidates = sorted({0, rank, *(k for k in (1, 2, 4, 6, 8) if k <= rank)})
    scores = []
    for k in candidates:
        total = np.zeros((2, q.shape[1]))
        for cleaner, (_, fit, test) in zip(cleaners, splits):
            train = cleaner.apply(x[fit], q[fit], "nap", k)
            heldout = cleaner.apply(x[test], q[test], "nap", k)
            total += probe(train, q[fit], heldout, q[test])
        leakage = r2(total)
        # Negative prediction skill contributes zero. Reward the smallest k within half a
        # percentage point of the lowest mean positive held-out R-squared.
        scores.append(float(np.mean(np.maximum(leakage[np.isfinite(leakage)], 0)))
                      if np.isfinite(leakage).any() else 0.0)
    return next(k for k, score in zip(candidates, scores) if score <= min(scores) + .005)


def pca(x, count=COMPONENTS):
    """Fit top PCs and return a mean and a fixed-width projection."""
    center = x.mean(axis=0)
    x = x - center
    dimensions = min(count, len(x) - 1, x.shape[1])
    basis = np.zeros((x.shape[1], count))
    if dimensions <= 0:
        return center, basis
    # Decompose the smaller scatter matrix and request only its leading eigenvectors.
    dual = len(x) < x.shape[1]
    scatter = x @ x.T if dual else x.T @ x
    end = len(scatter) - 1
    values, vectors = linalg.eigh(scatter, subset_by_index=(end - dimensions + 1, end))
    values, vectors = values[::-1], vectors[:, ::-1]
    keep = values > np.finfo(float).eps * max(x.shape) * values[0]
    vectors = vectors[:, keep]
    if dual:
        vectors = (x.T @ vectors) / np.sqrt(values[keep])
    # A deterministic sign makes the feature file easier to compare across runs.
    signs = np.sign(vectors[np.argmax(np.abs(vectors), axis=0), np.arange(vectors.shape[1])])
    basis[:, :vectors.shape[1]] = vectors * signs
    return center, basis


def canonical_correlations(x, y):
    """CCA via the principal angles of the two centered sample subspaces."""
    bases = []
    for matrix in (x, y):
        u, s, _ = linalg.svd(matrix - matrix.mean(axis=0), full_matrices=False)
        bases.append(u[:, s > max(matrix.shape) * np.finfo(float).eps * s.max(initial=0)])
    left, right = bases
    return np.clip(linalg.svdvals(left.T @ right), 0, 1)


def identity_scores(grandfather, rainbow):
    """Per-query rank-1 and reciprocal rank for both directions, with uniform tie breaking."""
    if grandfather.shape != rainbow.shape or not len(grandfather):
        raise ValueError("identity retrieval expects nonempty, aligned passage embeddings")
    unit = [x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
            for x in (grandfather, rainbow)]
    sim = unit[0] @ unit[1].T
    diagonal = sim.diagonal()[:, None]
    n = len(sim)
    harmonic = np.r_[0, np.cumsum(1 / np.arange(1, n + 1))]
    scores = []
    for matrix in (sim, sim.T):
        tied = np.isclose(matrix, diagonal, atol=1e-10, rtol=0)
        ahead = np.sum((matrix > diagonal) & ~tied, axis=1)
        count = tied.sum(axis=1)
        scores.append(np.column_stack([(ahead == 0) / count, (harmonic[ahead + count] - harmonic[ahead]) / count]))
    return np.concatenate(scores)


def neighbours(distance, k=10):
    distance = distance.copy()
    np.fill_diagonal(distance, np.inf)
    return np.argsort(distance, axis=1, kind="stable")[:, :min(k, len(distance) - 1)]


def overlap(left, right):
    return np.mean(np.any(left[:, :, None] == right[:, None, :], axis=2))


def median_scaled_distance(matrix):
    distance = squared_distances(matrix)
    median_squared = np.median(distance[np.triu_indices(len(matrix), 1)])
    return distance / (median_squared or 1.0)


def by_voice(values, passage_rows):
    out = np.zeros((len(passage_rows[0]), values.shape[1]))
    count = np.zeros(len(out), dtype=int)
    for rows in passage_rows:
        present = rows >= 0
        out[present] += values[rows[present]]
        count[present] += 1
    if np.any(count == 0):
        raise ValueError("embeddings are missing one or more catalog voices")
    return out / count[:, None]


def embedding_groups(bundle):
    models = bundle["models"]
    if not len(models) or len(set(models)) != len(models):
        raise ValueError("expected unique embedding models")
    for model in models:
        if model not in ("ecapa", "wavlm-base-plus", "wavlm-base-plus-sv"):
            raise ValueError(f"unknown embedding model {model!r}")
        layers = bundle[f"{model}_layers"]
        readings = bundle[f"{model}_reading"]
        if (readings.ndim != 3 or readings.shape[:2] != (len(bundle["voice_ids"]), len(layers))
                or not np.isfinite(readings).all() or len(np.unique(layers)) != len(layers)):
            raise ValueError(f"invalid reading embeddings for {model}")
        if model == "wavlm-base-plus":
            if set(layers) != set(range(13)):
                raise ValueError("expected WavLM hidden states 0–12")
            for group, desired in WAVLM_GROUPS.items():
                selected = np.isin(layers, list(desired))
                yield f"{model}-{group}", layers[selected], readings[:, selected].mean(axis=1, dtype=float)
        else:
            if not np.array_equal(layers, [-1]):
                raise ValueError(f"expected a single speaker head for {model}")
            yield str(model), layers, readings[:, 0].astype(float)


def heldout_passage(readings, quality, rows, speakers, cleaner, method, k):
    rows = rows[speakers]
    present = rows >= 0
    rows = rows[present]
    return cleaner.apply(readings[rows], quality[rows], method, k), quality[rows]


def evaluate_group(readings, quality, passage_rows, acoustics, combined, splits, seed):
    x, q = by_voice(readings, passage_rows), by_voice(quality, passage_rows)
    scopes = ("pooled", *PASSAGES)
    results = {method: {
        "leakage": {scope: (np.zeros((2, q.shape[1])), np.zeros((2, COMPONENTS))) for scope in scopes},
        "acoustic_from_embedding": np.zeros((2, acoustics.shape[1])),
        "embedding_from_acoustic": np.zeros((2, COMPONENTS)),
        "identity": [],
    } for method in METHODS}
    paired = (passage_rows[0] >= 0) & (passage_rows[1] >= 0)
    gallery_counts = []
    selected_k = []
    for i, (clean, fit, test) in enumerate(splits):
        cleaner = fit_cleaner(x[clean], q[clean])
        k = min(choose_k(x[clean], q[clean], seed + i + 1), len(cleaner.directions))
        selected_k.append(k)
        gallery = test[paired[test]]
        gallery_counts.append(len(gallery))
        for method, result in results.items():
            fit_rows = cleaner.apply(x[fit], q[fit], method, k)
            test_rows = cleaner.apply(x[test], q[test], method, k)
            for scope, (q_total, pc_total) in result["leakage"].items():
                if scope == "pooled":
                    fit_e, fit_q, test_e, test_q = fit_rows, q[fit], test_rows, q[test]
                else:
                    rows = passage_rows[PASSAGES.index(scope)]
                    fit_e, fit_q = heldout_passage(readings, quality, rows, fit, cleaner, method, k)
                    test_e, test_q = heldout_passage(readings, quality, rows, test, cleaner, method, k)
                if len(fit_e) < 2 or not len(test_e):
                    continue
                center, basis = pca(fit_e)
                fit_pc, test_pc = (fit_e - center) @ basis, (test_e - center) @ basis
                pc_total += probe(fit_q, fit_pc, test_q, test_pc)
                if scope == "pooled":
                    totals = probe(fit_e, np.column_stack([fit_q, acoustics[fit]]),
                                   test_e, np.column_stack([test_q, acoustics[test]]))
                    q_total += totals[:, :q.shape[1]]
                    result["acoustic_from_embedding"] += totals[:, q.shape[1]:]
                    result["embedding_from_acoustic"] += probe(combined[fit], fit_pc, combined[test], test_pc)
                else:
                    q_total += probe(fit_e, fit_q, test_e, test_q)
            if len(gallery):
                passages = [heldout_passage(readings, quality, rows, gallery, cleaner, method, k)[0]
                            for rows in passage_rows]
                result["identity"].append(identity_scores(*passages))
    return x, q, results, selected_k, gallery_counts


def validate_inputs(bundle, quality_data, catalog_ids):
    if bundle["schema_version"].item() != 1 or quality_data["schema_version"] != 1:
        raise ValueError("unsupported embedding or quality schema")
    row_ids, passages = bundle["voice_ids"], bundle["passages"]
    keys = list(zip(row_ids, passages, strict=True))
    quality_by_voice = quality_data["voices"]
    expected = {(voice, task) for voice in catalog_ids for task in quality_by_voice.get(voice, {})}
    if len(set(keys)) != len(keys) or set(keys) != expected or any(task not in PASSAGES for _, task in keys):
        raise ValueError("quality, embeddings and voice catalog must describe the same reading keys")
    names = quality_data["descriptors"]
    if not names or len(set(names)) != len(names):
        raise ValueError("expected unique quality descriptors")
    quality = np.array([[quality_by_voice[voice][task][name] for name in names] for voice, task in keys])
    if not np.isfinite(quality).all():
        raise ValueError("quality descriptors must be finite")
    lookup = {key: i for i, key in enumerate(keys)}
    passage_rows = [np.array([lookup.get((voice, task), -1) for voice in catalog_ids]) for task in PASSAGES]
    return names, quality, passage_rows


def table(report, columns, rows):
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return f"{value:.3f}" if np.isfinite(value) else "—"
        return str(value).replace("|", r"\|")

    report += ["", "| " + " | ".join(map(cell, columns)) + " |",
               "| " + " | ".join("---" for _ in columns) + " |"]
    report.extend("| " + " | ".join(map(cell, row)) + " |" for row in rows)
    report.append("")


def report_group(report, results, names, pc_names, raw_names, k, fold_k, galleries, identity, matches):
    report.extend([
        f"NAP removed {k} directions in the full-data fit. The five outer folds used "
        f"{', '.join(map(str, fold_k))} directions.", "",
        f"Speaker identification uses cosine and averages both directions. Held-out galleries "
        f"contained {min(galleries)}–{max(galleries)} paired speakers. "
        "The full gallery is descriptive. Microphone and room may be shared across a speaker’s readings.", "",
    ])
    table(report, ["Method", "Held-out rank-1", "Held-out MRR", "Full-gallery rank-1", "Full-gallery MRR"],
          [(method, *identity[method]) for method in METHODS])
    for scope in ("pooled", *PASSAGES):
        report.append(f"#### Channel leakage · {scope}")
        labels = [*(f"Quality from embedding · {name}" for name in names),
                  *(f"Embedding PC{i + 1} from quality" for i in range(COMPONENTS))]
        scores = [np.concatenate([r2(total) for total in results[method]["leakage"][scope]])
                  for method in METHODS]
        table(report, ["R² target", *METHODS], zip(labels, *scores, strict=True))
    table(report, ["Method", "kNN-10 overlap with pc10", "kNN-10 overlap with pc10+raw",
                   "CCA canonical correlations with pc10"], matches)
    labels = [*(f"Explorer {name} from embedding" for name in pc_names),
              *(f"{name}{' †' if name in LEVEL_LABELS else ''} from embedding" for name in raw_names),
              *(f"Embedding PC{i + 1} from pc10+raw" for i in range(COMPONENTS))]
    scores = [np.concatenate([
        r2(results[method]["acoustic_from_embedding"]), r2(results[method]["embedding_from_acoustic"])
    ]) for method in METHODS]
    table(report, ["Acoustic comparison · held-out R²", *METHODS], zip(labels, *scores, strict=True))


def summary_row(name, descriptor_names, results, k, identity, matches):
    """Each cell lists original, regression residual and NAP, in that order."""
    def triplet(values):
        return " / ".join(f"{value:.3f}" if np.isfinite(value) else "—" for value in values)

    leakage = {method: r2(results[method]["leakage"]["pooled"][0]) for method in METHODS}
    descriptors = ("noise_floor_dbfs", "snr_db", "bandwidth_hz", "log2_original_rate_khz")
    selected = [triplet(leakage[method][descriptor_names.index(target)] for method in METHODS)
                if target in descriptor_names else "—" for target in descriptors]
    return (name, *selected, k, triplet(identity[method][0] for method in METHODS),
            triplet(match[1] for match in matches), " / ".join(", ".join(match[3].split(", ")[:3])
                                                              for match in matches))


def save_cleaned(path, ids, layers, k, residual, nap):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        stage = Path(stream.name)
    try:
        np.savez_compressed(stage, schema_version=1, voice_ids=np.asarray(ids), layers=layers,
                            method="residual", embeddings=residual.astype(np.float32),
                            nap=nap.astype(np.float32), nap_k=k)
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)


def analyze(embedding_path, quality_path, voices_path, output, report_path, seed=71):
    catalog = json.loads(voices_path.read_text(encoding="utf-8"))
    ids = [row["id"] for row in catalog["voices"]]
    pool = load_pool(voices_path)
    if len(set(ids)) != len(ids) or len(ids) <= COMPONENTS or pool.ids != ids:
        raise ValueError(f"expected more than {COMPONENTS} ordered catalog voices with complete acoustic rows")
    names_pc = [axis.get("title", axis["label"]) for axis in catalog["axes"] if axis["group"] == "PCA"]
    raw_filtered = pool.raw[:, [name not in LEVEL_LABELS for name in pool.raw_names]]
    if not raw_filtered.shape[1]:
        raise ValueError("pc10+raw requires a measurement outside the absolute-loudness columns")
    acoustic = np.column_stack([pool.pcs, pool.raw])
    combined = np.column_stack([pool.pcs, raw_filtered])
    distances = squared_distances(pool.pcs)
    pca_neighbors = neighbours(distances)
    combined_neighbors = neighbours(median_scaled_distance(pool.pcs) + median_scaled_distance(raw_filtered))
    splits = list(split_three(len(ids), 5, seed))
    quality_data = json.loads(quality_path.read_text(encoding="utf-8"))

    with np.load(embedding_path, allow_pickle=False) as bundle:
        names, quality, passage_rows = validate_inputs(bundle, quality_data, ids)
        q = by_voice(quality, passage_rows)
        paired = np.flatnonzero((passage_rows[0] >= 0) & (passage_rows[1] >= 0))
        if not len(paired):
            raise ValueError("identity evaluation needs at least one paired voice")
        summary = ["# Speaker embeddings · offline analysis", "",
                   "Cells give original / regression residual / NAP. Leakage is pooled held-out R², "
                   "identification is held-out cosine rank-1, and NAP rank is the full-data selection."]
        summary_rows = []
        report = [
            f"{len(ids)} catalog voices, {len(quality)} readings, {len(paired)} paired voices. "
            f"Readings per passage were {', '.join(f'{task} {np.sum(rows >= 0)}' for task, rows in zip(PASSAGES, passage_rows))}.", "",
            "Source audio is CLAC (Haulcy & Glass, 2021), licensed CC BY-SA 4.0.", "",
            "Recording descriptors are acoustic proxies. Speech dynamics can affect SNR, bandwidth, "
            "tilt and the reverberation proxy. Linear R² measures the signal recovered by these ridge "
            "probes. Negative R² indicates higher prediction error than the training-mean baseline.", "",
            "The pooled analysis averages the available passages equally for each voice. The acoustic "
            "reference uses the benchmark’s Grandfather-first, Rainbow-fallback measurements. "
            "The raw leakage baseline includes all raw axes. The filtered raw block in pc10+raw excludes "
            "the benchmark’s absolute-loudness axes (†).", "",
            "Each outer fold holds out voices for evaluation, with disjoint groups of remaining voices "
            "for fitting the cleaner and training ridge probes. Both passages of a speaker stay in "
            "the same group. R² sums squared errors and training-mean baseline errors across folds. "
            "Embedding PC targets are fitted inside the probe-training split and ordered by explained "
            "variance. Three-fold CV within the probe-training voices chooses the ridge penalty "
            "separately for each target by validation squared error. The grid runs from 10⁻⁸ to "
            "10¹⁰ per training row in half-decade steps and includes the training-mean model "
            "(infinite penalty). Predictor scaling is refit in each inner fold. "
            "NAP rank is tuned by a separate three-way CV on the cleaner-training voices, minimizing "
            "mean positive quality-prediction R² with a 0.005 tolerance for smaller ranks.", "",
            "CCA and neighbour overlap use the full-data representations. Neighbours use Euclidean "
            "distance on standardized embedding PCs and the existing PC coordinates. The combined "
            "acoustic space sums squared distances after median-distance scaling of each block.",
            "", "## Recording conditions in the acoustic reference",
        ]
        qc = []
        for features in (pool.pcs, pool.raw, raw_filtered):
            qc.append(r2(sum(probe(features[fit], q[fit], features[test], q[test]) for _, fit, test in splits)))
        table(report, ["Descriptor", "pc10 R²", "Raw R²", "Raw without absolute loudness R²"],
              zip(names, *qc, strict=True))
        for name, layers, readings in embedding_groups(bundle):
            x, q, results, fold_k, galleries = evaluate_group(
                readings, quality, passage_rows, acoustic, combined, splits, seed
            )
            cleaner = fit_cleaner(x, q)
            k = min(choose_k(x, q, seed), len(cleaner.directions))
            identity, matches, reduced = {}, [], {}
            for method in METHODS:
                cleaned = cleaner.apply(x, q, method, k)
                center, basis = pca(cleaned)
                scores = (cleaned - center) @ basis
                reduced[method] = standardize(scores)
                local = neighbours(squared_distances(reduced[method]))
                cca = canonical_correlations(scores, pool.pcs)
                matches.append((method, overlap(local, pca_neighbors), overlap(local, combined_neighbors),
                                ", ".join(f"{value:.3f}" for value in cca)))
                fold_scores = np.concatenate(results[method]["identity"])
                full_passages = [heldout_passage(readings, quality, rows, paired, cleaner, method, k)[0]
                                 for rows in passage_rows]
                identity[method] = (*fold_scores.mean(axis=0), *identity_scores(*full_passages).mean(axis=0))
            save_cleaned(output / f"{name}-cleaned.npz", ids, layers, k, reduced["residual"], reduced["nap"])
            layer_description = ("Speaker embedding head" if layers[0] == -1 else
                                 f"Mean of mean/std-pooled hidden layers {layers[0]}–{layers[-1]}")
            report.extend([f"## {name}", "", f"{layer_description}.", ""])
            report_group(report, results, names, names_pc, pool.raw_names, k, fold_k, galleries, identity, matches)
            summary_rows.append(summary_row(name, names, results, k, identity, matches))
            print(f"Analyzed {name} ({len(ids)} voices, NAP k={k})", flush=True)

    table(summary, ["Model", "Noise floor", "SNR", "Bandwidth", "Rate", "NAP rank", "ID rank-1",
                    "kNN-10 overlap with pc10", "Top 3 CCA with pc10"], summary_rows)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(summary + report).rstrip() + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, default=Path("data/embeddings/embeddings.npz"))
    parser.add_argument("--quality", type=Path, default=Path("data/readings/quality.json"))
    parser.add_argument("--voices", type=Path, default=Path("data/explorer/voices.json"))
    parser.add_argument("--output", type=Path, default=Path("data/embeddings"))
    parser.add_argument("--report", type=Path, default=Path("docs/research/embeddings.md"))
    parser.add_argument("--seed", type=int, default=71)
    args = parser.parse_args()
    analyze(args.embeddings, args.quality, args.voices, args.output, args.report, args.seed)


if __name__ == "__main__":
    main()
