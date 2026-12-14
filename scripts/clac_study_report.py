"""Report held-out PCA and rank stability for the CLAC eGeMAPS study."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Feature groups that mostly describe the recording rather than the voice.
# Absolute loudness follows microphone gain. Spectral tilt also follows the
# microphone's frequency response, though it carries voice quality as well.
LEVEL = [
    "loudness_sma3_amean", "loudness_sma3_percentile20.0", "loudness_sma3_percentile50.0",
    "loudness_sma3_percentile80.0", "loudness_sma3_pctlrange0-2", "loudness_sma3_meanRisingSlope",
    "loudness_sma3_stddevRisingSlope", "loudness_sma3_meanFallingSlope",
    "loudness_sma3_stddevFallingSlope", "equivalentSoundLevel_dBp",
]
TILT_PREFIXES = ("alphaRatio", "hammarbergIndex", "slopeV", "slopeUV")
DROPS = {"none": "all features", "level": "without loudness level",
         "level+tilt": "without loudness level or spectral tilt"}


def dropped_columns(columns, drop):
    if drop == "none":
        return []
    removed = [column for column in columns if column in LEVEL]
    if drop == "level+tilt":
        removed += [column for column in columns if column.startswith(TILT_PREFIXES)]
    return removed


def read_recording(root):
    """Raw-file level for each accepted reading, to check axes against gain."""
    rows = {}
    for path in sorted((root / "speakers").glob("*.json")):
        record = json.loads(path.read_text())
        for task, reading in record["readings"].items():
            if reading.get("accepted"):
                rows[(record["speaker"], task)] = {
                    "log_rms": np.log10(reading["rms"]), "log_peak": np.log10(reading["peak"]),
                }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(["speaker", "task"])


def recording_correlation(scores, recording, count=10):
    passages = scores.xs(0, level="sentence").iloc[:, :count]
    joined = passages.join(recording, how="inner")
    return pd.DataFrame({
        column: joined[passages.columns].rank().corrwith(joined[column].rank())
        for column in recording.columns
    })


def read_study(root):
    rows = []
    for path in sorted((root / "speakers").glob("*.json")):
        record = json.loads(path.read_text())
        for task, reading in record["readings"].items():
            if not reading.get("accepted") or "features" not in reading:
                continue
            rows.append((record["speaker"], task, 0, reading["features"]))
            rows.extend((record["speaker"], task, int(sentence), segment["features"])
                        for sentence, segment in reading["sentences"].items())
    if not rows:
        raise ValueError("no accepted readings")
    index = pd.MultiIndex.from_tuples([row[:3] for row in rows], names=["speaker", "task", "sentence"])
    return pd.DataFrame([row[3] for row in rows], index=index, dtype=float)


NORMALIZATIONS = {"standard": "", "rank": "rank-normalized, "}


def rank_normalize(features, train):
    """Map each feature through the training voices' empirical CDF onto a standard normal.

    Heavy tails (for example, coefficients of variation whose mean is near zero)
    then cannot dominate the projection. Values beyond the training range are
    clamped to its extreme quantiles.
    """
    inverse = np.vectorize(NormalDist().inv_cdf)
    result = {}
    for column in features.columns:
        reference = np.sort(train[column].dropna().to_numpy())
        values = features[column].to_numpy()
        if len(reference) < 2:
            result[column] = values
            continue
        n = len(reference)
        rank = (np.searchsorted(reference, values, "left") + np.searchsorted(reference, values, "right")) / 2
        probability = np.clip(rank / n, 0.5 / n, 1 - 0.5 / n)
        result[column] = np.where(np.isnan(values), np.nan, inverse(probability))
    return pd.DataFrame(result, index=features.index)


def split(features, seed):
    """Held-out speakers and the training rows (full Grandfather readings) for fitting."""
    complete = features.xs(0, level="sentence")
    first = complete.xs("grandfather", level="task").index
    second = complete.xs("rainbow", level="task").index
    paired = first.intersection(second).sort_values().to_numpy()
    if len(paired) < 6:
        raise ValueError(f"need at least six paired speakers; found {len(paired)}")
    shuffled = np.random.default_rng(seed).permutation(paired)
    test_size = max(3, int(np.ceil(.25 * len(paired))))
    train_ids, test_ids = shuffled[test_size:], shuffled[:test_size]
    speakers = features.index.get_level_values("speaker")
    train_mask = (speakers.isin(train_ids)
                  & (features.index.get_level_values("task") == "grandfather")
                  & (features.index.get_level_values("sentence") == 0))
    return train_ids, test_ids, train_mask, speakers.isin(test_ids)


def remove_level(features, level, train_mask):
    """Regress each feature on the file's recording level (fit on training rows) and keep the residual.

    Sentence rows use their whole reading's level. Rows without a level are left unchanged.
    """
    x = level.reindex(features.index.droplevel("sentence")).to_numpy()
    train_x = x[train_mask]
    result = {}
    for column in features.columns:
        y = features[column].to_numpy()
        usable = train_mask & ~np.isnan(y) & ~np.isnan(x)
        xs, ys = x[usable], y[usable]
        slope = np.cov(xs, ys, bias=True)[0, 1] / xs.var() if len(xs) > 2 and xs.var() > 0 else 0.0
        centered = np.where(np.isnan(x), 0.0, x - np.nanmean(train_x))
        result[column] = y - slope * centered
    return pd.DataFrame(result, index=features.index)


def prepare(features, train_mask, drop, normalize, level=None):
    """Drop feature groups, rescale, and optionally remove recording level, in that order."""
    kept = features.drop(columns=dropped_columns(features.columns, drop))
    if normalize == "rank":
        kept = rank_normalize(kept, kept.loc[train_mask])
    if level is not None:
        kept = remove_level(kept, level, train_mask)
    return kept


def fit_projection(features, train, threshold):
    average = train.mean()
    spread = train.std(ddof=0)
    columns = spread.index[(train.notna().mean() >= threshold) & (spread > 1e-8)]
    if len(columns) < 2:
        raise ValueError("need at least two nonconstant features")
    standardized = (features[columns] - average[columns]) / spread[columns]
    train_z = standardized.loc[train.index].fillna(0)
    _, singular, vectors = np.linalg.svd(train_z, full_matrices=False)
    names = [f"PC{index}" for index in range(1, len(singular) + 1)]
    loadings = pd.DataFrame(vectors, index=names, columns=columns)
    variance = pd.Series(singular ** 2 / np.sum(singular ** 2), index=names, name="fraction")
    scores = pd.DataFrame(standardized.fillna(0) @ loadings.T, index=features.index)
    return scores, loadings, variance


def matched_ranks(left, right):
    speakers = left.index.intersection(right.index)
    first, second = left.loc[speakers], right.loc[speakers]
    matched = first.notna() & second.notna()
    valid = matched.sum()
    correlations = first.where(matched).rank().corrwith(second.where(matched).rank()).where(valid >= 3)
    return correlations, valid


def stability(frame):
    sections = {
        (task, sentence): group.droplevel(["task", "sentence"])
        for (task, sentence), group in frame.groupby(level=["task", "sentence"])
    }
    grandfather, rainbow = sections[("grandfather", 0)], sections[("rainbow", 0)]
    between, valid = matched_ranks(grandfather, rainbow)
    median_within = {}
    for task in ("grandfather", "rainbow"):
        fragments = [part for (key, sentence), part in sections.items() if key == task and sentence > 0]
        comparisons = [matched_ranks(a, b)[0] for a, b in combinations(fragments, 2)]
        if comparisons:
            estimates = pd.DataFrame(comparisons, columns=frame.columns)
            median_within[f"{task}_within_spearman"] = estimates.median()
            median_within[f"{task}_sentence_pairs"] = estimates.notna().sum()
    return pd.DataFrame({
        "between_passages_spearman": between, "between_passages_n": valid,
        **median_within,
    })


def displacement(scores):
    sections = {
        (task, sentence): group.droplevel(["task", "sentence"])
        for (task, sentence), group in scores.groupby(level=["task", "sentence"])
    }
    def distances(left, right):
        ids = left.index.intersection(right.index)
        if len(ids) < 3:
            return None
        a, b = left.loc[ids].to_numpy(), right.loc[ids].to_numpy()
        grid = np.linalg.norm(a[:, np.newaxis, :] - b[np.newaxis, :, :], axis=2)
        return len(ids), np.median(np.diag(grid)), np.median(grid[~np.eye(len(ids), dtype=bool)])

    pairs = {"between passages": [(sections[("grandfather", 0)], sections[("rainbow", 0)])]}
    for task in ("grandfather", "rainbow"):
        fragments = [part for (key, sentence), part in sections.items() if key == task and sentence > 0]
        pairs[f"within {task}"] = combinations(fragments, 2)
    rows = []
    for comparison, groups in pairs.items():
        measurements = [result for left, right in groups if (result := distances(left, right)) is not None]
        if measurements:
            speakers, same, different = np.median(measurements, axis=0)
            rows.append({"comparison": comparison, "section_pairs": len(measurements),
                         "median_matched_speakers": speakers, "same_voice_distance": same,
                         "different_voice_distance": different})
    return pd.DataFrame(rows)


def draw_map(scores, variance, output):
    passages = scores.xs(0, level="sentence")
    first = passages.xs("grandfather", level="task")
    second = passages.xs("rainbow", level="task").loc[first.index]
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    for speaker in first.index:
        ax.plot([first.at[speaker, "PC1"], second.at[speaker, "PC1"]],
                [first.at[speaker, "PC2"], second.at[speaker, "PC2"]],
                color="#687f83", alpha=.28, linewidth=.7)
    ax.scatter(first.PC1, first.PC2, s=22, color="#22694d", label="Grandfather")
    ax.scatter(second.PC1, second.PC2, s=22, color="#b44f30", label="Rainbow")
    ax.set(xlabel=f"PC1 ({variance.PC1:.1%} of training variance)",
           ylabel=f"PC2 ({variance.PC2:.1%} of training variance)",
           title="Same voices, different passages")
    ax.legend(title=f"{len(first)} held-out speakers")
    ax.grid(alpha=.15)
    fig.savefig(output / "pca-passages.png", dpi=150)
    plt.close(fig)


def draw_stability(table, output):
    columns = [label for label in ("grandfather_within_spearman", "rainbow_within_spearman",
                                  "between_passages_spearman") if label in table]
    strongest = table.sort_values("between_passages_spearman", ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    image = ax.imshow(strongest[columns].to_numpy(), vmin=-1, vmax=1, cmap="RdBu", aspect="auto")
    ax.set_xticks(range(len(columns)), [label.replace("_spearman", "").replace("_", " ") for label in columns])
    ax.set_yticks(range(len(strongest)), strongest.index, fontsize=8)
    ax.set_title("Features with the highest cross-passage rank agreement")
    fig.colorbar(image, ax=ax, label="Spearman correlation")
    fig.savefig(output / "feature-stability.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/clac-study"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--drop", choices=DROPS, default="none",
                        help="feature groups to leave out of the projection")
    parser.add_argument("--normalize", choices=NORMALIZATIONS, default="standard",
                        help="per-feature scaling before PCA")
    parser.add_argument("--remove-level", action="store_true",
                        help="regress each feature on recording level before PCA")
    args = parser.parse_args()
    output = args.output or args.input / "report"
    output.mkdir(parents=True, exist_ok=True)

    raw = read_study(args.input)
    removed = dropped_columns(raw.columns, args.drop)
    train_ids, test_ids, train_mask, test_mask = split(raw, args.seed)
    paired = np.concatenate([train_ids, test_ids])
    recording = read_recording(args.input)
    level = recording["log_rms"] if args.remove_level else None
    features = prepare(raw, train_mask, args.drop, args.normalize, level)
    scores, loadings, variance = fit_projection(features, features.loc[train_mask], threshold=.95)
    scores = scores.loc[test_mask]
    feature_table = stability(features.loc[test_mask, loadings.columns])
    pc_table = stability(scores.iloc[:, :min(10, len(variance) - 1)])
    distance_table = displacement(scores.iloc[:, :min(5, len(variance) - 1)])
    gain_table = recording_correlation(scores, recording)
    features.to_csv(output / "features.csv")
    scores.to_csv(output / "held-out-scores.csv")
    loadings.to_csv(output / "loadings.csv")
    variance.to_csv(output / "explained-variance.csv")
    feature_table.to_csv(output / "feature-stability.csv")
    pc_table.to_csv(output / "pc-stability.csv")
    distance_table.to_csv(output / "pca-displacement.csv", index=False)
    gain_table.to_csv(output / "recording-correlation.csv")
    draw_map(scores, variance, output)
    draw_stability(feature_table, output)
    print(f"Projection: {NORMALIZATIONS[args.normalize]}{DROPS[args.drop]}"
          f"{', recording level removed' if args.remove_level else ''} ({len(removed)} features dropped)")
    print(f"{len(paired)} paired speakers; {len(train_ids)} training, {len(test_ids)} held out; "
          f"{len(loadings.columns)} nonconstant features; {len(features)} passage/sentence rows.")
    print(pc_table.round(3).to_string())
    print(distance_table.round(3).to_string(index=False))
    print("Spearman correlation with raw recording level (held-out passages):")
    print(gain_table.round(3).to_string())
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
