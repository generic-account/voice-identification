"""Build and evaluate a recording-residualized companion to the live voice catalog."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.model import LEVEL_LABELS, squared_distances
from bench.voices import load_pool
from scripts.analyze_embeddings import canonical_correlations, folds, neighbours, overlap, probe, r2, table
from scripts.clac_explorer_data import COMPONENTS, describe, pitch_orientation, rounded, short_name, write
from scripts.clac_study_report import fit_projection, matched_ranks, prepare, read_recording, read_study, split
from scripts.prepare_readings import QUALITY_NAMES

CONDITIONS = [name for name in QUALITY_NAMES if name != "speech_level_dbfs"]


def residualize(features, nuisance, train_mask):
    """Subtract training-fitted effects while preserving each feature's training mean."""
    x = nuisance.reindex(features.index).to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("every reading needs finite recording descriptors")
    result = {}
    for name, column in features.items():
        y = column.to_numpy()
        train = train_mask & np.isfinite(y)
        if not train.any():
            result[name] = y
            continue
        centered = x - x[train].mean(axis=0)
        scale = centered[train].std(axis=0)
        design = centered / np.where(scale > 1e-12, scale, 1)
        weights, *_ = np.linalg.lstsq(design[train], y[train] - y[train].mean(), rcond=None)
        result[name] = y - design @ weights
    return pd.DataFrame(result, index=features.index)


def passage_agreement(frame):
    first = frame.xs("grandfather", level="task")
    second = frame.xs("rainbow", level="task")
    return matched_ranks(first, second)[0]


def variance_loss(before, after):
    return (1 - after.var() / before.var()).replace([np.inf, -np.inf], np.nan)


def write_report(path, old, clean, quality, eligible, level, prepared_losses, raw_losses,
                 old_axes, clean_axes, train_count, proxy_losses):
    targets = quality.assign(log_rms=level).to_numpy()
    blocks = [old.pcs, clean.pcs, old.raw, clean.raw]
    filtered = [pool.raw[:, [name not in LEVEL_LABELS for name in pool.raw_names]] for pool in (old, clean)]
    scores = []
    for block in [*blocks, *filtered]:
        totals = np.zeros((2, targets.shape[1]))
        for positions in folds(len(eligible), 5, seed=71):
            test = eligible[positions]
            fit = np.setdiff1d(eligible, test)
            totals += probe(block[fit], targets[fit], block[test], targets[test])
        scores.append(r2(totals))

    report = [
        "# Recording-cleaned acoustic features", "",
        f"The companion catalog contains the same {len(old.ids)} CLAC voices as the live catalog. "
        "Source audio is CLAC (Haulcy & Glass, 2021), licensed CC BY-SA 4.0.", "",
        f"The fit uses the existing {train_count} Grandfather training readings (split seed 71). "
        "For PCA, the pipeline drops absolute loudness axes, applies the training empirical rank "
        "transform, and removes log RMS as before. It then subtracts the linear effects of ten "
        "per-reading descriptors. The descriptor predictors are themselves adjusted for log RMS "
        "using the same training rows, so this step preserves the level adjustment. PCA then uses "
        "the same training-standardized SVD and keeps ten components. Measurements are adjusted "
        "in the original display units using the same descriptors and log RMS, with their training "
        "means preserved. The speech-level descriptor is excluded from the fit.", "",
        "SNR uses the gap between active and quiet frames. It can correlate with voice quality, "
        "including harmonics-to-noise ratio, which can be lower for breathy voices. The modulation "
        "ratio is sensitive to speaking rhythm as well as room reverberation. Removing variation "
        "associated with these proxies can remove voice information. The variance tables quantify "
        "that trade-off but cannot identify the cause of the removed variation.", "",
        "## Held-out recording-condition prediction", "",
        f"Five folds cover the {len(eligible)} voices excluded from feature fitting, with one reading "
        "per voice (Grandfather first, Rainbow fallback). Probe penalties are selected per descriptor "
        "by three-fold CV on probe-training voices. R² pools squared errors and uses the training "
        "mean as baseline. The raw blocks use the benchmark's catalog-wide rank-normal scores. "
        "Full raw includes all Measurements axes, and the GP raw block excludes the benchmark's "
        "absolute-loudness axes. Speech level and log RMS are included as diagnostics.",
    ]
    table(report, ["Descriptor", "Original pc10 R²", "Cleaned pc10 R²", "Original raw R²", "Cleaned raw R²",
                   "Original GP raw R²", "Cleaned GP raw R²"],
          zip([*quality.columns, "log_rms"], *scores, strict=True))
    report.extend(["Linear residualization removes fitted associations on the training readings before "
                   "export. These probes measure what is recoverable on held-out voices after the "
                   "benchmark's transformations, so the two results can differ.", "",
                   "## Changes in the acoustic space", "",
                   "Geometry uses the benchmark's Euclidean distances on the exported PC coordinates. "
                   "The same-order Pearson correlations show movement in each axis. Absolute "
                   "best-match correlations also allow axes to change order or sign. All PC "
                   "correlations and passage agreement use speakers excluded from feature fitting."])
    x, y = old.pcs[eligible], clean.pcs[eligible]
    d = x.shape[1]
    correlation = np.corrcoef(x, y, rowvar=False)[:d, d:]
    table(report, ["PC", "Original variance %", "Cleaned variance %", "Same-order Pearson r",
                   "Best cleaned PC", "Best match |r|", "Original passage ρ", "Cleaned passage ρ"], [
        (before["title"], 100 * before["variance"], 100 * after["variance"], correlation[i, i],
         clean_axes[best]["title"], abs(correlation[i, best]), before["passage_agreement"], after["passage_agreement"])
        for i, (before, after) in enumerate(zip(old_axes, clean_axes, strict=True))
        for best in [np.argmax(abs(correlation[i]))]
    ])
    cca = ", ".join(f"{value:.3f}" for value in canonical_correlations(x, y))
    report.append(f"Held-out PC canonical correlations were {cca}.")
    table(report, ["Scope", "PC kNN-10 overlap", "Raw kNN-10 overlap"], [
        (scope, overlap(neighbours(squared_distances(pc_a)), neighbours(squared_distances(pc_b))),
         overlap(neighbours(squared_distances(raw_a)), neighbours(squared_distances(raw_b))))
        for scope, (pc_a, pc_b, raw_a, raw_b) in
        [("Held-out voices", [block[eligible] for block in blocks]), ("Full catalog", blocks)]
    ])
    report.extend(["## Measurements with the greatest variance loss", "",
                   "Loss is 100 × (1 − cleaned variance / original variance) on held-out voices. "
                   "The prepared block compares against the existing rank- and level-adjusted PCA "
                   "inputs. Raw compares against the unrounded measurements in display units."])
    table(report, ["Block", "Measurement", "Variance lost %"], [
        (block, short_name(name), 100 * loss)
        for block, losses in (("Prepared PCA inputs", prepared_losses), ("Raw measurements", raw_losses))
        for name, loss in losses.nlargest(12).items()
    ])
    report.extend([
        "The joint contribution of SNR and modulation is the additional variance removed when "
        "both predictors are included, with all other descriptors held fixed. The table includes "
        "the largest changes and the harmonics-to-noise measurements.",
    ])
    names = list(proxy_losses.abs().nlargest(10).index)
    names.extend(name for name in proxy_losses.index if name.startswith("HNRdBACF") and name not in names)
    table(report, ["Prepared PCA input", "Total variance lost %", "Additional loss with SNR and modulation (pp)"], [
        (short_name(name), 100 * prepared_losses[name], 100 * proxy_losses[name])
        for name in names
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(report).rstrip() + "\n", encoding="utf-8")


def build(study, quality_path, voices, output, report):
    if output.resolve() == voices.resolve() or output.name == "voices.json":
        raise ValueError("choose a separate output path for the cleaned catalog")
    catalog = json.loads(voices.read_text(encoding="utf-8"))
    data = json.loads(quality_path.read_text(encoding="utf-8"))
    if data["schema_version"] != 1 or not set(QUALITY_NAMES).issubset(data["descriptors"]):
        raise ValueError("incompatible recording quality descriptors")

    features = read_study(study)
    features = features.loc[features.index.get_level_values("sentence") == 0]
    train_ids, test_ids, train_mask, _ = split(features, 71)
    level = read_recording(study)["log_rms"]
    prepared = prepare(features, train_mask, "level", "rank", level).droplevel("sentence")
    quality = pd.DataFrame([
        data["voices"][voice][task] for voice, task in prepared.index
    ], index=prepared.index, columns=QUALITY_NAMES)
    level = level.reindex(prepared.index).to_frame()
    nuisance = residualize(quality[CONDITIONS], level, train_mask)
    cleaned = residualize(prepared, nuisance, train_mask)
    scores, loadings, variance = fit_projection(cleaned, cleaned.loc[train_mask], threshold=.95)

    rows = prepared.index.get_level_values("speaker")
    heldout = ~rows.isin(train_ids)
    paired_heldout = rows.isin(test_ids)
    scores = scores.iloc[:, :COMPONENTS].copy()
    for pc in scores.columns:
        scores[pc] *= pitch_orientation(loadings.loc[pc])
    agreement = passage_agreement(scores.loc[paired_heldout])
    gain = scores.loc[paired_heldout].rank().corrwith(level.loc[paired_heldout, "log_rms"].rank())

    old_axes = [axis for axis in catalog["axes"] if axis["group"] == "PCA"]
    axes = {}
    columns = {}
    for axis, pc in zip(old_axes, scores.columns, strict=True):
        weights = loadings.loc[pc] * pitch_orientation(loadings.loc[pc])
        top = weights.abs().nlargest(5).index
        axes[axis["id"]] = {**axis, "id": f"rank:level:clean:{pc}",
                            "label": f"{pc} ({variance[pc]:.0%})", "variance": rounded(variance[pc]),
                            "passage_agreement": rounded(agreement[pc]), "recording_correlation": rounded(gain[pc]),
                            "loadings": [[short_name(name), rounded(weights[name])] for name in top]}
        columns[axis["id"]] = scores[pc]

    measurements = [axis for axis in catalog["axes"] if axis["group"] == "Measurements"]
    raw = features[[axis["feature"] for axis in measurements]].droplevel("sentence").copy()
    for name in raw:
        if describe(name)[1]:
            raw[name] = 27.5 * 2 ** (raw[name] / 12)
    clean_raw = residualize(raw, pd.concat([level, quality[CONDITIONS]], axis=1), train_mask)
    raw_agreement = passage_agreement(clean_raw.loc[paired_heldout])
    for axis in measurements:
        name = axis["feature"]
        axes[axis["id"]] = {**axis, "passage_agreement": rounded(raw_agreement[name])}
        columns[axis["id"]] = clean_raw[name]

    old_pool = load_pool(voices)
    ids = [voice["id"] for voice in catalog["voices"]]
    if old_pool.ids != ids:
        raise ValueError("the reference catalog must have complete benchmark rows in catalog order")
    ordered = [axis["id"] for axis in catalog["axes"]]
    catalog["axes"] = [axes[name] for name in ordered]
    all_values = pd.DataFrame(columns)[ordered]
    chosen_readings = []
    for voice in catalog["voices"]:
        chosen_readings.append((voice["id"], "grandfather" if "grandfather" in voice["values"] else "rainbow"))
        voice["values"] = {
            task: [rounded(value) for value in all_values.loc[(voice["id"], task)]]
            for task in voice["values"]
        }
    write(output, catalog)
    clean_pool = load_pool(output)
    if clean_pool.ids != ids:
        raise ValueError("cleaned catalog must preserve all benchmark voices in order")

    probe_quality = quality.loc[chosen_readings]
    eligible = np.flatnonzero(~probe_quality.index.get_level_values("speaker").isin(train_ids))
    without_two = residualize(prepared, nuisance.drop(columns=["snr_db", "modulation_ratio_db"]), train_mask)
    losses = variance_loss(prepared.loc[heldout], cleaned.loc[heldout])
    write_report(report, old_pool, clean_pool, probe_quality, eligible, level["log_rms"], losses,
                 variance_loss(raw.loc[heldout], clean_raw.loc[heldout]), old_axes,
                 [axes[axis["id"]] for axis in old_axes], len(train_ids),
                 losses - variance_loss(prepared.loc[heldout], without_two.loc[heldout]))
    print(f"{len(clean_pool.ids)} voices, {len(axes)} axes -> {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/clac-study"))
    parser.add_argument("--quality", type=Path, default=Path("data/readings/quality.json"))
    parser.add_argument("--voices", type=Path, default=Path("data/explorer/voices.json"))
    parser.add_argument("--output", type=Path, default=Path("data/explorer/voices-clean.json"))
    parser.add_argument("--report", type=Path, default=Path("data/explorer/recording-cleaning-diagnostics.md"))
    args = parser.parse_args()
    build(args.input, args.quality, args.voices, args.output, args.report)


if __name__ == "__main__":
    main()
