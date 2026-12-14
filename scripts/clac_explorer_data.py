"""Export study voices for the browser: explorer axes and the listener's clip catalog.

voices.json holds PCA projections and raw measurements for the explorer.
clips.json lists every aligned sentence of every accepted reading as a listening
clip, cut from the CLAC ZIP by the server on request.

Each projection is fit exactly as in clac_study_report.py (same training split
and seed), then applied to every voice's full passage readings.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.clac_study_report import fit_projection, prepare, read_recording, read_study, split

COMPONENTS = 10
TASKS = ("grandfather", "rainbow")
# The sentence with the widest coverage and a useful length in each passage.
PREFERRED_SENTENCE = {"grandfather": 7, "rainbow": 1}
# (normalization, dropped groups, recording level removed, report directory).
# The chart offers one cleaned projection; clac_study_report.py can still fit the others.
PROJECTIONS = [
    ("rank", "level", True, "report-rank-no-level-resid"),
]

BASES = {
    "F0semitoneFrom27.5Hz": "Pitch", "F1frequency": "F1", "F2frequency": "F2", "F3frequency": "F3",
    "F1bandwidth": "F1 bandwidth", "F2bandwidth": "F2 bandwidth", "F3bandwidth": "F3 bandwidth",
    "F1amplitudeLogRelF0": "F1 level re F0", "F2amplitudeLogRelF0": "F2 level re F0",
    "F3amplitudeLogRelF0": "F3 level re F0", "loudness": "Loudness", "jitterLocal": "Jitter",
    "shimmerLocaldB": "Shimmer", "HNRdBACF": "Harmonics-to-noise", "logRelF0-H1-H2": "H1–H2",
    "logRelF0-H1-A3": "H1–A3", "alphaRatio": "Alpha ratio", "hammarbergIndex": "Hammarberg index",
    "slope": "Slope", "spectralFlux": "Spectral flux", "mfcc": "MFCC",
}
STATS = {
    "amean": "mean", "stddevNorm": "variation", "percentile20.0": "20th percentile",
    "percentile50.0": "median", "percentile80.0": "80th percentile", "pctlrange0-2": "20–80 range",
    "meanRisingSlope": "rising slope", "stddevRisingSlope": "rising slope variation",
    "meanFallingSlope": "falling slope", "stddevFallingSlope": "falling slope variation",
}
UNITS = {"F1": "Hz", "F2": "Hz", "F3": "Hz", "F1 bandwidth": "Hz", "F2 bandwidth": "Hz",
         "F3 bandwidth": "Hz", "F1 level re F0": "dB", "F2 level re F0": "dB",
         "F3 level re F0": "dB", "Shimmer": "dB", "Harmonics-to-noise": "dB", "H1–H2": "dB",
         "H1–A3": "dB", "Alpha ratio": "dB"}
SPECIAL = {
    "loudnessPeaksPerSec": "Loudness peaks per second",
    "VoicedSegmentsPerSec": "Voiced segments per second",
    "MeanVoicedSegmentLengthSec": "Voiced segment length, mean (s)",
    "StddevVoicedSegmentLengthSec": "Voiced segment length, SD (s)",
    "MeanUnvoicedSegmentLength": "Unvoiced segment length, mean (s)",
    "StddevUnvoicedSegmentLength": "Unvoiced segment length, SD (s)",
    "equivalentSoundLevel_dBp": "Equivalent sound level (dB)",
}
# Pitch levels are shown in Hz; pitch ranges and slopes stay in semitones.
HZ_STATS = {"amean", "percentile20.0", "percentile50.0", "percentile80.0"}


def describe(feature):
    """Readable label and whether semitone values convert to Hz."""
    if feature in SPECIAL:
        return SPECIAL[feature], False
    match = re.fullmatch(r"(.+?)(V|UV)?(?:_sma3nz|_sma3)_(.+)", feature)
    if not match:
        return feature, False
    base, voicing, stat = match.groups()
    number = ""
    if base.startswith("mfcc"):
        number, base = base[4:], "mfcc"
    elif slope := re.fullmatch(r"slope(U?V)(\d+)-(\d+)", base):
        voicing, number, base = slope[1], f"{slope[2]}–{slope[3]} Hz", "slope"
    name = " ".join(part for part in (BASES.get(base, base), number) if part)
    if voicing:
        name += ", unvoiced" if voicing == "UV" else ", voiced"
    label = f"{name}, {STATS.get(stat, stat)}"
    to_hz = base == "F0semitoneFrom27.5Hz" and stat in HZ_STATS
    if to_hz:
        label += " (Hz)"
    elif base == "F0semitoneFrom27.5Hz" and stat != "stddevNorm":
        label += " (st)"
    elif stat != "stddevNorm" and (unit := UNITS.get(BASES.get(base, base))):
        label += f" ({unit})"
    return label, to_hz


def rounded(value):
    if value is None or not math.isfinite(value):
        return None
    return float(f"{value:.4g}")


def short_name(feature):
    return describe(feature)[0].removesuffix(" (Hz)").removesuffix(" (st)").removesuffix(" (dB)")


def pitch_orientation(weights):
    pitch = [column for column in weights.index if column.startswith("F0semitoneFrom27.5Hz_sma3nz_percentile50")]
    return -1.0 if pitch and weights[pitch[0]] < 0 else 1.0


def main():
    from scripts.clac_prepare import read_prompts

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/clac-study"))
    parser.add_argument("--paper", type=Path, default=Path("data/clac-paper.pdf"))
    parser.add_argument("--output", type=Path, default=Path("data/explorer/voices.json"))
    parser.add_argument("--clips", type=Path, default=Path("data/explorer/clips.json"))
    parser.add_argument("--seed", type=int, default=71)
    args = parser.parse_args()

    features = read_study(args.input)
    passages = features.xs(0, level="sentence")
    # The same split and preparation the report uses, so projections match its tables.
    _, _, train_mask, _ = split(features, args.seed)

    axes = []
    columns = {}
    level = read_recording(args.input)["log_rms"]
    for normalize, drop, residual, directory in PROJECTIONS:
        prepared = prepare(features, train_mask, drop, normalize, level if residual else None)
        scores, loadings, variance = fit_projection(prepared, prepared.loc[train_mask], threshold=.95)
        scores = scores.xs(0, level="sentence")
        report = args.input / directory
        stability = pd.read_csv(report / "pc-stability.csv", index_col=0)
        gain = pd.read_csv(report / "recording-correlation.csv", index_col=0)
        for pc in loadings.index[:COMPONENTS]:
            # Orient each component so higher values mean higher pitch where it loads on pitch,
            # which keeps the sign stable across refits.
            weights = loadings.loc[pc]
            sign = pitch_orientation(weights)
            top = weights.abs().sort_values(ascending=False).head(5).index
            key = f"{normalize}:{drop}{':resid' if residual else ''}:{pc}"
            columns[key] = scores[pc] * sign
            axes.append({
                "id": key, "group": "PCA", "label": f"{pc} ({variance[pc]:.0%})",
                "title": pc, "variance": rounded(variance[pc]),
                "passage_agreement": rounded(stability.at[pc, "between_passages_spearman"]),
                "recording_correlation": rounded(gain.at[pc, "log_rms"]),
                "loadings": [[short_name(c), rounded(weights[c] * sign)] for c in top],
            })

    stability = pd.read_csv(args.input / "report" / "feature-stability.csv", index_col=0)
    for feature in features.columns:
        values = passages[feature]
        if values.notna().mean() < .95 or values.std() < 1e-8:
            continue
        label, to_hz = describe(feature)
        columns[feature] = 27.5 * 2 ** (values / 12) if to_hz else values
        axes.append({
            "id": feature, "group": "Measurements", "label": label, "title": label,
            "feature": feature,
            "passage_agreement": rounded(stability.at[feature, "between_passages_spearman"])
            if feature in stability.index else None,
        })

    table = pd.DataFrame(columns)
    prompts = read_prompts(args.paper)
    # Same script fingerprint as clac_prepare.py, so prepared and study clips group together.
    scripts = {task: hashlib.sha256("\n".join(prompts[task]).encode()).hexdigest() for task in TASKS}
    voices = []
    clips = []
    for path in sorted((args.input / "speakers").glob("*.json")):
        record = json.loads(path.read_text())
        speaker = record["speaker"]
        entry = {"id": speaker, "values": {}, "clips": {}}
        for task in TASKS:
            reading = record["readings"].get(task, {})
            if not reading.get("accepted") or (speaker, task) not in table.index:
                continue
            entry["values"][task] = [rounded(v) for v in table.loc[(speaker, task)].to_numpy()]
            sentences = reading["sentences"]
            for number, span in sorted(sentences.items(), key=lambda item: int(item[0])):
                identity = ["clac-study", speaker, task, scripts[task], int(number), span["start"], span["end"]]
                clips.append({
                    "id": "clac:" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24],
                    "voice": f"clac:{speaker}", "task": task, "sentence": int(number),
                    "gender": "female", "script": scripts[task], "text": prompts[task][int(number) - 1],
                    "duration": round(span["end"] - span["start"], 3),
                    "url": f"audio/{task}/{speaker}.wav?start={span['start']}&end={span['end']}",
                })
            number = str(PREFERRED_SENTENCE[task])
            if number not in sentences and sentences:
                number = min(sentences, key=lambda n: abs(int(n) - PREFERRED_SENTENCE[task]))
            if number in sentences:
                span = sentences[number]
                entry["clips"][task] = {"sentence": int(number), "start": span["start"], "end": span["end"]}
            entry["clips"].setdefault(task, {"sentence": 0, "start": 0, "end": reading["duration_seconds"]})
            entry["clips"][task]["duration"] = round(reading["duration_seconds"], 2)
        if entry["values"]:
            voices.append(entry)

    output = {
        "schema_version": 1, "source": "CLAC eGeMAPSv02 study",
        "sentences": {task: {str(i): text for i, text in enumerate(prompts[task], start=1)} for task in TASKS},
        "axes": axes, "voices": voices,
    }
    write(args.output, output)
    write(args.clips, {"schema_version": 1, "source": "CLAC study alignments", "clips": clips})
    print(f"{len(voices)} voices, {len(axes)} axes -> {args.output} "
          f"({args.output.stat().st_size / 1e6:.1f} MB)")
    print(f"{len(clips)} listening clips -> {args.clips} ({args.clips.stat().st_size / 1e6:.1f} MB)")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".json.part")
    staging.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    staging.replace(path)


if __name__ == "__main__":
    main()
