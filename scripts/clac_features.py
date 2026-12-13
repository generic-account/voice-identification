"""Measure pitch on full Grandfather recordings for the listener's pitch map."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import parselmouth


def pitch_features(sound):
    pitch = sound.to_pitch_ac(time_step=0.01, pitch_floor=75, pitch_ceiling=500)
    voiced = pitch.selected_array["frequency"]
    voiced = voiced[np.isfinite(voiced) & (voiced > 0)]
    if len(voiced) < 100:
        return None
    low, center, high = np.quantile(voiced, [0.1, 0.5, 0.9])
    return {
        "median_pitch_hz": round(float(center), 1),
        "pitch_span_st": round(float(12 * np.log2(high / low)), 1),
        "voiced_frames": len(voiced),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/clac"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()

    features = {}
    root = args.input.resolve()
    manifest = args.prepared / "readings.jsonl"
    with manifest.open(encoding="utf-8") as readings:
        for line in readings:
            row = json.loads(line)
            if row["task"] != "grandfather" or not any(
                "clip" in item for item in row.get("sentences", [])
            ):
                continue
            path = (root / row["source"]).resolve()
            if not path.is_relative_to(root):
                continue
            try:
                measured = pitch_features(parselmouth.Sound(str(path)))
            except parselmouth.PraatError as error:
                print(f"{row['speaker']}: {error}", file=sys.stderr)
                continue
            if measured:
                features[f"clac:{row['speaker']}"] = measured

    destination = args.prepared / "voice-features.json"
    staged = destination.with_suffix(".json.part")
    staged.write_text(json.dumps({
        "schema_version": 1, "source_task": "grandfather",
        "method": f"Praat {parselmouth.PRAAT_VERSION} autocorrelation, 75–500 Hz",
        "voices": features,
    }, indent=2) + "\n", encoding="utf-8")
    staged.replace(destination)
    print(f"Measured {len(features)} voices: {destination}")


if __name__ == "__main__":
    main()
