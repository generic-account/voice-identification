"""Extract eGeMAPSv02 for complete CLAC readings and aligned sentences."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from io import BytesIO
import json
from pathlib import Path
import random
import time
from zipfile import ZipFile

import numpy as np
import opensmile
from faster_whisper import WhisperModel, decode_audio

from clac_archive import ROOT
from clac_prepare import SAMPLE_RATE, inspect_metadata, read_prompts, sentence_ranges

model = None
extractor = None
archive = None


def initialize(archive_path, threads):
    global model, extractor, archive
    model = WhisperModel("base.en", device="cpu", compute_type="int8",
                         cpu_threads=threads, download_root="data/models", local_files_only=True)
    extractor = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    if archive_path:
        archive = ZipFile(archive_path)


def measure(audio):
    values = extractor.process_signal(audio, SAMPLE_RATE).iloc[0]
    return {name: float(value) if np.isfinite(value) else None for name, value in values.items()}


def extract_speaker(speaker, input_dir, prompts, output):
    destination = output / f"{speaker}.json"
    started = time.monotonic()
    readings = {}
    for task, sentences in prompts.items():
        source = f"{task}/{speaker}.wav"
        try:
            audio_file = BytesIO(archive.read(ROOT + source)) if archive else str(input_dir / source)
            audio = decode_audio(audio_file, sampling_rate=SAMPLE_RATE)
        except (KeyError, ValueError, OSError) as error:
            readings[task] = {"error": str(error)}
            continue
        duration = len(audio) / SAMPLE_RATE
        if duration < 1.5:
            readings[task] = {"error": "less than 1.5 seconds of audio"}
            continue
        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio ** 2)))
        clipping_fraction = float(np.mean(np.abs(audio) >= 0.99))
        segments, _ = model.transcribe(audio, language="en", word_timestamps=True,
                                       vad_filter=True, condition_on_previous_text=False)
        words = [word for segment in segments for word in (segment.words or [])]
        similarity, ranges = sentence_ranges(sentences, words, duration)
        accepted = similarity >= .90 and rms >= .004 and clipping_fraction < .001
        passage = {"duration_seconds": duration, "peak": peak, "rms": rms,
                   "clipping_fraction": clipping_fraction, "script_similarity": similarity,
                   "accepted": accepted, "sentences": {}}
        if accepted:
            passage["features"] = measure(audio)
            for number, span in enumerate(ranges, start=1):
                if "start" not in span or span["end"] - span["start"] < 1.5:
                    continue
                start = round(span["start"] * SAMPLE_RATE)
                end = round(span["end"] * SAMPLE_RATE)
                passage["sentences"][str(number)] = {
                    **span, "features": measure(audio[start:end]),
                }
        readings[task] = passage

    record = {
        "schema_version": 1, "feature_set": "eGeMAPSv02", "opensmile_version": opensmile.__version__,
        "alignment_model": "faster-whisper base.en", "speaker": speaker, "readings": readings,
        "worker_seconds": round(time.monotonic() - started, 2),
    }
    staging = destination.with_suffix(".json.part")
    staging.write_text(json.dumps(record, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(destination)
    return speaker, record["worker_seconds"], sum(r.get("accepted", False) for r in readings.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/clac"))
    parser.add_argument("--archive", type=Path, help="read audio directly from the completed ZIP")
    parser.add_argument("--paper", type=Path, default=Path("data/clac-paper.pdf"))
    parser.add_argument("--output", type=Path, default=Path("data/clac-study"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()
    if args.workers < 1 or args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("worker, thread, and limit counts must be positive")
    prompts = read_prompts(args.paper)
    _, metadata = inspect_metadata(args.input / "metadata.xlsx")
    speakers = sorted(
        voice for voice, row in metadata.items()
        if row["gender"] == "female" and row["worker_country"] == "United States (US)"
    )
    if not args.archive:
        speakers = [voice for voice in speakers if all(
            (args.input / task / f"{voice}.wav").is_file() for task in prompts
        )]
    else:
        with ZipFile(args.archive) as source:
            names = set(source.namelist())
        speakers = [voice for voice in speakers if all(
            f"{ROOT}{task}/{voice}.wav" in names for task in prompts
        )]
    random.Random(args.seed).shuffle(speakers)
    speakers = speakers[:args.limit]
    if not speakers:
        parser.error("no eligible speakers have both recordings")
    destination = args.output / "speakers"
    destination.mkdir(parents=True, exist_ok=True)
    pending = [voice for voice in speakers if not (destination / f"{voice}.json").is_file()]
    print(f"{len(speakers)} selected; {len(pending)} remaining; {args.workers} worker(s)", flush=True)
    if not pending:
        return

    started = time.monotonic()
    file_counts = Counter()
    run = partial(extract_speaker, input_dir=args.input, prompts=prompts, output=destination)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(args.archive, args.threads)) as pool:
        for count, (speaker, elapsed, accepted) in enumerate(pool.map(run, pending), start=1):
            file_counts[accepted] += 1
            print(f"{count}/{len(pending)} {speaker}: {accepted}/2 readings accepted, "
                  f"{elapsed:.1f}s worker time, {time.monotonic() - started:.1f}s elapsed", flush=True)
    print(f"Accepted readings per speaker in this run: {dict(sorted(file_counts.items()))}", flush=True)


if __name__ == "__main__":
    main()
