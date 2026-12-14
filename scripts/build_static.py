"""Build the static listener and a release bundle from the local CLAC data."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import file_digest
from io import BytesIO
import json
import multiprocessing
import os
from pathlib import Path
import re
from shutil import copyfile
import tarfile
from time import perf_counter
from urllib.parse import parse_qs, unquote, urlsplit
import wave
from zipfile import ZipFile

if __package__:
    from .serve_listener import AUDIO, WEB, catalog, read_clip_frames
else:
    from serve_listener import AUDIO, WEB, catalog, read_clip_frames


PAGES_SIZE_LIMIT = 1_000_000_000
# Every clip plays at the same integrated loudness (ITU-R BS.1770), so recording level does not
# sway choices. A peak ceiling keeps the gain from clipping; quieter-than-target clips with high
# peaks stay a little below the target rather than distort.
LOUDNESS = {"target_lufs": -20.0, "peak_ceiling_dbfs": -1.0, "method": "BS.1770 gated, 400 ms blocks"}
archive = None


def biquad(kind, fc, q, rate, gain_db=0.0):
    from math import cos, pi, sin, sqrt

    w = 2 * pi * fc / rate
    alpha = sin(w) / (2 * q)
    if kind == "high_shelf":
        a = 10 ** (gain_db / 40)
        b = [a * ((a + 1) + (a - 1) * cos(w) + 2 * sqrt(a) * alpha), -2 * a * ((a - 1) + (a + 1) * cos(w)),
             a * ((a + 1) + (a - 1) * cos(w) - 2 * sqrt(a) * alpha)]
        den = [(a + 1) - (a - 1) * cos(w) + 2 * sqrt(a) * alpha, 2 * ((a - 1) - (a + 1) * cos(w)),
               (a + 1) - (a - 1) * cos(w) - 2 * sqrt(a) * alpha]
    else:
        b = [(1 + cos(w)) / 2, -(1 + cos(w)), (1 + cos(w)) / 2]
        den = [1 + alpha, -2 * cos(w), 1 - alpha]
    return [v / den[0] for v in b], [v / den[0] for v in den]


def loudness_lufs(audio, rate):
    """Integrated loudness of a mono float signal in LUFS (BS.1770-4 gating)."""
    import numpy as np
    from scipy.signal import lfilter

    weighted = lfilter(*biquad("high_shelf", 1681.974450955533, 0.7071752369554196, rate, 3.999843853973347), audio)
    weighted = lfilter(*biquad("high_pass", 38.13547087602444, 0.5003270373238773, rate), weighted)
    size, step = round(0.4 * rate), round(0.1 * rate)
    if len(weighted) < size:
        powers = np.array([np.mean(weighted ** 2)])
    else:
        starts = range(0, len(weighted) - size + 1, step)
        powers = np.array([np.mean(weighted[i:i + size] ** 2) for i in starts])
    level = lambda power: -0.691 + 10 * np.log10(np.maximum(power, 1e-12))
    gated = powers[level(powers) > -70]
    if not len(gated):
        return float(level(powers.mean()))
    gated = gated[level(gated) > level(gated.mean()) - 10]
    return float(level(gated.mean()))


def normalize_frames(frames, rate):
    """16-bit mono PCM bytes in, gain-adjusted int16 samples and the applied gain (dB) out."""
    import numpy as np

    audio = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768
    gain = LOUDNESS["target_lufs"] - loudness_lufs(audio, rate)
    peak = np.abs(audio).max()
    if peak > 0:
        gain = min(gain, LOUDNESS["peak_ceiling_dbfs"] - 20 * np.log10(peak))
    scaled = np.clip(np.round(audio * 10 ** (gain / 20) * 32768), -32768, 32767).astype(np.int16)
    return scaled, float(gain)


def static_catalog(server_catalog, prepared, output, reuse=True):
    """Replace audio URLs and group the encoding work by source recording."""
    clips = []
    jobs = defaultdict(list)
    for clip in server_catalog["clips"]:
        match = re.fullmatch(r"clac:([a-f0-9]{24})", clip["id"])
        if not match:
            raise ValueError(f"Unexpected CLAC clip ID: {clip['id']}")
        url = f"audio/{match[1]}.mp3"
        clips.append({**clip, "url": url})
        destination = output / url
        if reuse and destination.is_file() and destination.stat().st_size > 0:
            continue

        original = urlsplit(clip["url"])
        if original.path.startswith("clips/"):
            source = (prepared / unquote(original.path)).resolve()
            if not source.is_relative_to((prepared / "clips").resolve()):
                raise ValueError(f"Invalid prepared clip URL: {clip['url']}")
            start, end = 0, None
        else:
            recording = AUDIO.fullmatch("/" + original.path)
            if not recording:
                raise ValueError(f"Unexpected audio URL: {clip['url']}")
            task, speaker = recording.groups()
            source = f"CLAC-Dataset/{task}/{speaker}.wav"
            query = parse_qs(original.query)
            start = float(query.get("start", ["0"])[0])
            end = float(query["end"][0]) if "end" in query else None
        jobs[source].append((destination, start, end))
    return {**server_catalog, "static": True, "clips": clips}, jobs


def open_archive(path):
    global archive
    archive = ZipFile(path)


def encode_mp3(path, frames, rate):
    import soundfile

    # libsndfile maps compression onto the MPEG bitrate range for the given rate.
    # Target 64.5 so truncation selects 64 kbps at both prepared and study rates.
    if rate >= 32000:
        low, high = 32, 320
    elif rate >= 16000:
        low, high = 8, 160
    else:
        low, high = 8, 64
    compression = max(0, (high - 64.5) / (high - low))
    staging = path.with_suffix(".mp3.part")
    with soundfile.SoundFile(staging, "w", rate, 1, format="MP3", subtype="MPEG_LAYER_III",
                             bitrate_mode="CONSTANT", compression_level=compression) as mp3:
        mp3.write(frames)
    staging.replace(path)


def encode_recording(job):
    source, clips = job
    wav = BytesIO(archive.read(source)) if isinstance(source, str) else str(source)
    with wave.open(wav) as recording:
        if recording.getnchannels() != 1 or recording.getsampwidth() != 2:
            raise ValueError(f"Expected 16-bit mono PCM in {source}")
        gains = []
        for path, start, end in clips:
            rate = recording.getframerate()
            samples, gain = normalize_frames(read_clip_frames(recording, start, end), rate)
            encode_mp3(path, samples, rate)
            gains.append(gain)
    return gains


def write_json(path, data):
    staging = path.with_suffix(".json.part")
    staging.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n",
                       encoding="utf-8")
    staging.replace(path)


def describe_file(path):
    with path.open("rb") as stream:
        return {"size": path.stat().st_size, "sha256": file_digest(stream, "sha256").hexdigest()}


def build(data, output, bundle, workers, sample_voices=None, explorer=None):
    started = perf_counter()
    prepared = data / "prepared"
    study = data / "explorer" / "clips.json"
    explorer = explorer or data / "explorer" / "voices.json"
    if not study.is_file():
        raise FileNotFoundError(study)
    if not (prepared / "readings.jsonl").is_file():
        raise FileNotFoundError(prepared / "readings.jsonl")
    server_catalog = catalog(prepared, study)
    if sample_voices is not None:
        voices = set(list(dict.fromkeys(c["voice"] for c in server_catalog["clips"]))[:sample_voices])
        server_catalog["clips"] = [c for c in server_catalog["clips"] if c["voice"] in voices]
        server_catalog["features"] = {v: f for v, f in server_catalog["features"].items() if v in voices}
    explorer_data = explorer.read_bytes()

    # MP3s from a build with other loudness settings are re-encoded, not reused.
    marker = output / "audio-loudness.json"
    reuse = marker.is_file() and json.loads(marker.read_text()) == LOUDNESS
    static, jobs = static_catalog(server_catalog, prepared, output, reuse)
    if not static["clips"]:
        raise ValueError("The server catalog has no clips")
    if jobs:
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        (output / "audio").mkdir(exist_ok=True)
        pending = sum(len(clips) for clips in jobs.values())
        print(f"Encoding {pending:,} clips from {len(jobs):,} WAVs with {workers} workers",
              flush=True)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=open_archive, initargs=(data / "CLAC-Dataset.zip",)) as pool:
            done = 0
            gains = []
            for clip_gains in pool.map(encode_recording, jobs.items()):
                count = len(clip_gains)
                gains.extend(clip_gains)
                done += count
                if done // 1000 != (done - count) // 1000:
                    print(f"Encoded {done:,}/{pending:,} clips", flush=True)
        elapsed = perf_counter() - started
        print(f"Encoded {done:,} clips in {elapsed:.1f}s ({elapsed / done:.4f}s per clip)", flush=True)
        gains = sorted(gains)
        print(f"Gain applied (dB): min {gains[0]:+.1f}, median {gains[len(gains) // 2]:+.1f}, "
              f"max {gains[-1]:+.1f}", flush=True)
    write_json(marker, LOUDNESS)

    if sample_voices is not None:
        sample = json.loads(explorer_data)
        sample["voices"] = [v for v in sample["voices"] if f"clac:{v['id']}" in voices]
        write_json(output / "explorer.json", sample)
    else:
        (output / "explorer.json").write_bytes(explorer_data)
    write_json(output / "catalog.json", static)

    payload = ["catalog.json", "explorer.json", *(c["url"] for c in static["clips"])]
    manifest = {
        "schema_version": 1,
        "sample": sample_voices is not None,
        "files": {name: describe_file(output / name) for name in sorted(payload)},
    }
    write_json(output / "manifest.json", manifest)
    web_files = []
    for source in sorted(WEB.rglob("*")):
        if source.is_file():
            relative = source.relative_to(WEB)
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, destination)
            web_files.append(relative.as_posix())
    files = sorted(set(payload + ["manifest.json"] + web_files))
    size = sum((output / name).stat().st_size for name in files)
    if size >= PAGES_SIZE_LIMIT:
        raise ValueError(f"Site is {size:,} bytes, exceeding the GitHub Pages limit")

    bundle.parent.mkdir(parents=True, exist_ok=True)
    staging = bundle.with_name(bundle.name + ".part")
    with tarfile.open(staging, "w:gz", compresslevel=1) as tar:
        for name in files:
            tar.add(output / name, arcname=name, recursive=False)
    staging.replace(bundle)
    print(f"{len(static['clips']):,} clips, {len({c['voice'] for c in static['clips']}):,} voices")
    print(f"Site: {size:,} bytes at {output}")
    print(f"Bundle: {bundle.stat().st_size:,} bytes at {bundle}")
    print(f"Total time: {perf_counter() - started:.1f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="CLAC input directory")
    parser.add_argument("--output", type=Path, help="site directory (default: data/site)")
    parser.add_argument("--bundle", type=Path, help="release archive (default: beside the site)")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--sample-voices", type=int, metavar="N", help="build a sample in data/site-sample")
    parser.add_argument("--explorer", type=Path,
                        help="explorer voices file (default: <data-dir>/explorer/voices.json)")
    args = parser.parse_args()
    if args.workers < 1 or (args.sample_voices is not None and args.sample_voices < 2):
        parser.error("use at least one worker and at least two voices for a sample")
    data = args.data_dir.resolve()
    output = (args.output or Path("data/site-sample" if args.sample_voices else "data/site")).resolve()
    bundle = (args.bundle or output.with_name(output.name + ".tar.gz")).resolve()
    if bundle.is_relative_to(output):
        parser.error("place the bundle outside the site directory")
    for protected in (data / "sessions", Path("data/sessions").resolve(),
                      data / "prepared", data / "explorer"):
        if any(path.is_relative_to(protected) or protected.is_relative_to(path)
               for path in (output, bundle)):
            parser.error(f"output and bundle must be separate from {protected}")
    if bundle == data / "CLAC-Dataset.zip":
        parser.error("place the bundle outside the input ZIP")

    output.mkdir(parents=True, exist_ok=True)
    fd = os.open(output, os.O_RDONLY)
    try:
        flock(fd, LOCK_EX | LOCK_NB)
        build(data, output, bundle, args.workers, args.sample_voices,
              args.explorer.resolve() if args.explorer else None)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
