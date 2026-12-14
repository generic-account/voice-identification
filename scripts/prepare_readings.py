"""Prepare 16 kHz FLAC readings and recording-condition proxies directly from CLAC."""

import argparse
import io
import json
import math
import re
import tarfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from zipfile import ZipFile

import numpy as np
import soundfile as sf
from scipy import fft, signal

TASKS = ("grandfather", "rainbow")
RATE = 16_000
SCHEMA = 1
QUALITY_NAMES = (
    "noise_floor_dbfs", "snr_db", "bandwidth_hz", "noise_tilt_db_per_octave",
    "clipping_fraction", "dc_offset_fs", "hum_50_db", "hum_60_db",
    "modulation_ratio_db", "speech_level_dbfs", "log2_original_rate_khz",
)


def db(power):
    return 10 * np.log10(np.maximum(power, 1e-12))


def frames(audio, size, hop):
    if len(audio) < size:
        audio = np.pad(audio, (0, size - len(audio)))
    return np.lib.stride_tricks.sliding_window_view(audio, size)[::hop]


def hum_scores(audio, rate):
    # Use the quietest fifth of half-second segments for 2 Hz resolution near mains frequencies.
    segments = frames(audio, rate // 2, rate // 4)
    energy = np.einsum("ij,ij->i", segments, segments)
    quiet = segments[np.argsort(energy)[:max(1, math.ceil(len(segments) / 5))]]
    frequency, power = signal.periodogram(quiet, rate, window="hann")
    power = power.mean(axis=0)
    scores = []
    for mains in (50, 60):
        peaks = []
        for harmonic in mains * np.arange(1, 6):
            offset = abs(frequency - harmonic)
            peak = power[offset <= 2].max()
            floor = np.median(power[(offset >= 6) & (offset <= 12)])
            peaks.append(db(peak) - db(floor))
        # An isolated spectral peak contributes less than a series of harmonics.
        scores.append(float(np.mean(np.maximum(peaks, 0))))
    return scores


def describe(audio, rate):
    size, hop = round(rate * .04), round(rate * .02)
    segments = frames(audio, size, hop)
    centered = segments - segments.mean(axis=1, keepdims=True)
    energy = np.einsum("ij,ij->i", centered, centered) / size
    level = db(energy)
    noise_floor = np.quantile(level, .10)
    quiet = level <= np.quantile(level, .20)
    # If even the loudest frames are close to the floor, use the loudest quintile.
    active = level >= min(noise_floor + 8, np.quantile(level, .80))
    speech_power = np.mean(energy[active])
    noise_power = 10 ** (noise_floor / 10)

    window = signal.windows.hann(size, sym=False)
    spectrum = np.abs(fft.rfft(centered * window, axis=-1)) ** 2 / (size * (window @ window))
    frequency = fft.rfftfreq(size, 1 / rate)
    speech_spectrum = spectrum[active].mean(axis=0)
    noise_spectrum = spectrum[quiet].mean(axis=0)
    # Consecutive 500 Hz bands above both the quiet spectrum and the speech peak minus 50 dB.
    band = np.minimum((frequency / 500).astype(int), math.ceil(rate / 1000) - 1)
    speech_bands = np.bincount(band, speech_spectrum)
    noise_bands = np.bincount(band, noise_spectrum)
    audible = speech_bands > np.maximum(4 * noise_bands, max(1e-10, speech_bands.max() * 1e-5))
    sustained = np.flatnonzero(audible[1:] & audible[:-1]) + 1
    bandwidth = min(rate / 2, (sustained[-1] + 1) * 500) if len(sustained) else 0
    tilt_bins = (frequency >= 200) & (frequency <= min(8000, rate / 2))
    noise_tilt = np.polyfit(np.log2(frequency[tilt_bins]), db(noise_spectrum[tilt_bins]), 1)[0]

    # A reverberant tail can attenuate faster envelope modulations. Reading rhythm can also
    # affect this proxy. The envelope is sampled every 20 ms.
    modulation_hz, modulation = signal.periodogram(np.sqrt(energy), rate / hop, window="hann")
    slow = modulation[(modulation_hz >= .5) & (modulation_hz < 4)].sum()
    fast = modulation[(modulation_hz >= 4) & (modulation_hz <= 15)].sum()
    hum_50, hum_60 = hum_scores(audio, rate)
    values = (
        noise_floor, db(max(noise_power, speech_power - noise_power)) - noise_floor,
        bandwidth, noise_tilt, np.mean(np.abs(audio) >= 32767 / 32768), audio.mean(),
        hum_50, hum_60, db(slow) - db(fast), db(speech_power),
        # CLAC mixes 8, 16, 44.1 and 48 kHz files; the original rate is itself a device trace.
        math.log2(rate / 1000),
    )
    return dict(zip(QUALITY_NAMES, map(float, values), strict=True))


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as staging:
        stage = Path(staging.name)
    try:
        write(stage)
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(path, lambda stage: stage.write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8"
    ))


def prepare_voice(voice, *, archive, archive_lock, output):
    readings = []
    for task in TASKS:
        try:
            source = archive.getinfo(f"CLAC-Dataset/{task}/{voice}.wav")
        except KeyError:
            continue
        relative = f"{task}/{voice}.flac"
        destination = output / relative
        state_path = output / ".state" / task / f"{voice}.json"
        fingerprint = [SCHEMA, QUALITY_NAMES[-1], source.CRC, source.file_size]
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state["source"] == fingerprint and destination.stat().st_size == state["reading"]["bytes"]:
                readings.append(state)
                continue
        except (FileNotFoundError, ValueError, KeyError):
            pass

        # Match the listener's Archive locking around a complete ZIP member read.
        with archive_lock:
            wav = archive.read(source)
        audio, rate = sf.read(io.BytesIO(wav), dtype="float32", always_2d=True)
        if not len(audio):
            raise ValueError(f"{source.filename}: expected nonempty audio")
        # A few readings are 8 kHz; upsampling keeps them usable and the descriptors flag them.
        # CLAC is mono. Measure and resample at the file's actual sample rate.
        audio = audio.mean(axis=1)
        quality = describe(audio, rate)
        factor = math.gcd(rate, RATE)
        resampled = signal.resample_poly(audio, RATE // factor, rate // factor)
        atomic_write(destination, lambda stage: sf.write(
            stage, resampled, RATE, format="FLAC", subtype="PCM_16"
        ))
        reading = {
            "voice_id": voice, "passage": task, "path": relative, "frames": len(resampled),
            "original_rate_hz": rate, "duration_seconds": len(audio) / rate,
            "bytes": destination.stat().st_size,
        }
        state = {"source": fingerprint, "reading": reading, "quality": quality}
        write_json(state_path, state)
        readings.append(state)
    if not readings:
        raise ValueError(f"no CLAC readings for {voice}")
    return readings


def prepare(voices_path, archive_path, output, tar_path, workers, limit=None):
    catalog = json.loads(voices_path.read_text(encoding="utf-8"))
    voices = [voice["id"] for voice in catalog["voices"]][:limit]
    if not voices or len(set(voices)) != len(voices) or any(not re.fullmatch(r"spk\d+", v) for v in voices):
        raise ValueError("expected unique CLAC speaker IDs")

    with ZipFile(archive_path) as archive, ThreadPoolExecutor(workers) as pool:
        work = partial(prepare_voice, archive=archive, archive_lock=Lock(), output=output)
        states = [state for readings in pool.map(work, voices) for state in readings]
    readings = [state["reading"] for state in states]
    quality = {voice: {} for voice in voices}
    for state in states:
        reading = state["reading"]
        quality[reading["voice_id"]][reading["passage"]] = state["quality"]
    manifest = {
        "schema_version": SCHEMA, "sample_rate_hz": RATE, "voice_ids": voices, "readings": readings,
        "source": "CLAC (Haulcy & Glass, 2021)", "license": "CC BY-SA 4.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
    }
    write_json(output / "quality.json", {
        "schema_version": SCHEMA, "descriptors": QUALITY_NAMES, "voices": quality,
    })
    write_json(output / "manifest.json", manifest)

    if tar_path is not None:
        def pack(stage):
            with tarfile.open(stage, "w") as archive:
                for name in ("manifest.json", "quality.json", *(row["path"] for row in readings)):
                    info = archive.gettarinfo(str(output / name), arcname=name)
                    info.uid = info.gid = info.mtime = 0
                    info.uname = info.gname = ""
                    with (output / name).open("rb") as stream:
                        archive.addfile(info, stream)
        atomic_write(tar_path, pack)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/CLAC-Dataset.zip"))
    parser.add_argument("--voices", type=Path, default=Path("data/explorer/voices.json"))
    parser.add_argument("--output", type=Path, default=Path("data/readings"))
    packaging = parser.add_mutually_exclusive_group()
    packaging.add_argument("--tar", type=Path, help="default: readings.tar beside the output directory")
    packaging.add_argument("--no-tar", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="only prepare the first N voices")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    tar_path = None if args.no_tar else args.tar or args.output.with_suffix(".tar")
    manifest = prepare(args.voices, args.archive, args.output, tar_path, args.workers, args.limit)
    readings = manifest["readings"]
    print(f"{len(manifest['voice_ids'])} voices, {len(readings)} readings, "
          f"{sum(row['duration_seconds'] for row in readings):.1f} seconds, "
          f"{sum(row['bytes'] for row in readings) / 1e6:.1f} MB FLAC -> {args.output}")
    if tar_path is not None:
        print(f"{tar_path.stat().st_size / 1e6:.1f} MB tar -> {tar_path}")


if __name__ == "__main__":
    main()
