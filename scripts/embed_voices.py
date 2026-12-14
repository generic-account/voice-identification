"""Embed a prepared readings dataset. Model imports are lazy for offline smoke tests.

NPZ metadata describes reading rows and their windows (half-open sample intervals).
Each model has reading/window arrays shaped (rows, layers, features). WavLM layer 0
is the encoder input, layers 1–12 are transformer outputs, and -1 labels speaker heads.
"""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Callable

import numpy as np
import soundfile as sf

RATE = 16_000
MODELS = {
    "ecapa": ("speechbrain/spkrec-ecapa-voxceleb", "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"),
    "wavlm-base-plus": ("microsoft/wavlm-base-plus", "4c66d4806a428f2e922ccfa1a962776e232d487b"),
    "wavlm-base-plus-sv": ("microsoft/wavlm-base-plus-sv", "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"),
}


@dataclass(frozen=True)
class Encoder:
    layers: tuple[int, ...]
    dimensions: int
    encode: Callable[[np.ndarray], np.ndarray]


def load_encoder(name, device, cache):
    import torch

    model_id, revision = MODELS[name]
    if name == "ecapa":
        from huggingface_hub import snapshot_download
        from speechbrain.inference.classifiers import EncoderClassifier

        snapshot = snapshot_download(
            model_id, revision=revision, cache_dir=cache,
            allow_patterns=["hyperparams.yaml", "*.ckpt", "label_encoder.txt"],
        )
        model = EncoderClassifier.from_hparams(
            source=snapshot, overrides={"pretrained_path": snapshot}, run_opts={"device": device},
        )
        model.eval()

        @torch.inference_mode()
        def encode(waveforms):
            batch = torch.from_numpy(waveforms).to(device)
            return model.encode_batch(batch).float().cpu().numpy()

        return Encoder((-1,), 192, encode)

    from transformers import AutoFeatureExtractor, WavLMForXVector, WavLMModel

    features = AutoFeatureExtractor.from_pretrained(model_id, revision=revision, cache_dir=cache)
    speaker_head = name == "wavlm-base-plus-sv"
    model_class = WavLMForXVector if speaker_head else WavLMModel
    model = model_class.from_pretrained(model_id, revision=revision, cache_dir=cache).to(device).eval()

    @torch.inference_mode()
    def encode(waveforms):
        # All examples in the batch have equal lengths, so there are no padded frames to pool.
        inputs = features(list(waveforms), sampling_rate=RATE, return_attention_mask=False,
                          return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            result = model(**inputs, output_hidden_states=not speaker_head)
        if speaker_head:
            pooled = result.embeddings.float()[:, None, :]
        else:
            states = [layer.float() for layer in result.hidden_states]
            pooled = torch.stack([torch.cat(
                (layer.mean(dim=1), layer.std(dim=1, unbiased=False)), dim=1
            ) for layer in states], dim=1)
        return pooled.cpu().numpy()

    if speaker_head:
        return Encoder((-1,), model.config.xvector_output_dim, encode)
    return Encoder(tuple(range(model.config.num_hidden_layers + 1)), 2 * model.config.hidden_size, encode)


@contextmanager
def reading_files(dataset):
    if dataset.is_dir() and (dataset / "manifest.json").is_file():
        yield lambda name: (dataset / name).open("rb")
    else:
        path = dataset / "readings.tar" if dataset.is_dir() else dataset
        # An uncompressed tar supports random access. Only the requested FLAC is decoded.
        with tarfile.open(path, "r:") as archive:
            def open_member(name):
                member = archive.getmember(name)
                if not member.isfile():
                    raise ValueError(f"{name} is not a regular file in {path}")
                return archive.extractfile(member)
            yield open_member


def window_ranges(frames, size, overlap):
    if frames <= 0 or not 0 <= overlap < size:
        raise ValueError("window size must exceed overlap and audio must have samples")
    if frames <= size:
        return [(0, frames)]
    count = 1 + math.ceil((frames - size) / (size - overlap))
    starts = np.linspace(0, frames - size, count, dtype=np.int64)
    return [(int(start), int(start + size)) for start in starts]


def embed_model(open_file, readings, windows, offsets, encoder, batch_size):
    vectors = np.empty((len(windows), len(encoder.layers), encoder.dimensions), dtype=np.float32)
    pending = defaultdict(list)

    def flush(batch):
        indices, waveforms = zip(*batch)
        result = encoder.encode(np.stack(waveforms))
        if result.shape != (len(batch), *vectors.shape[1:]) or not np.isfinite(result).all():
            raise ValueError(f"encoder returned invalid output {result.shape}")
        vectors[list(indices)] = result
        batch.clear()

    for row, reading in enumerate(readings):
        with open_file(reading["path"]) as stream:
            audio, rate = sf.read(stream, dtype="float32")
        if rate != RATE or audio.ndim != 1 or len(audio) != reading["frames"]:
            raise ValueError(f"{reading['path']}: FLAC differs from manifest")
        for index in range(offsets[row], offsets[row + 1]):
            start, end = windows[index]
            clip = audio[start:end]
            # Very short recordings need enough input for the speaker head's TDNN.
            if len(clip) < RATE:
                clip = np.pad(clip, (0, RATE - len(clip)))
            batch = pending[len(clip)]
            batch.append((index, clip.copy()))
            if len(batch) == batch_size:
                flush(batch)
                del pending[len(clip)]
        # Outstanding short clips are generally unique lengths. Do not keep an unbounded queue.
        if len(pending) > 8:
            length = min(pending)
            flush(pending.pop(length))
    for batch in pending.values():
        flush(batch)

    pooled = np.stack([vectors[start:end].mean(axis=0) for start, end in zip(offsets[:-1], offsets[1:])])
    # Mean off-diagonal cosine per reading and layer, averaged equally across eligible readings.
    cosine = []
    for start, end in zip(offsets[:-1], offsets[1:]):
        count = end - start
        if count < 2:
            continue
        group = vectors[start:end]
        unit = group / np.maximum(np.linalg.norm(group, axis=2, keepdims=True), 1e-12)
        cosine.append(((unit.sum(axis=0) ** 2).sum(axis=1) - (unit ** 2).sum(axis=(0, 2))) /
                      (count * (count - 1)))
    consistency = np.mean(cosine, axis=0).tolist() if cosine else [None] * len(encoder.layers)
    return vectors, pooled, consistency


def embed(dataset, output, models, device, batch_size, seconds, overlap, cache=None, loader=load_encoder):
    started = perf_counter()
    size, overlap_samples = round(seconds * RATE), round(overlap * RATE)
    if not models or len(set(models)) != len(models) or batch_size < 1:
        raise ValueError("expected unique models and a positive batch size")
    with reading_files(dataset) as open_file:
        with open_file("manifest.json") as manifest_file:
            manifest = json.load(manifest_file)
        if manifest["schema_version"] != 1 or manifest["sample_rate_hz"] != RATE:
            raise ValueError("unsupported readings manifest")
        readings = manifest["readings"]
        voices = np.array([row["voice_id"] for row in readings])
        passages = np.array([row["passage"] for row in readings])
        if not readings or len(set(zip(voices, passages))) != len(readings):
            raise ValueError("expected unique reading keys")
        spans = [window_ranges(row["frames"], size, overlap_samples) for row in readings]
        offsets = np.r_[0, np.cumsum([len(group) for group in spans])]
        windows = np.asarray([pair for group in spans for pair in group], dtype=np.int64)
        arrays = {
            "schema_version": np.array(1), "sample_rate_hz": np.array(RATE),
            "voice_ids": voices, "passages": passages, "models": np.array(models),
            "model_ids": np.array([MODELS[name][0] for name in models]),
            "model_revisions": np.array([MODELS[name][1] for name in models]),
            "window_offsets": offsets, "window_reading": np.repeat(np.arange(len(readings)), np.diff(offsets)),
            "window_start_sample": windows[:, 0], "window_end_sample": windows[:, 1],
        }
        metrics = {"device": device, "voices": len(set(voices)), "readings": len(readings),
                   "windows": len(windows), "window_seconds": seconds, "overlap_seconds": overlap, "models": {}}
        for name in models:
            model_started = perf_counter()
            encoder = loader(name, device, cache)
            loaded = perf_counter()
            vectors, pooled, consistency = embed_model(open_file, readings, windows, offsets, encoder, batch_size)
            arrays[f"{name}_layers"] = np.asarray(encoder.layers)
            arrays[f"{name}_window"] = vectors
            arrays[f"{name}_reading"] = pooled
            metrics["models"][name] = {
                "load_seconds": loaded - model_started, "embed_seconds": perf_counter() - loaded,
                "layers": list(encoder.layers), "dimensions": encoder.dimensions,
                "within_reading_window_cosine": consistency,
            }
            print(f"{name}: {len(windows)} windows in {metrics['models'][name]['embed_seconds']:.1f}s", flush=True)
            del encoder

    output.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output, suffix=".npz", delete=False) as stream:
        staging = Path(stream.name)
    try:
        np.savez_compressed(staging, **arrays)
        staging.replace(output / "embeddings.npz")
    finally:
        staging.unlink(missing_ok=True)
    metrics["elapsed_seconds"] = perf_counter() - started
    stage = output / ".metrics.json.part"
    stage.write_text(json.dumps(metrics, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    stage.replace(output / "metrics.json")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="prepared directory or the uncompressed readings.tar")
    parser.add_argument("--dataset", default="clac-readings", help="dataset name under BURST_DATA")
    parser.add_argument("--output", type=Path, default=os.environ.get("BURST_OUT", "data/embeddings"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--window-seconds", type=float, default=10)
    parser.add_argument("--overlap-seconds", type=float, default=2)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    dataset = args.input or Path(os.environ.get("BURST_DATA", "data")) / args.dataset
    if args.device == "auto":
        import torch

        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    embed(dataset, args.output, args.models, args.device, args.batch_size,
          args.window_seconds, args.overlap_seconds, args.cache)


if __name__ == "__main__":
    main()
