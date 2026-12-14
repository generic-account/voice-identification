import io
import json
from pathlib import Path
import struct
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave
from zipfile import ZipFile

import numpy as np
import soundfile

from scripts import build_static, serve_listener


def wav_bytes(frames, rate=48000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(frames)
    return buffer.getvalue()


class StaticBuildTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.data = root / "inputs"
        self.output = root / "site"
        self.bundle = root / "site.tar.gz"
        self.prepared = self.data / "prepared"
        prepared_clip = self.prepared / "clips" / "spk1" / "grandfather" / "first sample.wav"
        prepared_clip.parent.mkdir(parents=True)
        self.frames = struct.pack("<24000h", *range(24000))
        self.prepared_frames = self.frames[:3200]
        prepared_clip.write_bytes(wav_bytes(self.prepared_frames, rate=16000))
        (self.prepared / "readings.jsonl").write_text(json.dumps({
            "speaker": "spk1", "task": "grandfather", "source": "grandfather/spk1.wav",
            "model": "test", "prompt_sha256": "prompt", "gender": "female",
            "worker_country": "United States (US)",
            "sentences": [{"sentence": 1, "status": "candidate", "clip": prepared_clip.name,
                           "text": "First sentence.", "start": 0.1, "end": 0.2}],
        }))
        (self.prepared / "voice-features.json").write_text(json.dumps({
            "schema_version": 1, "voices": {"clac:spk1": {"test": 1}},
        }))

        self.study = self.data / "explorer" / "clips.json"
        self.study.parent.mkdir()
        self.explorer = self.study.with_name("voices.json")
        self.explorer.write_text('{"schema_version":1,"voices":[]}\n')
        clips = []
        for speaker in ("spk1", "spk2"):
            for sentence, start, end in ((1, 0.01361, 0.19999), (2, 0.20731, 0.501)):
                clips.append({
                    "id": f"clac:{int(speaker[-1]) * 10 + sentence:024x}", "voice": f"clac:{speaker}",
                    "task": "grandfather", "script": "prompt", "sentence": sentence,
                    "text": "Sentence.", "gender": "female", "duration": round(end - start, 3),
                    "url": f"audio/grandfather/{speaker}.wav?start={start}&end={end}",
                })
        self.study.write_text(json.dumps({"schema_version": 1, "clips": clips}))
        self.zip_path = self.data / "CLAC-Dataset.zip"
        with ZipFile(self.zip_path, "w") as archive:
            for speaker in ("spk1", "spk2"):
                archive.writestr(f"CLAC-Dataset/grandfather/{speaker}.wav", wav_bytes(self.frames))

    def test_bundle_preserves_server_catalog_and_resumes(self):
        self.output.mkdir()
        build_static.build(self.data, self.output, self.bundle, workers=2)
        static = json.loads((self.output / "catalog.json").read_bytes())
        self.assertIs(static.pop("static"), True)
        server = serve_listener.catalog(self.prepared, self.study)
        self.assertEqual(len(static["clips"]), 4)
        manifest = json.loads((self.output / "manifest.json").read_bytes())
        for static_clip, server_clip in zip(static["clips"], server["clips"], strict=True):
            url = static_clip.pop("url")
            with soundfile.SoundFile(self.output / url) as audio:
                rate = 16000 if server_clip["url"].startswith("clips/") else 48000
                self.assertEqual((audio.format, audio.channels, audio.samplerate), ("MP3", 1, rate))
                self.assertAlmostEqual(audio.frames / rate, server_clip["duration"], delta=0.002)
            self.assertEqual(manifest["files"][url], build_static.describe_file(self.output / url))
            static_clip["url"] = server_clip["url"]
        self.assertEqual(static, server)
        self.assertTrue(server["clips"][0]["url"].startswith("clips/"))
        self.assertEqual((self.output / "explorer.json").read_bytes(), self.explorer.read_bytes())
        with tarfile.open(self.bundle) as tar:
            self.assertEqual(set(tar.getnames()), {
                *manifest["files"], "manifest.json",
                *(p.relative_to(serve_listener.WEB).as_posix()
                  for p in serve_listener.WEB.rglob("*") if p.is_file()),
            })

        original = {p: p.stat().st_mtime_ns for p in (self.output / "audio").glob("*.mp3")}
        missing = next(iter(original))
        missing.rename(missing.with_suffix(".mp3.part"))
        # An alternative explorer file, such as voices-emb.json, is published as explorer.json.
        alternative = self.explorer.with_name("voices-emb.json")
        alternative.write_text('{"schema_version":1,"axes":[],"voices":[]}\n')
        build_static.build(self.data, self.output, self.bundle, workers=2, explorer=alternative)
        self.assertEqual((self.output / "explorer.json").read_bytes(), alternative.read_bytes())
        self.assertTrue(missing.is_file())
        self.assertFalse(missing.with_suffix(".mp3.part").exists())
        for path, modified in original.items():
            if path != missing:
                self.assertEqual(path.stat().st_mtime_ns, modified)

    def test_encoder_receives_archive_clip_sample_ranges(self):
        server = serve_listener.catalog(self.prepared, self.study)
        _, jobs = build_static.static_catalog(server, self.prepared, self.output)
        source = "CLAC-Dataset/grandfather/spk2.wav"
        self.assertEqual(len(jobs[source]), 2)
        server_archive = serve_listener.Archive(self.zip_path)
        with ZipFile(self.zip_path) as archive, patch.object(archive, "read", wraps=archive.read) as read:
            with patch.object(build_static, "archive", archive), patch.object(build_static, "encode_mp3") as encode:
                build_static.encode_recording((source, jobs[source]))
                read.assert_called_once_with(source)
                self.assertEqual(encode.call_count, 2)
                for job, call in zip(jobs[source], encode.call_args_list, strict=True):
                    path, start, end = job
                    wav = server_archive.clip("grandfather", "spk2", start, end)
                    with wave.open(io.BytesIO(wav)) as expected:
                        call_path, pcm, rate = call.args
                        self.assertEqual((call_path, rate), (path, expected.getframerate()))
                        source_pcm = expected.readframes(expected.getnframes())
                        self.assertEqual(source_pcm, self.frames[2 * round(start * rate):2 * round(end * rate)])
                        # The encoder gets the same sample range, loudness-normalized.
                        np.testing.assert_array_equal(pcm, build_static.normalize_frames(source_pcm, rate)[0])
            server_archive.archive.close()

        prepared_source = next(path for path in jobs if isinstance(path, Path))
        with patch.object(build_static, "encode_mp3") as encode:
            build_static.encode_recording((prepared_source, jobs[prepared_source]))
            encode.assert_called_once()
            path, samples, rate = encode.call_args.args
            self.assertEqual((path, rate), (jobs[prepared_source][0][0], 16000))
            np.testing.assert_array_equal(samples, build_static.normalize_frames(self.prepared_frames, 16000)[0])

    def test_clips_are_normalized_to_one_loudness(self):
        rng = np.random.default_rng(1)
        rate = 48000
        for level in (0.01, 0.05, 0.3):
            noise = level * rng.standard_normal(rate * 2) * np.repeat(rng.random(20) > .3, rate // 10)
            pcm = (np.clip(noise, -1, 1) * 32767).astype("<i2").tobytes()
            samples, _ = build_static.normalize_frames(pcm, rate)
            self.assertAlmostEqual(build_static.loudness_lufs(samples / 32768, rate),
                                   build_static.LOUDNESS["target_lufs"], delta=0.1)
        # A loud full-scale burst in a quiet clip is held under the peak ceiling instead.
        spiky = np.zeros(rate * 2)
        spiky[1000] = 0.9
        spiky += 0.001 * rng.standard_normal(rate * 2)
        samples, _ = build_static.normalize_frames((spiky * 32767).astype("<i2").tobytes(), rate)
        self.assertLessEqual(20 * np.log10(np.abs(samples).max() / 32768),
                             build_static.LOUDNESS["peak_ceiling_dbfs"] + 0.01)
