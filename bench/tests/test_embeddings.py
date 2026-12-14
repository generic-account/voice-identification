import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from scripts.analyze_embeddings import (
    analyze, canonical_correlations, choose_k, fit_cleaner, folds, identity_scores, probe, r2, split_three,
)
from scripts.embed_voices import Encoder, embed, window_ranges
from scripts.prepare_readings import QUALITY_NAMES, prepare


class ReadingsTest(unittest.TestCase):
    def test_zip_resume_tar_and_mock_cpu_embedding(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.zip"
            catalog = root / "voices.json"
            catalog.write_text(json.dumps({"voices": [{"id": "spk2"}, {"id": "spk1"}]}))
            rate = 48_000
            rng = np.random.default_rng(4)
            wav_data = io.BytesIO()
            # Alternate a quiet floor with broadband energy. The source has audible 50 Hz hum.
            samples = np.arange(2 * rate)
            audio = (.004 * rng.normal(size=len(samples)) + .012 * np.sin(2 * np.pi * 50 * samples / rate)
                     + .08 * (samples < rate) * rng.normal(size=len(samples)))
            sf.write(wav_data, audio, rate, format="WAV", subtype="PCM_16")
            with ZipFile(source, "w") as archive:
                archive.writestr("CLAC-Dataset/grandfather/spk2.wav", wav_data.getvalue())
                archive.writestr("CLAC-Dataset/rainbow/spk2.wav", wav_data.getvalue())
                archive.writestr("CLAC-Dataset/rainbow/spk1.wav", wav_data.getvalue())
                archive.writestr("CLAC-Dataset/other/spk1.wav", b"unused")

            directory, tar_path = root / "readings", root / "readings.tar"
            manifest = prepare(catalog, source, directory, tar_path, workers=2)
            self.assertEqual(manifest["voice_ids"], ["spk2", "spk1"])
            self.assertEqual(len(manifest["readings"]), 3)
            with tarfile.open(tar_path) as archive:
                self.assertEqual(archive.getnames(), [
                    "manifest.json", "quality.json", "grandfather/spk2.flac", "rainbow/spk2.flac",
                    "rainbow/spk1.flac",
                ])
            quality = json.loads((directory / "quality.json").read_text())["voices"]["spk1"]["rainbow"]
            self.assertEqual(tuple(quality), QUALITY_NAMES)
            self.assertTrue(np.isfinite(list(quality.values())).all())
            self.assertGreater(quality["snr_db"], 10)
            self.assertGreater(quality["hum_50_db"], quality["hum_60_db"] + 2)
            original_tar = tar_path.read_bytes()
            with patch("scripts.prepare_readings.describe", side_effect=AssertionError("should resume")):
                prepare(catalog, source, directory, tar_path, workers=2)
            self.assertEqual(tar_path.read_bytes(), original_tar)

            def mocked_loader(name, device, cache):
                self.assertEqual((name, device, cache), ("ecapa", "cpu", None))

                def encode(batch):
                    self.assertEqual(batch.shape[1], 16_000)
                    return np.stack([batch.mean(axis=1), batch.std(axis=1)], axis=1)[:, None, :]

                return Encoder((-1,), 2, encode)

            metrics = embed(tar_path, root / "embeddings", ["ecapa"], "cpu", 2, 1, .25, loader=mocked_loader)
            self.assertEqual(metrics["windows"], 9)
            with np.load(root / "embeddings/embeddings.npz", allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["voice_ids"], ["spk2", "spk2", "spk1"])
                np.testing.assert_array_equal(saved["passages"], ["grandfather", "rainbow", "rainbow"])
                np.testing.assert_array_equal(saved["window_offsets"], [0, 3, 6, 9])
                np.testing.assert_array_equal(saved["window_start_sample"][:3], [0, 8000, 16000])
                self.assertEqual(saved["ecapa_window"].shape, (9, 1, 2))
                np.testing.assert_allclose(saved["ecapa_reading"], saved["ecapa_window"].reshape(3, 3, 1, 2).mean(1))
            self.assertEqual(window_ranges(100, 160, 40), [(0, 100)])


class EmbeddingAnalysisTest(unittest.TestCase):
    def test_tuned_probe_shrinks_high_dimensional_noise_to_the_mean(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(650, 768))
        y = rng.normal(size=(650, 3))
        totals = np.zeros((2, y.shape[1]))
        for test in folds(len(x), 5, seed=71):
            train = np.setdiff1d(np.arange(len(x)), test)
            totals += probe(x[train], y[train], x[test], y[test])
        self.assertTrue(np.all(np.abs(r2(totals)) < .035), r2(totals))

    def test_planted_recording_conditions_generalize_and_fall_after_cleaning(self):
        rng = np.random.default_rng(5)
        quality = rng.normal(size=(300, 2))
        voice = rng.normal(size=(300, 32))
        embedding = voice + 6 * quality @ rng.normal(size=(2, 32))
        totals = np.zeros((3, 2, 2))
        for clean, fit, test in split_three(len(voice), 5, seed=71):
            self.assertFalse(set(clean) & set(fit))
            self.assertFalse(set(clean) & set(test))
            self.assertFalse(set(fit) & set(test))
            cleaner = fit_cleaner(embedding[clean], quality[clean])
            k = choose_k(embedding[clean], quality[clean], seed=12)
            self.assertEqual(k, 2)
            for total, method in zip(totals, ("original", "residual", "nap")):
                train = cleaner.apply(embedding[fit], quality[fit], method, k)
                heldout = cleaner.apply(embedding[test], quality[test], method, k)
                total += probe(train, quality[fit], heldout, quality[test])
        self.assertTrue(np.all(r2(totals[0]) > .95))
        self.assertTrue(np.all(r2(totals[1]) < .15))
        self.assertTrue(np.all(r2(totals[2]) < .15))

    def test_identity_retrieval_in_both_directions(self):
        voice = np.eye(4)
        np.testing.assert_allclose(identity_scores(voice, voice * 3), 1)
        scores = identity_scores(voice, np.ones_like(voice))
        self.assertTrue(np.allclose(scores[:, 0], .25))
        self.assertTrue(np.allclose(scores[:, 1], (1 + 1 / 2 + 1 / 3 + 1 / 4) / 4))
        self.assertLess(identity_scores(voice, voice[[1, 0, 2, 3]])[:, 0].mean(), 1)

    def test_cca_recovers_planted_shared_subspace(self):
        rng = np.random.default_rng(2)
        shared = rng.normal(size=(350, 3))
        x = np.column_stack([shared, rng.normal(size=(350, 5))]) @ rng.normal(size=(8, 8))
        y = np.column_stack([shared, rng.normal(size=(350, 3))]) @ rng.normal(size=(6, 6))
        cca = canonical_correlations(x, y)
        np.testing.assert_allclose(cca[:3], 1, atol=1e-12)
        self.assertLess(cca[3], .3)
        np.testing.assert_allclose(canonical_correlations(x, np.column_stack([x[:, 0], x[:, 0]])), [1])

    def test_analysis_output_order_and_aggregate_report(self):
        rng = np.random.default_rng(3)
        n = 40
        ids = [f"spk{i:02d}" for i in reversed(range(n))]
        # Feed the embedding rows in the opposite order to the explorer.
        readings = [(voice, passage) for voice in reversed(ids)
                    for passage in ("grandfather", "rainbow") if voice != ids[0] or passage == "rainbow"]
        axes = [{"group": "PCA", "label": "PC1"}, {"group": "Measurements", "label": "Loudness, mean"},
                {"group": "Measurements", "label": "Pitch"}]
        catalog = {"axes": axes, "voices": [
            {"id": voice, "values": {"rainbow": rng.normal(size=3).tolist()}} for voice in ids
        ]}
        quality = {voice: {} for voice in ids}
        for voice, passage in readings:
            quality[voice][passage] = {"level": float(rng.normal())}
        stem = "ecapa"
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "voices.json").write_text(json.dumps(catalog))
            (root / "quality.json").write_text(json.dumps({
                "schema_version": 1, "descriptors": ["level"], "voices": quality,
            }))
            reading_ids, passages = map(np.asarray, zip(*readings))
            np.savez(root / "embeddings.npz", schema_version=1, models=[stem], voice_ids=reading_ids,
                     passages=passages, ecapa_layers=[-1], ecapa_reading=rng.normal(size=(len(readings), 1, 25)))
            report = root / "report.md"
            analyze(root / "embeddings.npz", root / "quality.json", root / "voices.json", root, report)
            with np.load(root / f"{stem}-cleaned.npz", allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["voice_ids"], ids)
                self.assertEqual(saved["embeddings"].shape, (n, 20))
                np.testing.assert_allclose(saved["embeddings"].mean(axis=0), 0, atol=1e-7)
                np.testing.assert_allclose(saved["embeddings"].std(axis=0), 1, atol=1e-7)
                self.assertEqual(saved["nap"].shape, (n, 20))
            document = report.read_text()
            self.assertIn("offline analysis", document)
            self.assertIn("39 paired voices", document)
            self.assertIn("Loudness, mean † from embedding", document)
            self.assertIn("kNN-10 overlap", document)
            self.assertFalse(any(voice in document for voice in ids))


if __name__ == "__main__":
    unittest.main()
