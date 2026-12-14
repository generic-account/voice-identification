"""voices-emb.json adds embedding axes without changing the pool the models see."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from bench.voices import load_pool
from scripts.add_embedding_axes import add_embedding_axes

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
BASE = FIXTURES / "explorer-small.json"
WITH_EMBEDDINGS = FIXTURES / "explorer-small-emb.json"


def fixture_embeddings(ids):
    rng = np.random.default_rng(11)
    order = list(reversed(ids))  # rows need not follow voices.json order
    return [
        ("ecapa", "ECAPA", "Voice embedding (ECAPA)", "residual", order, rng.normal(size=(len(ids), 4))),
        ("wavlm-sv", "WavLM speaker", "Voice embedding (WavLM speaker)", "residual", order,
         rng.normal(size=(len(ids), 3))),
    ]


def build_fixture():
    data = json.loads(BASE.read_text())
    return add_embedding_axes(data, fixture_embeddings([voice["id"] for voice in data["voices"]]))


def assert_same_pool(test, first, second):
    test.assertEqual(first.ids, second.ids)
    test.assertEqual(first.raw_names, second.raw_names)
    for field in ("pcs", "raw", "residual"):
        np.testing.assert_array_equal(getattr(first, field), getattr(second, field), err_msg=field)


class EmbeddingAxesTests(unittest.TestCase):
    def test_fixture_is_current(self):
        # The node tests read the committed fixture; it must match what the script writes.
        self.assertEqual(json.loads(WITH_EMBEDDINGS.read_text()), build_fixture())

    def test_pool_and_everything_else_unchanged(self):
        base = json.loads(BASE.read_text())
        extended = build_fixture()
        self.assertEqual(base, json.loads(BASE.read_text()), "the input is not modified")
        self.assertEqual(extended["axes"][:len(base["axes"])], base["axes"])
        self.assertEqual({k: v for k, v in extended.items() if k not in ("axes", "voices")},
                         {k: v for k, v in base.items() if k not in ("axes", "voices")})
        added = extended["axes"][len(base["axes"]):]
        self.assertEqual([axis["id"] for axis in added],
                         [f"emb:ecapa:{i}" for i in range(1, 5)] + [f"emb:wavlm-sv:{i}" for i in range(1, 4)])
        embeddings = {key: dict(zip(ids, matrix)) for key, _, _, _, ids, matrix
                      in fixture_embeddings([voice["id"] for voice in base["voices"]])}
        for before, after in zip(base["voices"], extended["voices"], strict=True):
            self.assertEqual({k: v for k, v in before.items() if k != "values"},
                             {k: v for k, v in after.items() if k != "values"})
            self.assertEqual(before["values"].keys(), after["values"].keys())
            expected = np.concatenate([embeddings["ecapa"][before["id"]], embeddings["wavlm-sv"][before["id"]]])
            for passage, row in before["values"].items():
                self.assertEqual(after["values"][passage][:len(row)], row)
                np.testing.assert_allclose(after["values"][passage][len(row):], expected, rtol=1e-3)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "voices-emb.json"
            path.write_text(json.dumps(extended))
            pool = load_pool(BASE)
            self.assertNotIn("spk5", pool.ids)  # a missing measurement still drops the voice
            self.assertEqual(len(pool.ids), 7)
            assert_same_pool(self, pool, load_pool(path))

    def test_every_voice_needs_an_embedding(self):
        data = json.loads(BASE.read_text())
        embeddings = fixture_embeddings([voice["id"] for voice in data["voices"]][1:])
        with self.assertRaisesRegex(ValueError, "no embedding for 1 voices"):
            add_embedding_axes(data, embeddings)

    @unittest.skipUnless(os.environ.get("BENCH_VOICES") and os.environ.get("BENCH_VOICES_EMB"),
                         "set BENCH_VOICES and BENCH_VOICES_EMB to compare the real files")
    def test_real_files_give_the_same_pool(self):
        assert_same_pool(self, load_pool(os.environ["BENCH_VOICES"]), load_pool(os.environ["BENCH_VOICES_EMB"]))


if __name__ == "__main__":
    unittest.main()
