"""Serve the listener and its prepared CLAC clips on localhost."""
import argparse
from collections import defaultdict
from functools import partial
from hashlib import sha256
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import re
from threading import Lock
from urllib.parse import parse_qs, quote, unquote, urlsplit
import wave
from zipfile import ZipFile

WEB = Path(__file__).resolve().parents[1] / "web"
# Any page file directly under web/ is served; nothing else in the repository is.
ASSET_SUFFIXES = {".html", ".css", ".mjs"}


def is_asset(path):
    relative = path.removeprefix("/")
    if not relative or "/" in relative or relative.startswith("."):
        return False
    file = WEB / relative
    return file.suffix in ASSET_SUFFIXES and file.is_file()


def catalog(prepared):
    manifest = prepared / "readings.jsonl"
    clips_root = prepared / "clips"
    clips = {}
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("gender") != "female" or row.get("worker_country") != "United States (US)":
                continue
            for sentence in row.get("sentences", []):
                if sentence["status"] != "candidate" or "clip" not in sentence:
                    continue
                # The manifest may have been written using a different working directory.
                filename = Path(sentence["clip"]).name
                relative = Path(row["speaker"]) / row["task"] / filename
                path = (clips_root / relative).resolve()
                if not path.is_relative_to(clips_root.resolve()) or not path.is_file():
                    continue
                identity = [row["source"], row["model"], row["prompt_sha256"],
                            sentence["sentence"],
                            sentence["start"], sentence["end"]]
                clip_id = "clac:" + sha256(json.dumps(identity).encode()).hexdigest()[:24]
                clips[clip_id] = {
                    "id": clip_id, "voice": f"clac:{row['speaker']}",
                    "task": row["task"], "sentence": sentence["sentence"], "gender": row["gender"],
                    "script": row["prompt_sha256"], "text": sentence["text"],
                    "duration": round(sentence["end"] - sentence["start"], 3),
                    "url": "clips/" + quote(relative.as_posix()),
                }
    groups = defaultdict(set)
    for clip in clips.values():
        groups[(clip["task"], clip["script"], clip["sentence"])].add(clip["voice"])
    available = [
        clip for clip in clips.values()
        if len(groups[(clip["task"], clip["script"], clip["sentence"])]) > 1
    ]
    feature_path = prepared / "voice-features.json"
    features = {}
    if feature_path.is_file():
        measured = json.loads(feature_path.read_text(encoding="utf-8"))
        if measured["schema_version"] == 1:
            voices = {clip["voice"] for clip in available}
            features = {voice: values for voice, values in measured["voices"].items() if voice in voices}
    return {"schema_version": 1, "source": "CLAC", "clips": available, "features": features}


AUDIO = re.compile(r"/audio/(grandfather|rainbow)/(spk\d+)\.wav")
MAX_CLIP_SECONDS = 120


class Archive:
    """One shared handle on the CLAC ZIP; recordings are sliced from it on request."""

    def __init__(self, path):
        self.path = path
        self.archive = None
        self.lock = Lock()

    def clip(self, task, speaker, start, end):
        with self.lock:
            if self.archive is None:
                self.archive = ZipFile(self.path)
            data = self.archive.read(f"CLAC-Dataset/{task}/{speaker}.wav")
        with wave.open(BytesIO(data)) as source:
            rate = source.getframerate()
            first = max(0, round(start * rate))
            last = min(source.getnframes(), round(end * rate)) if end is not None else source.getnframes()
            if last <= first:
                raise ValueError("empty clip")
            source.setpos(first)
            frames = source.readframes(last - first)
            output = BytesIO()
            with wave.open(output, "wb") as clip:
                clip.setparams(source.getparams())
                clip.writeframes(frames)
        return output.getvalue()


class ListenerHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, prepared, explorer, archive, **kwargs):
        self.prepared = prepared
        self.explorer = explorer
        self.archive = archive
        super().__init__(*args, directory=WEB, **kwargs)

    def send_bytes(self, data, content_type, cache="no-store"):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        return BytesIO(data)

    def send_head(self):
        url = urlsplit(self.path)
        path = unquote(url.path)
        if path == "/catalog.json":
            try:
                data = json.dumps(catalog(self.prepared)).encode()
            except (OSError, ValueError, KeyError) as error:
                self.log_error("Cannot read catalog: %s", error)
                self.send_error(500, "Could not read the prepared catalog")
                return None
            return self.send_bytes(data, "application/json")
        if path == "/explorer.json" and self.explorer.is_file():
            return self.send_bytes(self.explorer.read_bytes(), "application/json")
        if match := AUDIO.fullmatch(path):
            query = parse_qs(url.query)
            try:
                start = float(query.get("start", ["0"])[0])
                end = float(query["end"][0]) if "end" in query else None
                if start < 0 or (end is not None and not 0 < end - start <= MAX_CLIP_SECONDS):
                    raise ValueError("bad clip range")
                data = self.archive.clip(*match.groups(), start, end)
            except KeyError:
                self.send_error(404)
                return None
            except (ValueError, OSError, wave.Error) as error:
                self.log_error("Cannot cut clip: %s", error)
                self.send_error(400, "Invalid clip request")
                return None
            return self.send_bytes(data, "audio/wav", cache="max-age=86400")
        if path == "/" or is_asset(path):
            return super().send_head()
        if path.startswith("/clips/"):
            root = (self.prepared / "clips").resolve()
            clip = (root / path.removeprefix("/clips/")).resolve()
            if clip.is_relative_to(root) and clip.suffix == ".wav" and clip.is_file():
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(clip.stat().st_size))
                self.end_headers()
                return clip.open("rb")
        self.send_error(404)
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--explorer", type=Path, default=Path("data/explorer/voices.json"))
    parser.add_argument("--archive", type=Path, default=Path("data/CLAC-Dataset.zip"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    handler = partial(ListenerHandler, prepared=args.prepared.resolve(),
                      explorer=args.explorer.resolve(), archive=Archive(args.archive.resolve()))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
