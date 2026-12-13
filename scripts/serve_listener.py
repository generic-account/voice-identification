"""Serve the listener and its prepared CLAC clips on localhost."""
import argparse
from collections import defaultdict
from functools import partial
from hashlib import sha256
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

WEB = Path(__file__).resolve().parents[1] / "web"
ASSETS = {
    "index.html", "style.css", "listener.mjs", "pairs.mjs", "preferences.mjs",
    "pair-client.mjs", "pair-worker.mjs", "wasm/listener_core.js",
    "wasm/listener_core_bg.wasm",
}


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


class ListenerHandler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm"}

    def __init__(self, *args, prepared, **kwargs):
        self.prepared = prepared
        super().__init__(*args, directory=WEB, **kwargs)

    def send_head(self):
        path = unquote(urlsplit(self.path).path)
        if path == "/catalog.json":
            try:
                data = json.dumps(catalog(self.prepared)).encode()
            except (OSError, ValueError, KeyError) as error:
                self.log_error("Cannot read catalog: %s", error)
                self.send_error(500, "Could not read the prepared catalog")
                return None
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return BytesIO(data)
        if path == "/" or path.removeprefix("/") in ASSETS:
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
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    handler = partial(ListenerHandler, prepared=args.prepared.resolve())
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
