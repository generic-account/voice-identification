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
from datetime import datetime, timezone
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


def catalog(prepared, study_clips):
    """Listening clips: prepared files on disk, plus study sentences cut from the ZIP.

    A prepared clip wins over a study clip for the same voice and sentence, so
    votes recorded against prepared clip IDs keep pointing at the same audio.
    """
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
    if study_clips.is_file():
        study = json.loads(study_clips.read_text(encoding="utf-8"))
        if study["schema_version"] == 1:
            prepared_keys = {(clip["voice"], clip["task"], clip["sentence"]) for clip in clips.values()}
            for clip in study["clips"]:
                if (clip["voice"], clip["task"], clip["sentence"]) not in prepared_keys:
                    clips[clip["id"]] = clip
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


def read_clip_frames(source, start, end):
    rate = source.getframerate()
    first = max(0, round(start * rate))
    last = min(source.getnframes(), round(end * rate)) if end is not None else source.getnframes()
    if last <= first:
        raise ValueError("empty clip")
    source.setpos(first)
    return source.readframes(last - first)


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
            frames = read_clip_frames(source, start, end)
            output = BytesIO()
            with wave.open(output, "wb") as clip:
                clip.setparams(source.getparams())
                clip.writeframes(frames)
        return output.getvalue()


MAX_SESSION_BYTES = 5_000_000


class SessionStore:
    """Local backup of the browser session, written after every change.

    A session with fewer votes than the saved one never silently replaces it:
    the saved copy is archived first, with a timestamp.
    """

    def __init__(self, folder):
        self.path = folder / "session.json"
        self.lock = Lock()

    def read(self):
        return self.path.read_bytes() if self.path.is_file() else None

    def write(self, session):
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.is_file():
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                if len(session["votes"]) < len(saved.get("votes", [])):
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                    self.path.replace(self.path.with_name(f"session-{stamp}.json"))
            staging = self.path.with_suffix(".json.part")
            staging.write_text(json.dumps(session), encoding="utf-8")
            staging.replace(self.path)


def valid_session(session):
    return (isinstance(session, dict) and session.get("schema_version") == 1
            and isinstance(session.get("seed"), str) and isinstance(session.get("votes"), list))


class ListenerHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, prepared, explorer, study_clips, archive, sessions, **kwargs):
        self.sessions = sessions
        self.prepared = prepared
        self.study_clips = study_clips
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

    def do_POST(self):
        if unquote(urlsplit(self.path).path) != "/session":
            self.send_error(404)
            return
        # Only this page may save: JSON bodies need a CORS preflight, which this server never grants,
        # and a browser's Origin header must name this server.
        origin = self.headers.get("Origin")
        if (self.headers.get_content_type() != "application/json"
                or (origin and origin != f"http://{self.headers.get('Host')}")):
            self.send_error(403)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_SESSION_BYTES:
                raise ValueError("bad length")
            session = json.loads(self.rfile.read(length))
            if not valid_session(session):
                raise ValueError("not a listener session")
            self.sessions.write(session)
        except (ValueError, OSError) as error:
            self.log_error("Cannot save session: %s", error)
            self.send_error(400, "Invalid session")
            return
        self.send_response(204)
        self.end_headers()

    def send_head(self):
        url = urlsplit(self.path)
        path = unquote(url.path)
        if path == "/session":
            data = self.sessions.read()
            if data is None:  # no backup yet: not an error
                self.send_response(204)
                self.end_headers()
                return None
            return self.send_bytes(data, "application/json")
        if path == "/catalog.json":
            try:
                data = json.dumps(catalog(self.prepared, self.study_clips)).encode()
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
    parser.add_argument("--study-clips", type=Path, default=Path("data/explorer/clips.json"))
    parser.add_argument("--archive", type=Path, default=Path("data/CLAC-Dataset.zip"))
    parser.add_argument("--sessions", type=Path, default=Path("data/sessions"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    handler = partial(ListenerHandler, prepared=args.prepared.resolve(),
                      explorer=args.explorer.resolve(), study_clips=args.study_clips.resolve(),
                      archive=Archive(args.archive.resolve()),
                      sessions=SessionStore(args.sessions.resolve()))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
