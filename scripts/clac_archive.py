"""Inspect or selectively extract CLAC from a local or HTTP ZIP."""
import argparse
from collections import Counter
from contextlib import closing
import io
from pathlib import Path
import re
import shutil
from urllib.request import Request, urlopen
from zipfile import ZipFile

URL = "https://data.csail.mit.edu/placesaudio/CLAC-Dataset.zip"
ROOT = "CLAC-Dataset/"
TASKS = {"grandfather", "rainbow", "cookie_theft"}
SPEAKER_FILE = re.compile(r"(spk\d+)(?:\.wav|_transcript\.txt)")


class RangeFile(io.RawIOBase):
    """Seekable reader for an immutable server file with HTTP range support."""

    def __init__(self, url):
        self.url = url
        self.position = 0
        with urlopen(Request(url, method="HEAD"), timeout=30) as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers.get("ETag")

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = (0, self.position, self.size)[whence] + offset
        if position < 0:
            raise OSError("negative seek")
        self.position = position
        return position

    def read(self, size=-1):
        remaining = max(0, self.size - self.position)
        size = remaining if size < 0 else min(size, remaining)
        if not size:
            return b""
        end = self.position + size - 1
        headers = {"Range": f"bytes={self.position}-{end}"}
        if self.etag:
            headers["If-Range"] = self.etag
        with urlopen(Request(self.url, headers=headers), timeout=60) as response:
            expected = f"bytes {self.position}-{end}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise OSError(f"Server did not return expected range: {expected}")
            data = response.read()
        if len(data) != size:
            raise OSError("Incomplete ZIP range")
        self.position += size
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default="data/CLAC-Dataset.zip")
    parser.add_argument("--remote", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("data/clac"))
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--speaker", action="append", default=[])
    args = parser.parse_args()
    if args.remote and args.extract and not args.speaker:
        parser.error("select speakers when extracting from the remote ZIP")

    with closing(RangeFile(URL) if args.remote else open(args.archive, "rb")) as source:
        with ZipFile(source) as archive:
            counts = Counter()
            for info in archive.infolist():
                if not info.filename.startswith(ROOT):
                    continue
                relative = info.filename.removeprefix(ROOT)
                path = Path(relative)
                chosen = relative in {"metadata.xlsx", "README.txt"}
                if len(path.parts) == 2 and path.parts[0] in TASKS:
                    match = SPEAKER_FILE.fullmatch(path.name)
                    if match:
                        if path.suffix == ".wav":
                            counts[path.parts[0]] += 1
                        chosen = not args.speaker or match[1] in args.speaker
                if args.extract and chosen:
                    destination = args.output / path
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    temporary = destination.with_suffix(destination.suffix + ".part")
                    with archive.open(info) as member, temporary.open("wb") as output:
                        shutil.copyfileobj(member, output)
                    temporary.replace(destination)
            print(dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
