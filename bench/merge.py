"""Merge the result files from a burst collection, keeping each checkpoint once."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .results import read_rows, resume_key


def merge(directory, output):
    files = sorted(directory.glob("tasks/*/out/results.jsonl"))
    if not files:
        raise ValueError(f"no tasks/*/out/results.jsonl under {directory}")
    if any(path.resolve() == output.resolve() for path in files):
        raise ValueError("output would replace a task's results")

    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as merged:
        temporary = Path(merged.name)
        try:
            for path in files:
                for row in read_rows(path):
                    key = resume_key(row)
                    if key not in seen:
                        merged.write(json.dumps(row) + "\n")
                        seen.add(key)
            merged.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    return len(files), len(seen)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        files, rows = merge(args.directory, args.out)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Merged {files} task files into {rows} unique checkpoint rows")


if __name__ == "__main__":
    main()
