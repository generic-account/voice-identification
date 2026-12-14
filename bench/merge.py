"""Merge the result files from a burst collection, keeping each checkpoint once."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from .results import read_rows, resume_key


def merge(directory, output, *, allow_partial=False):
    by_task = {path.parents[1].name: path for path in directory.glob("tasks/*/out/results.jsonl")
               if path.is_file()}
    manifest = directory / "results.jsonl"
    if output.resolve() in {manifest.resolve(), *(path.resolve() for path in by_task.values())}:
        raise ValueError("output would replace the Burst manifest or a task's results")
    if manifest.is_file():
        tasks = {row["task"]: row for row in read_rows(manifest)}
        missing = tasks.keys() - by_task.keys()
        failed = [f"{task} (exit {row['exit_code']})" for task, row in sorted(tasks.items())
                  if row.get("exit_code")]
        unlisted = by_task.keys() - tasks.keys()
        problems = []
        if missing:
            problems.append(f"missing results.jsonl for tasks {', '.join(sorted(missing))}")
        if failed:
            problems.append(f"failed tasks {', '.join(failed)}")
        if unlisted:
            problems.append(f"outputs absent from the manifest for tasks {', '.join(sorted(unlisted))}")
        if problems:
            message = "WARNING: incomplete Burst collection: " + "; ".join(problems)
            if not allow_partial:
                raise ValueError(message + ". Use --allow-partial to merge available manifest outputs.")
            print(message, file=sys.stderr)
        by_task = {task: by_task[task] for task in tasks.keys() & by_task.keys()}
    files = [path for _, path in sorted(by_task.items())]
    if not files:
        raise ValueError(f"no tasks/*/out/results.jsonl under {directory}")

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
    parser.add_argument("--allow-partial", action="store_true",
                        help="merge available task results even when the collection is incomplete")
    args = parser.parse_args(argv)
    try:
        files, rows = merge(args.directory, args.out, allow_partial=args.allow_partial)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Merged {files} task files into {rows} unique checkpoint rows")


if __name__ == "__main__":
    main()
