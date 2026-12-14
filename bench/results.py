"""Shared result identities for resuming, merging and pairing benchmark runs."""

import json

SEED_SETS = ("pilot", "tune", "confirm")


def listener_key(row):
    return (row.get("seed_set", "pilot"), row["family"], round(row["snr"], 12), row["rep"])


def resume_key(row):
    config = row.get("strategy_config")
    return (*listener_key(row), row["strategy"], row.get("budget"), row["trial"],
            json.dumps(config, sort_keys=True))


def read_rows(path):
    with path.open() as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
