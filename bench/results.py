"""Shared result identities for resuming, merging and pairing benchmark runs."""

import json

SEED_SETS = ("pilot", "tune", "confirm", "holdout")


def listener_key(row):
    return (row.get("seed_set", "pilot"), row["family"], round(row["snr"], 12), row["rep"])


def session_budget(row):
    budget = row.get("budget")
    return 200 if budget is None else budget


def normalize_numbers(value):
    if isinstance(value, dict):
        return {key: normalize_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [normalize_numbers(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def config_key(row):
    if "strategy_config" in row:
        return json.dumps(normalize_numbers(row["strategy_config"]), sort_keys=True)
    return None


def resume_key(row):
    return (*listener_key(row), row["strategy"], session_budget(row), row["trial"], config_key(row))


def read_rows(path):
    with path.open() as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
