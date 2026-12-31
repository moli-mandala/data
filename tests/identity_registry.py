"""The permanent form IDs of a source's words.

The registry data/form-identities.csv grows with every build, so its checksum on the day a source
was installed says nothing later on. What has to last is that no word of the source loses its ID.
"""

import csv
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def _registered():
    with (DATA / "data/form-identities.csv").open(encoding="utf-8", newline="") as stream:
        return frozenset(row["Source_Key"] for row in csv.DictReader(stream) if row["Status"] == "active")


def assert_registered(source_csv):
    """Every entry key of an installed source CSV has an active permanent ID."""
    with Path(source_csv).open(encoding="utf-8", newline="") as stream:
        keys = {row[10] for row in csv.reader(stream)}
    assert keys and "" not in keys
    missing = sorted(keys - _registered())
    assert not missing, (len(missing), missing[:5])
