"""The permanent form IDs of a source's words.

The registry data/form-identities.csv grows with every build, so its checksum on the day a source
was installed says nothing later on. What has to last is that no word of the source loses its ID.
The build may join a row with another one that gives the same word for the same village: the key of
each leads to the word of both then.
"""

import csv
from pathlib import Path

from compiled import word_ids


def assert_registered(source_csv):
    """Every entry key of an installed source CSV leads to a word with a permanent ID."""
    with Path(source_csv).open(encoding="utf-8", newline="") as stream:
        keys = {row[10] for row in csv.reader(stream)}
    assert keys and "" not in keys
    missing = sorted(keys - word_ids().keys())
    assert not missing, (len(missing), missing[:5])
