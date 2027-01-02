"""Origins that Claude worked out name the version that did it, after the published works they rest on."""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = re.compile(r"claude-(?:[a-z]+(?:-\d+)+|unknown)")


def test_claude_stands_last_and_is_a_known_source():
    known = set(re.findall(r"^@\w+\{(claude-[^,\s]+),", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.M))
    named = 0
    for path in sorted((ROOT / "data/other/forms/etymologies").glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                keys = [part.split("[")[0].strip() for part in row["Source"].split(";")]
                versions = [key for key in keys if VERSION.fullmatch(key)]
                if versions:
                    named += 1
                    assert versions == keys[-1:] and versions[0] in known, (path.name, row)
    assert named >= 1525  # the origins of the corrected survey words, the first that name a version
