"""What GitHub allows a repository: no file above 100 MB, and less than 5 GB for all versions of all files."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Packed files from before January 2027, each with the hash by which Git knows its content
KNOWN = ROOT / "tests/packed-files.txt"


def files(*patterns):
    """The files that Git has, each with its hash."""
    command = ["git", "ls-files", "--stage", "-z", *patterns]
    lines = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True).stdout.split("\0")
    found = {path: entry.split()[1] for entry, _, path in (line.partition("\t") for line in lines if line)}
    return {path: content for path, content in found.items() if (ROOT / path).is_file()}


def is_packed(path):
    """A gzip file ends with the length of its content, and is longer than that if it is not compressed."""
    data = path.read_bytes()
    return path.suffix != ".gz" or len(data) < int.from_bytes(data[-4:], "little")


def test_every_file_is_far_below_the_size_that_github_refuses():
    """A push with a larger file fails, and for a rebuild only at its very end."""
    large = {path: size for path in files() if (size := (ROOT / path).stat().st_size) > 60_000_000}
    assert not large, "Divide these files. For a table of cldf/, add its name to TABLES in large_tables.py."


def test_files_that_change_are_not_compressed():
    """Git stores every version of a compressed file whole, but of any other only what has changed: 45 versions of six
    audits took 112 MB compressed and would take 18 without."""
    known = {line.split()[0] for line in KNOWN.read_text().splitlines()}
    packed = [path for path, content in files("*.gz", "*.xz").items() if content not in known
              and (ROOT / path).stat().st_size > 1_000_000 and is_packed(ROOT / path)]
    assert not packed, ("Write these files with gzip's compresslevel=0. They keep their names and everything reads them "
                        "as before, and Git compresses them itself.")
