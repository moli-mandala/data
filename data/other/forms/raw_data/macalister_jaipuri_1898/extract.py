"""Read the saved DSAL pages of Macalister 1898 into ``entries.tsv``, one line per printed entry.

    python -I extract.py <pages.tar.xz> <manifest.json>

The page copies are not in the repository; README.md says where they come from.  Every page is
checked against the SHA-256 and the headword count in its manifest before it is read.
"""

import hashlib
import html
import json
import re
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Two entries (3:26 and 6:44) lost their headword at DSAL: an error message stands in the page there,
# and the headword before it is repeated.
ENTRY = re.compile(r"<div>\s*((?:--> [^<]*)?<hw>.*?</hw>.*?)</span>\s*</div>", re.S)


def read(tar: Path, manifest: Path) -> list[tuple[int, int, str]]:
    listing = json.loads(manifest.read_text(encoding="utf-8"))
    entries = []
    with tarfile.open(tar) as archive:
        files = {Path(member.name).name: member for member in archive.getmembers()}
        for page in listing["pages"]:
            raw = archive.extractfile(files[page["file"]]).read()
            if hashlib.sha256(raw).hexdigest() != page["sha256"]:
                raise ValueError(f"checksum of {page['file']} differs from the manifest")
            found = ENTRY.findall(raw.decode("utf-8"))
            if len(found) != page["headwords"] or raw.count(b"<hw>") != len(found):
                raise ValueError(f"page {page['page']}: {len(found)} entries, {page['headwords']} expected")
            for number, text in enumerate(found, 1):
                entries.append((int(page["page"]), number, re.sub(r"\s+", " ", html.unescape(text)).strip()))
    return entries


if __name__ == "__main__":
    lines = read(Path(sys.argv[1]), Path(sys.argv[2]))
    text = "Page\tEntry\tText\n" + "".join(f"{page}\t{number}\t{entry}\n" for page, number, entry in lines)
    (HERE / "entries.tsv").write_text(text, encoding="utf-8")
    print(f"{len(lines)} entries on {lines[-1][0]} pages")
