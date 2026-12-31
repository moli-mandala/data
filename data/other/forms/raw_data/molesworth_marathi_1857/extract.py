"""Cut the saved DSAL pages into articles: (page, number on the page, headwords, text with DSAL's markup)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


def read_pages(folder: Path, manifest: Path) -> tuple[list[tuple[int, int, list[str], str]], str]:
    """All articles, and one checksum over the pages. Every page must match ``manifest.json``."""
    entries, whole = [], hashlib.sha256()
    for page in json.loads(manifest.read_text(encoding="utf-8"))["pages"]:
        data = (folder / page["file"]).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != page["sha256"]:
            raise SystemExit(f"{page['file']} does not match the manifest")
        whole.update(digest.encode())
        found = articles(data.decode("utf-8"))
        if len(found) != page["headwords"]:
            raise SystemExit(f"{page['file']}: {len(found)} articles, the manifest has {page['headwords']}")
        number = int(Path(page["file"]).stem)
        entries += [(number, i, words, text) for i, (words, text) in enumerate(found, 1)]
    return entries, whole.hexdigest()


def articles(html: str) -> list[tuple[list[str], str]]:
    """The entry list stands between two class names; an article runs from one ``<hw>`` to the next."""
    start = html.index("rounded shadow px-4 py-3")
    block = html[start:html.index("container mb-3 roboto_slab_regular", start)]
    out = []
    for part in re.split(r"(?=<hw>)", block)[1:]:
        head, text = re.match(r"<hw>(.*?)</hw>(.*)$", part, re.S).groups()
        # each headword stands twice: in Devanagari and in a romanisation that DSAL made from it
        out.append((re.findall(r"<b>(.*?)</b>", head, re.S)[0::2], text.split("</div>")[0].strip()))
    return out
