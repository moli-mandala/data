"""DSAL's text of Carter (1924) as a list of articles, with the checked corrections applied.

DSAL marks headwords ``<hw0>`` (Sinhala) and ``<hw1>`` (a romanisation it generated itself, not used here).
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from sinhala import JOINT, clean

HERE = Path(__file__).resolve().parent
START, END = "rounded shadow px-4 py-3", "container mb-3 roboto_slab_regular"
FOOTNOTE = "[Can be used in the singular form, thus presenting as an aggregate or lot.]"
MAIN_END = (733, 67)  # last entry of the ADDENDA; the APPENDIX of plant names follows
REPEATED_PAGE, REPEAT = 278, 67  # DSAL's text of page 278 holds the page twice


@dataclass(frozen=True)
class Raw:
    page: int
    entry: str  # number on the page; "37b" for an article DSAL ran into entry 37
    head: str
    body: str
    status: str = "ok"  # ok | joined | duplicate

    @property
    def key(self) -> str:
        return f"carter1924:p{self.page}:e{self.entry}"

    @property
    def number(self) -> int:
        return int(re.match(r"\d+", self.entry)[0])

    @property
    def appendix(self) -> bool:
        return (self.page, self.number) > MAIN_END


def tidy_markup(text: str) -> str:
    """An article without layout markup; the line ends of the printed page, which DSAL keeps, stay."""
    text = re.sub(r"</?span[^>]*>|</?p\s*>|\ufeff", "", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    return re.sub(r"\s*\n\s*", "\n", text).strip()


def read_page(page: int, html: str) -> list[Raw]:
    body = html[html.index(START) + len(START) + 2:]
    body = body[:body.index(END)]
    out = []
    for part in re.split(r"(?=<hw0>)", body)[1:]:
        m = re.match(r"<hw0>(.*?)</hw0>\s*<hw1>.*?</hw1>(.*)$", part, re.S)
        out.append(Raw(page, str(len(out) + 1), tidy_markup(m[1]), tidy_markup(m[2].split("</div>")[0])))
    return out


def read_pages(folder: Path, pages: int = 806) -> list[Raw]:
    """Every article DSAL holds, plus page 259, which its text lacks and which was typed from the page image."""
    out: list[Raw] = []
    for page in range(1, pages + 1):
        if page == 259:
            for line in (HERE / "page-259.tsv").read_text(encoding="utf-8").splitlines():
                n, head, body = line.split("\t")
                out.append(Raw(page, n, head, tidy_markup(body)))
        else:
            out += read_page(page, (folder / f"{page:05d}.html").read_text(encoding="utf-8"))
    return out


def rows(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))


def joined(word: str) -> str:
    """Spaces between the parts of a headword are Carter's raised dots (DSAL, pages 1–200)."""
    return re.sub(r"(?<=[\u0d80-\u0dff\u200d]) (?=[\u0d80-\u0dff])", JOINT, word)


def correct(raw: list[Raw]) -> list[Raw]:
    """Apply spellings.tsv: words that DSAL typed differently from the printed page.

    ``place`` says where the word stands: ``head``, ``body`` (Sinhala words) or ``english``."""
    todo: dict[tuple[int, str], list[dict[str, str]]] = {}
    for row in rows("spellings.tsv"):
        todo.setdefault((int(row["page"]), row["entry"]), []).append(row)
    out = []
    for item in raw:
        head = clean(joined(clean(item.head))) if item.page <= 200 else clean(item.head)
        text = {"head": re.sub(rf"\s*{JOINT}\s*", JOINT, head), "body": clean(item.body)}
        for row in todo.pop((item.page, item.entry), []):
            letters = "A-Za-z0-9" if row["place"] == "english" else rf"\u0d80-\u0dff\u200d{JOINT}"
            word = r"\s+".join(map(re.escape, row["dsal"].split()))
            place = "body" if row["place"] == "english" else row["place"]
            text[place], found = re.subn(rf"(?<![{letters}]){word}(?![{letters}])", row["printed"], text[place])
            if not found:
                raise ValueError(f"{item.key}: {row['dsal']} is not in {text[place]!r}")
        out.append(replace(item, **text))
    if todo:
        raise ValueError(f"spellings for unknown entries: {sorted(todo)[:5]}")
    return out


LINE_END = re.compile("([\u0d80-\u0dff\u200d]+)(\n|</sl>\n<sl>)([\u0d80-\u0dff\u200d]+)")


def mend(raw: list[Raw]) -> list[Raw]:
    """Rejoin Sinhala words cut at a line end, where the print has no hyphen, if the whole is a known word."""
    known: Counter[str] = Counter()
    for item in raw:
        for run in [item.head, *re.findall(r"<sl>(.*?)</sl>", re.sub(LINE_END, r"\1 \3", item.body), re.S)]:
            known.update(set(re.findall("[\u0d80-\u0dff\u200d]+", run)) | {run.replace(JOINT, "")})
        for m in LINE_END.finditer(item.body):
            known.subtract([m[1], m[3]])

    def one(m):
        whole, parts = known[m[1] + m[3]], min(known[m[1]], known[m[3]])
        join = whole > 0 and whole >= min(parts, 3) or parts <= 0 and len(m[3]) < 5
        return m[1] + m[3] if join else f"{m[1]} {m[3]}"
    out = []
    for item in raw:
        body = item.body
        while LINE_END.search(body):
            body = LINE_END.sub(one, body, count=1)
        out.append(replace(item, body=re.sub(r"\s+", " ", body)))
    return out


LABEL = re.compile(r"^([\s,.;:]*)<i>([^<]*)</i>[.,]?\s*")


def repair(raw: list[Raw]) -> list[Raw]:
    """Apply repairs.tsv: joined and split articles, headings written out, words DSAL left out."""
    todo: dict[tuple[int, str], list[dict[str, str]]] = {}
    for row in rows("repairs.tsv"):
        todo.setdefault((int(row["page"]), row["entry"]), []).append(row)
    out: list[Raw] = []
    for item in raw:
        item = replace(item, body=item.body.replace(FOOTNOTE, "").strip())
        if item.page == REPEATED_PAGE and item.number > REPEAT:
            out.append(replace(item, status="duplicate"))
            continue
        after: list[Raw] = []
        for row in todo.pop((item.page, item.entry), []):
            kind, old, new = row["kind"], row["old"], row["new"]
            if kind == "head":
                item = replace(item, head=new)
            elif kind == "body":
                if item.body.count(old) != 1:
                    raise ValueError(f"{item.key}: {old!r} is not in {item.body!r}")
                item = replace(item, body=item.body.replace(old, new))
            elif kind in ("label", "class"):  # DSAL, or the book itself, gives the wrong word class
                m = LABEL.match(item.body)
                if not m or m[2].strip() != old:
                    raise ValueError(f"{item.key}: the label is not {old!r} in {item.body!r}")
                item = replace(item, body=f"{m[1]}<i>{new}</i>. {item.body[m.end():]}")
            elif kind == "split":
                first, second = item.body.split(old)
                head, start = new.split(" || ")
                item = replace(item, body=first.strip())
                after.append(replace(item, entry=item.entry + "b", head=head,
                                     body=start[2:] + second if start.startswith("= ") else start))
            elif kind == "insert":
                head, body = new.split(" || ")
                after.append(replace(item, entry=item.entry + "bc"[len(after)], head=head, body=body))
            elif kind == "join":
                k = max(i for i, x in enumerate(out) if x.status == "ok")
                out[k] = replace(out[k], body=f"{out[k].body} <sl>{item.head}</sl>{item.body}")
                item = replace(item, status="joined")
            else:
                raise ValueError(kind)
        out += [item, *after]
    if todo:
        raise ValueError(f"repairs for unknown entries: {sorted(todo)[:5]}")
    return out


ABOVE = re.compile(r"^((?:[\s,.;:&]|<i>[^<]*</i>|\b(?:or|a|Er|c)\b)*\b(?:of|for))\s+(?:the\s+)?(?:above|same|preceding)"
                   r"(?:\s+and\s+following|\s+verbs)?(?=\s*(?:[:;,.]|<|$))")


def above(raw: list[Raw]) -> list[Raw]:
    """"v. n. of the above": the heading of the article before in place of these words."""
    out, before = [], ""
    for item in raw:
        if item.status == "ok":
            item = replace(item, body=ABOVE.sub(lambda m: f"{m[1]} <sl>{before}</sl>", item.body))
            before = re.split(r"\s*[,;]\s*|\s+or\s+", item.head.strip(" ,"))[0]
        out.append(item)
    return out
