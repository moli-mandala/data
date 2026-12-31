"""Carter, *A Sinhalese–English dictionary* (Colombo 1924) → data/other/forms/20261231-carter-sinhala.csv

    uv run python data/other/forms/raw_data/carter_sinhala_1924/import_carter.py [--pages DIR] [--cdial] [--install]

Without ``--pages`` the articles come from ``audit.jsonl.gz``, which holds DSAL's text of every article, and without
``--cdial`` the words of CDIAL beside them come from there too. The result goes to ``tmp/carter1924/``; ``--install``
also writes the source CSV and the audit files beside this script.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
import unicodedata as ud
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(HERE))

from carter_parse import Article, Link, parse_article, parse_plant, plain, roman, words  # noqa: E402
from carter_text import Raw, above, correct, mend, read_pages, repair, rows as table  # noqa: E402
from sinhala import JOINT, SINHALA, loose, native, romanise  # noqa: E402

STEM = "20261231-carter-sinhala"
TARGET = ROOT / "data/other/forms" / f"{STEM}.csv"
AUDIT = HERE / "audit.jsonl.gz"
CDIAL = ROOT / "data/cdial/cdial.csv"
MERGES = ROOT / "cldf/merges.csv"
INDIC = {"Sanskrit", "Pali", "Indo-Aryan"}
CLASSES = {"noun", "adj", "adv", "verb", "pron", "conj", "interj", "postp", "part", "prefix", "suffix", "affix"}
STOP = set("""a an the of or and to in on at by for from with as is are be it its his her one one's ones who which that this
    any some such not no used so called certain kind sort species sp var variety name like very etc viz lit fig
    epithet appellation pertaining make made cause become being having having been person thing place small
    large great good bad word form use used made man men woman part""".split())


# ---------------------------------------------------------------- meanings and spellings

def content(gloss: str) -> set[str]:
    """The content words of a gloss, crudely stemmed."""
    text = re.sub(r"<i>.*?</i>", " ", gloss.lower())
    out = set()
    for word in re.findall(r"[a-z]{3,}", text):
        if word in STOP:
            continue
        for end in ("ings", "ing", "ness", "edly", "ed", "ies", "es", "ers", "er", "ly", "s", "e", "y"):
            if word.endswith(end) and len(word) - len(end) >= 3:
                word = word[:-len(end)]
                break
        if len(word) > 3 and word[-1] == word[-2]:
            word = word[:-1]
        out.add(word)
    return out


def first_sense(gloss: str) -> set[str]:
    """The content words of the first sense that has any."""
    return next(filter(None, map(content, re.split(r"[;:]", gloss))), set())


def spelling(form: str) -> str:
    """One spelling for the same Sinhala word in Carter's and Turner's romanisations."""
    text = ud.normalize("NFD", form.lower()).replace("a\u0308", "æ").replace("w", "v").replace("ŋ", "n\u0307")
    text = text.replace("m\u0307", "m\u0323").replace("c\u030c", "c")
    return re.sub(r"[-·°()\s\u0301]", "", text)


def headword(form: str) -> str:
    """A CDIAL headword without accents and final hyphen; long vowels, retroflexes and nasals stay."""
    text = ud.normalize("NFD", form.lower().lstrip("*"))
    text = re.sub(r"[\u0301\u0300\u0951\u030d\s\d¹²³⁴⁵-]", "", text).replace("m\u0307", "m\u0323").replace("m\u0310", "m\u0323")
    return re.sub(r"m\u0323(?=[kg])", "n\u0307", re.sub(r"m\u0323(?=[cj])", "n\u0303", re.sub(
        r"m\u0323(?=[td]\u0323)", "n\u0323", re.sub(r"m\u0323(?=[td])", "n", re.sub(r"m\u0323(?=[pb])", "m", text)))))


def stems(word: str) -> list[str]:
    """Sanskrit or Pali stems that a tatsama in Sinhala dress may stand for (āsanaya → āsana)."""
    text = headword(romanise(word))
    out = [text]
    for end, new in (("aya", "a"), ("ayā", "a"), ("āva", "ā"), ("iya", "i"), ("īya", "ī"), ("uva", "u"), ("uvā", "u"),
                     ("iyā", "i"), ("īva", "ī"), ("avā", "a"), ("īvā", "ī"), ("ā", "a")):
        end = ud.normalize("NFD", end)
        if text.endswith(end) and len(text) - len(end) >= 1:
            out.append(text[:-len(end)] + ud.normalize("NFD", new))
    return list(dict.fromkeys(out))


class Turner:
    """The Sinhala words and the headwords CDIAL prints, for conservative matching.

    They are read from the audit, which keeps the words of CDIAL that each article was compared with, so that a change
    of CDIAL's table elsewhere in the repository does not change Carter's rows. ``Turner(CDIAL)`` reads the table."""

    def __init__(self, path: Path = AUDIT):
        self.meaning: dict[str, str] = {}
        self.sinhala: dict[str, list[dict]] = defaultdict(list)
        self.heads: dict[str, set[str]] = defaultdict(set)
        self.loans = {f"carter1924:p{x['page']}:e{x['entry']}": x for x in table("turner-loans.tsv")}
        self.read = {f"carter1924:p{x['page']}:e{x['entry']}": x for x in table("cdial-links.tsv")}
        (self.from_table if path == CDIAL else self.from_audit)(path)

    def add(self, word: dict) -> None:
        words = self.sinhala[spelling(word["form"])]
        if word not in words:
            words.append(word)

    def from_audit(self, path: Path) -> None:
        for record in read_records(path):
            for c in record.get("candidates", ()):
                if "form" in c:
                    self.add({k: v for k, v in c.items() if k != "shared"})
                else:
                    self.heads[c["headword"]].add(c["parameter"])
                    self.meaning[c["parameter"]] = c["gloss"]

    def from_table(self, path: Path) -> None:
        with MERGES.open(encoding="utf-8", newline="") as handle:  # Addenda entries that stand under a main entry
            main = {x["Addendum_ID"]: x["Main_ID"] for x in csv.DictReader(handle)}
        with path.open(encoding="utf-8", newline="") as handle:
            data = [[x[0], main.get(x[1], x[1]), *x[2:]] for x in csv.reader(handle)]
        for lang, param, form, gloss, *_ in data:
            if lang == "Indo-Aryan":
                if gloss:
                    self.meaning[param] = "; ".join(filter(None, [self.meaning.get(param), gloss]))
                self.heads[headword(form)].add(param)
        for lang, param, form, gloss, *_, place in data:
            if lang == "Si":
                loan = {"loan": True} if "→" in place else {}  # "Pa. … → Si. …"
                self.add(dict(parameter=param, form=form, gloss=gloss or self.meaning.get(param, "")) | loan)

    def printed(self, form: str, gloss: str) -> tuple[str, list[dict]]:
        """CDIAL's entry for the same Sinhala word: same spelling, and a content word of Carter's first sense."""
        mine = first_sense(gloss)
        seen = [c | dict(shared=sorted(mine & content(c["gloss"]))) for c in self.sinhala.get(spelling(form), [])]
        good = {c["parameter"] for c in seen if c["shared"]}
        return (good.pop() if len(good) == 1 else ""), seen

    def ancestor(self, word: str, gloss: str) -> tuple[str, list[dict]]:
        """The one CDIAL headword that a word named by Carter stands for, if the first meaning agrees."""
        mine = first_sense(gloss)
        seen = [dict(parameter=p, headword=s, gloss=self.meaning.get(p, ""), shared=sorted(mine & content(self.meaning.get(p, ""))))
                for s in stems(word) for p in sorted(self.heads.get(s, ()))]
        good = {c["parameter"] for c in seen}
        one = good.pop() if len(good) == 1 else ""
        return (one if one and seen[0]["shared"] else ""), seen


def distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def alike(a: str, b: str) -> bool:
    """Whether two spellings are close enough to be the same word (and not a synonym)."""
    a, b = (re.sub(r"[-·\s]", "", romanise(x)) for x in (a, b))
    return distance(a, b) <= max(len(a), len(b)) // 3


# ---------------------------------------------------------------- articles

class Entry:
    def __init__(self, raw: Raw, article: Article):
        self.raw, self.art = raw, article
        self.key = raw.key
        self.gloss = article.gloss
        self.resolved: list[dict] = []
        self.before: Entry | None = None  # the article that "the same" and "as above" mean

    @property
    def classes(self) -> set[str]:
        return set(self.art.tags) & CLASSES


def stem(word: str) -> str:
    """Spelling key without the ending that nouns and people take in Sinhala: ශ්‍රීපති and ශ්‍රීපතියා."""
    return re.sub("(?<=..)(?:යා|වා|ය|ව|\u0dca)$", "", plain(word))


class Book:
    def __init__(self, raw: list[Raw]):
        self.raw = raw
        self.entries = [Entry(x, (parse_plant if x.appendix else parse_article)(x.head, x.body)) for x in raw if x.status == "ok"]
        for a, b in zip(self.entries, self.entries[1:]):
            b.before = a
        self.index: dict[str, list[Entry]] = defaultdict(list)
        self.rough: dict[str, list[Entry]] = defaultdict(list)
        self.stems: dict[str, list[Entry]] = defaultdict(list)
        self.by_key = {e.key: e for e in self.entries}
        at = "carter1924:p{}:e{}".format
        self.named = {(at(row["page"], row["entry"]), row["word"]): at(*row["means"].split(":")) if row["means"] else ""
                      for row in table("references.tsv")}
        for e in self.entries:
            for h in e.art.heads:
                for keys, key in ((self.index, loose(h.text)), (self.rough, plain(h.text)), (self.stems, stem(h.text))):
                    if e not in keys[key]:
                        keys[key].append(e)

    def find(self, word: str, near: Entry) -> list[Entry]:
        """The articles a cross-reference may mean: in the same part of the book, spelled exactly so, of the same word
        class, with a meaning of their own and with the word as their first spelling, as far as such articles exist.
        Where that leaves none or several, references.tsv may name the article."""
        named = self.named.get((near.key, native(word)))
        if named is not None:
            return [self.by_key[named]] if named else []
        for keys, key in ((self.index, loose(word)), (self.rough, plain(word)), (self.stems, stem(word))):
            hits = [e for e in keys.get(key, []) if e is not near]
            if hits:
                break
        part = [e for e in hits if e.raw.appendix == near.raw.appendix]
        if near.raw.appendix and not part:  # "see hal": the tree hal·gaha; "see bulat": the creeper bulat·væla
            for name in (word + "ගහ", word + "වැල", word + "මල්ගහ", re.sub("ගහ$", "", word)):
                part = part or [e for e in self.index.get(loose(name), []) if e is not near and e.raw.appendix]
        hits = part or hits
        for better in (lambda e: any(native(h.text) == native(word) for h in e.art.heads),
                       lambda e: not near.classes or e.classes & near.classes,
                       lambda e: bool(e.art.gloss or e.art.same),
                       lambda e: loose(e.art.heads[0].text) == loose(word)):
            if len(hits) > 1:
                hits = [e for e in hits if better(e)] or hits
        return hits


def meaning_of(entry: Entry, book: Book, depth: int = 0) -> str:
    """The gloss of an article, or that of the article it points to; "also a sort of grass" is added to that."""
    more = re.match(r"(?:also|but|and(?! again| moreover| yet| then)) ", entry.gloss)
    literal = re.fullmatch(r"lit\. [^;:]*", entry.gloss) and "viz." not in entry.gloss  # "lit. most excellent: see araḷu"
    if entry.gloss and not more and not entry.art.same and not literal or depth > 4:
        return entry.gloss
    if entry.art.same and entry.before:
        return "; ".join(filter(None, [meaning_of(entry.before, book, depth + 1), entry.gloss]))
    order = {"elu": 0, "erroneous": 0, "colloquial": 0, "contraction": 0, "pali": 0, "for": 0, "see": 1, "form": 2, "derived": 3, "from": 4}
    links = sorted(entry.art.links, key=lambda x: order.get(x.kind, 9))
    links = [x for x in links if x.kind in order] + [Link("see", entry.art.refs)] + [x for x in links if x.kind not in order]
    links += [Link("synonym", entry.art.equivalents), Link("also", entry.art.also)]
    if literal:
        links = [x for x in links if x.kind == "see"]
    found = [book.find(word, entry) for link in links for word in link.targets]
    if entry.raw.appendix:  # a plant before a word of the main part
        found.sort(key=lambda hits: not any(e.raw.appendix for e in hits))
    for hits in found:
        glosses = {g for g in (meaning_of(e, book, depth + 1) for e in hits) if g}
        if len(glosses) == 1:
            gloss = glosses.pop()
            if literal:
                return gloss if gloss.startswith(entry.gloss) else f"{entry.gloss}: {gloss}"
            return "; ".join(filter(None, [gloss, entry.gloss]))
    return re.sub(r"^also ", "", entry.gloss)


def notes(entry: Entry) -> str:
    art, out, last = entry.art, [], None
    for link in art.links:
        name = {"see": "see", "for": "for", "erroneous": "erroneous for", "colloquial": "colloquial for"}.get(link.kind)
        if link.kind == "form":
            name = f"{link.label} of"
        elif link.kind == "derived":
            name = "of"
        if name:
            out.append(f"{name} " + ", ".join(roman(f"⟦{w}⟧") for w in link.targets))
    for label, forms in art.paradigm:
        out.append(((f"{label} " if label != last else "") + roman(forms)).strip())
        last = label
    if art.also:
        out.append("also " + ", ".join(roman(f"⟦{w}⟧") for w in art.also))
    if art.refs:
        out.append("see " + ", ".join(roman(f"⟦{w}⟧") for w in art.refs))
    out += art.notes
    if art.from_es:
        out.append("from his English–Sinhalese dictionary")
    return "; ".join(out)


# ---------------------------------------------------------------- rows

FIELDS = ("Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source", "Cognateset",
          "Etymology", "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags")
VARIANT_KINDS = {"erroneous", "colloquial", "contraction"}
TAG_ORDER = ["noun", "adj", "adv", "verb", "tr", "intr", "caus", "pron", "num", "postp", "conj", "interj", "part", "indecl",
             "prefix", "suffix", "affix"]


def tag_text(tags: list[str], extra: list[str]) -> str:
    known = [t for t in TAG_ORDER if t in tags] + [t for t in dict.fromkeys(tags) if t not in TAG_ORDER]
    return " ".join(dict.fromkeys(known + extra))


def link(entry: Entry, book: Book) -> tuple[str, list[str]]:
    """(variant-of key, derivation parent keys) from Carter's own cross-references that name one article."""
    variant, parents = "", []
    for ref in entry.art.links + ([Link("see also", entry.art.refs)] if entry.art.refs else []):
        for word in ref.targets:
            hits = book.find(word, entry)
            entry.resolved.append(dict(kind=ref.kind, word=native(word), articles=[e.key[11:] for e in hits]))
            if len(hits) != 1:
                continue
            target = hits[0]
            near = any(alike(h.text, word) for h in entry.art.heads)
            if ref.kind in VARIANT_KINDS or (ref.kind in {"see", "for"} and near and len(ref.targets) == 1):
                variant = variant or target.key
            elif ref.kind in {"form", "derived"}:
                parents.append(target.key)
    return variant, list(dict.fromkeys(parents))


def build(book: Book, turner: Turner, dsal: dict[str, Raw]) -> tuple[list[dict[str, str]], list[dict]]:
    """The rows to install, and one audit record per article with DSAL's own text of it."""
    out, audit = [], []
    done: dict[str, Entry] = {e.key: e for e in book.entries}
    follow: dict[str, str] = {}
    for e in book.entries:
        e.gloss = meaning_of(e, book)
        follow[e.key], e.parents = link(e, book)
    for key, target in list(follow.items()):  # no circles of variants
        seen = {key}
        while target:
            if target in seen:
                follow[key] = ""
                break
            seen.add(target)
            target = follow.get(target, "")
    for raw in book.raw:
        e = done.get(raw.key)
        own = dsal.get(raw.key)  # none for an article that repairs.tsv splits off
        record = dict(page=raw.page, entry=raw.entry, status=raw.status)
        if own:
            record |= dict(head=own.head, body=own.body)
        if own is None or (raw.head, raw.body) != (own.head, re.sub(r"\s+", " ", own.body)):
            record["corrected"] = [raw.head, raw.body]
        if e is None:
            audit.append(record)
            continue
        art = e.art
        record["rows"] = 0
        if not e.gloss:
            record["status"] = "no meaning"  # a bare cross-reference whose target is missing or has several articles
            audit.append(record | dict(references=e.resolved) if e.resolved else record)
            continue
        origins = [f.split(":", 1)[1] for f in art.flags if f.startswith("origin:")]
        extra = ["loanword"] + [f"loan:{x}" for x in origins] if origins else []
        parameter, seen = "", []
        for h in art.heads:
            parameter, found = turner.printed(romanise(h.text), e.gloss)
            seen += found
            if parameter:
                break
        rule = "printed in CDIAL" if parameter else ""
        if chosen := turner.read.get(e.key):  # same word and same sense, but no word of the meaning in common
            number, quoted = chosen["cdial"], chosen["turner"].partition(" '")[0]
            seen += [c for c in turner.printed(quoted, e.gloss)[1] if c not in seen]  # anū, in CDIAL anūva
            if parameter not in ("", number) or number not in {c["parameter"] for c in seen}:
                raise ValueError(f"{e.key}: cdial-links.tsv has {number}, the program {parameter or 'nothing'}, CDIAL {seen}")
            parameter, rule = number, rule or "printed in CDIAL, read by hand"
        if not parameter and not follow[e.key]:
            named = [w for x in art.links if x.kind == "elu" for w in x.targets]
            if named:
                parameter, found = turner.ancestor(named[0], e.gloss)
                rule = "Carter names the source" if parameter else ""
                seen += found
            elif set(origins) & {"Sanskrit"}:
                parameter, found = turner.ancestor(art.heads[0].text, e.gloss)
                rule = "Carter names the source" if parameter else ""
                seen += found
        # A word that either book calls a loan is one, whatever its place in CDIAL.
        lender = ""
        if remark := turner.loans.get(e.key):
            if remark["cdial"] != parameter:
                raise ValueError(f"{e.key}: turner-loans.tsv has {remark['cdial']}, the match is {parameter or 'none'}")
            record["turner"] = remark["turner"]
            if not origins:
                origins = list(filter(None, remark["lender"].split(", ")))
                extra = ["loanword"] + [f"loan:{x}" for x in origins] + ["uncertain"] * bool(re.search(r"prob|\?|cmpd", remark["turner"]))
        elif not origins and any(c["parameter"] == parameter and c.get("loan") for c in seen):
            raise ValueError(f"{e.key}: a loan in CDIAL's table, but not in turner-loans.tsv: {seen}")
        if parameter:
            record["parameter"], record["rule"] = parameter, rule
            quoted = {spelling(c["form"]) for c in seen if c["parameter"] == parameter and "form" in c}
            main = next((h for h in art.heads if spelling(romanise(h.text)) in quoted), art.heads[0])
            art.heads.sort(key=lambda h: h is not main)  # "ruk·paya, ruk·mula": CDIAL quotes the second
            follow[e.key], e.parents = "", []  # one origin per row; the audit keeps the references
        elif follow[e.key]:
            e.parents = []  # "v. n. of X; see Y": the link goes to Y, and the notes name X
        if extra:
            lender, parameter = f"id:{parameter}" if parameter and set(origins) <= INDIC else "", ""
        source = f"carter1924[p. {raw.page}, entry {raw.entry}]"
        for n, h in enumerate(art.heads):
            first = n == 0
            out.append(dict.fromkeys(FIELDS, "") | {
                "Language_ID": "Si",
                "Parameter_ID": parameter if first else "",
                "Form": romanise(h.text),
                "Gloss": e.gloss,
                "Native": native(h.text),
                "Notes": notes(e) if first else "",
                "Source": source,
                "Etymology": "; ".join(art.etymology) if first else "",
                "Entry_Key": raw.key if first else f"{raw.key}:variant:{n + 1}",
                "Variant_Of_Key": follow[e.key] if first else raw.key,
                "Borrowed_From_Key": lender if first else "",
                # The build reads two bases as the parts of a compound, so "v. n. of X and Y" links to X; the notes name both.
                "Derivation_Parent_Keys": "".join(e.parents[:1]) if first else "",
                "Tags": tag_text(h.tags or art.tags, extra),
            })
        record["rows"] = len(art.heads)
        for name, value in (("candidates", seen), ("references", e.resolved), ("synonyms", [native(w) for w in art.equivalents]),
                            ("families", art.families), ("flags", art.flags)):
            if value:
                record[name] = value
        audit.append(record)
    return out, audit


def write_csv(rows: list[dict[str, str]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerows([[r[f] for f in FIELDS] for r in rows])


def write_audit(audit: list[dict], path: Path) -> None:
    text = "".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in audit)
    with path.open("wb") as handle, gzip.GzipFile(fileobj=handle, mode="wb", mtime=0, filename="") as packed:
        packed.write(text.encode("utf-8"))


def read_records(path: Path = AUDIT) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def read_audit(path: Path = AUDIT) -> list[Raw]:
    """DSAL's articles as they were before any correction."""
    return [Raw(x["page"], x["entry"], x["head"], x["body"]) for x in read_records(path) if "head" in x]


def not_compared(audit: list[dict], path: Path = AUDIT) -> list[str]:
    """Articles whose text is not the one that was compared with CDIAL's table when ``path`` was written."""
    text = {(x["page"], x["entry"]): [x.get(k) for k in ("head", "body", "corrected")] for x in read_records(path)}
    return [f"{x['page']}:{x['entry']}" for x in audit
            if text.get((x["page"], x["entry"])) != [x.get(k) for k in ("head", "body", "corrected")]]


def report(raw: list[Raw], rows: list[dict[str, str]], audit: list[dict]) -> dict:
    """The counts that the documentation quotes."""
    spellings, repairs = table("spellings.tsv"), table("repairs.tsv")
    linked = Counter(x["rule"] for x in audit if x.get("rule"))
    return {
        "pages": len({x.page for x in raw}),
        "articles in DSAL's text": sum(x.page != 259 for x in raw),
        "articles typed from the image of page 259": sum(x.page == 259 for x in raw),
        "articles after repairs": len(audit),
        "articles by status": dict(sorted(Counter(x["status"] for x in audit).items())),
        "rows": len(rows),
        "rows for further spellings of a headword": sum(":variant:" in x["Entry_Key"] for x in rows),
        "rows inherited from a CDIAL entry": sum(bool(x["Parameter_ID"]) for x in rows),
        "rows borrowed from a CDIAL entry": sum(bool(x["Borrowed_From_Key"]) for x in rows),
        "CDIAL parents by rule": dict(sorted(linked.items())),
        "rows that are variants of another article": sum(bool(x["Variant_Of_Key"]) and ":variant:" not in x["Entry_Key"] for x in rows),
        "rows derived from another article": sum(bool(x["Derivation_Parent_Keys"]) for x in rows),
        "loanwords by language": dict(Counter(t[5:] for x in rows for t in x["Tags"].split() if t.startswith("loan:")).most_common()),
        "corrected spellings": dict(sorted(Counter(x["place"] for x in spellings).items())),
        "structural repairs": dict(sorted(Counter(x["kind"] for x in repairs).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=Path, help="folder with DSAL's 806 pages")
    parser.add_argument("--cdial", action="store_true", help="compare with CDIAL's table as it is now")
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    raw = read_pages(args.pages) if args.pages else read_audit()
    book = Book(above(repair(mend(correct(raw)))))
    rows, audit = build(book, Turner(CDIAL if args.cdial else AUDIT), {x.key: x for x in raw})
    if not args.cdial and (changed := not_compared(audit)):
        sys.exit(f"Add --cdial, because these articles have changed since they were compared with CDIAL: {', '.join(changed)}")
    counts = report(raw, rows, audit)
    out = ROOT / "tmp/carter1924"
    out.mkdir(parents=True, exist_ok=True)
    targets = {out / TARGET.name: write_csv, out / AUDIT.name: write_audit}
    if args.install:
        targets |= {TARGET: write_csv, AUDIT: write_audit}
    for path, write in targets.items():
        write(rows if write is write_csv else audit, path)
        print(path.relative_to(ROOT), hashlib.sha256(path.read_bytes()).hexdigest())
    text = json.dumps(counts, ensure_ascii=False, indent=2) + "\n"
    (out / "report.json").write_text(text, encoding="utf-8")
    if args.install:
        (HERE / "report.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
