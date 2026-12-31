"""Date words by the texts that their dictionaries cite.

Dictionaries of old languages print, beside a word, the texts they know it from: CDIAL ``RV.``
after Sanskrit áśva, Sheth ``उत्त ३६, १८०`` after a Prakrit word, Tulpule ``Jñā. 9.40`` after an
Old Marathi one. ``data/texts/sigla.csv`` says which text each sign stands for and
``data/texts/texts.csv`` when that text was written. This step joins the two and writes

* ``cldf/texts.csv`` — the texts, with their dates, the works the dates come from, the tags that
  stand for a text (``RV``, ``Sheth:उत्त``) and how many words are cited from it;
* ``cldf/attestations.csv`` — one row for each word with a citation: its texts, the earliest one,
  and the years between which the word is first cited.

``From`` and ``To`` are years, negative before the common era; there is no year 0. A word's
``From`` is the smallest ``From`` and its ``To`` the smallest ``To`` of the texts it is cited
from, so it is on record by ``To`` at the latest. This is the earliest text that a dictionary
*cites*, which need not be the first text that has the word.

Citations come from four places:

* the tags of CDIAL's Old Indo-Aryan and Sheth's Prakrit words, and for CDIAL headwords without
  such a tag the first texts named in the entry;
* every ``data/other/forms/raw_data/<source>/citations.csv`` or ``citations.csv.gz`` with the
  columns ``Entry_Key,Siglum,Locator`` and optionally ``Role`` (a row with a role, such as
  ``compound``, does not cite the word itself and is left out). Add a dictionary by writing this
  file and its signs in ``sigla.csv``;
* the tables of four importers that already hold the citations (``READERS`` below);
* ``sigla.csv`` lines with the sign ``*``: all words of a source in one language come from the same
  text. ``keed-pb`` beside the Kannada dictionary KEED in a word's ``Source`` is such a source.

A reconstructed word gets no date, because the texts have a related word instead:
``*radhyatē 'is softened' (act. radhyatu 'let him subdue' AV.)``.

Run after ``assign_form_ids.py``, whose registry says which word an entry key became.
"""

from __future__ import annotations

import csv
import gzip
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator
from itertools import takewhile
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent
RAW = Path("data/other/forms/raw_data")
TEXTS = Path("data/texts/texts.csv")
SIGLA = Path("data/texts/sigla.csv")
TEXT_COLUMNS = ["ID", "Title", "Author", "Language_ID", "Kind", "From", "To", "Circa", "Date_Source",
                "Note", "Tags", "Words"]
WORD_COLUMNS = ["Form_ID", "From", "To", "Earliest_Text_ID", "Text_IDs"]
# These importers give a word one row for each language in whose texts it is quoted. Such a row
# counts only the texts in its own language.
ROWS_BY_TEXT_LANGUAGE = {"callewaert2009", "sen1971bengali"}
# "a variant spelling of the entry": it shares the entry's citations unless it has its own
VARIANT_KEY = re.compile(r":(?:v|variant:)\d+$")

csv.field_size_limit(10**9)


def table(path: Path) -> Iterator[dict[str, str]]:
    """The rows of a CSV file, which may be compressed."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        for row in rows:
            yield dict(zip(header, row, strict=True))


class Citation(NamedTuple):
    key: str                    # the entry's key in its importer
    siglum: str
    year: int | None = None     # a year that the citation itself gives


class Catalogue:
    """The texts and the signs that dictionaries use for them."""

    def __init__(self, root: Path = ROOT):
        self.texts = {row["ID"]: row for row in table(root / TEXTS)}
        self.signs: dict[str, dict[str, str]] = defaultdict(dict)
        self.whole: dict[tuple[str, str], str] = {}
        for row in table(root / SIGLA):
            if row["Siglum"] == "*":
                self.whole[row["Source"], row["Language_ID"]] = row["Text_ID"]
            else:
                self.signs[row["Source"]][row["Siglum"]] = row["Text_ID"]

    def dates(self, text: str) -> tuple[int, int] | None:
        row = self.texts[text]
        return (int(row["From"]), int(row["To"])) if row["From"] else None


# ---------------------------------------------------------------- citations kept by the importers

def longest_sign(signs: dict[str, str]) -> re.Pattern[str]:
    """Matches the longest sign at the start of a citation: ``CII 2-1`` before ``CII``."""
    names = sorted(signs, key=len, reverse=True)
    return re.compile("(" + "|".join(map(re.escape, names)) + r")(?![^\W\d_])")


def read_bhakti(root: Path, signs: dict[str, str]) -> Iterator[Citation]:
    """Callewaert's Dictionary of Bhakti: ``T7;76;4 N47;155``."""
    for row in table(root / RAW / "callewaert_bhakti_2009/audit.csv.gz"):
        for cited in row["Citations"].split():
            match = re.match(r"([^\W\d_]+)(\d*)", cited)
            if not match:  # "?;3", an unreadable sign
                continue
            siglum, song = match.groups()
            if siglum == "Ke" and song in {"111", "114", "118", "122"}:
                siglum = "Ke:OP"  # the four songs of Kevalrām that are in Panjabi
            for key in filter(None, row["Entry_Keys"].split("|")):
                yield Citation(key, siglum)


def read_sen(root: Path, signs: dict[str, str]) -> Iterator[Citation]:
    """Sen's Bengali dictionary: ``C 4; Pbps (1786)``. A year in brackets dates the quotation."""
    folder = root / RAW / "sen_bengali_1971"
    keys = {row["Record"]: row["Entry_Keys"] for row in table(folder / "audit.csv")}
    sign = longest_sign(signs)
    for row in table(folder / "records.csv"):
        for cited in filter(None, map(str.strip, row["Sources"].split(";"))):
            match = sign.match(cited)
            year = re.search(r"\((?:c\. ?)?(1\d{3})\)", cited)
            for key in keys.get(row["Record"], "").split():
                yield Citation(key, match[1] if match else cited, int(year[1]) if year else None)


def read_gandhari(root: Path, signs: dict[str, str]) -> Iterator[Citation]:
    """Gandhari.org: ``DhpK 40 aṇavila, 225 aṇavilo; NirdL2 v123 aṇavilo``.

    The letters at the end of a sign name the collection, a digit after them the manuscript.
    Edicts are cited as ``Shāh I a …; II b …``: a numeral continues the site named before."""
    for row in table(root / RAW / "20260805-gandhari-org-audit.csv"):
        for item in row["Attestations_Raw"].split(";"):
            match = re.match(r"\s*(?:\(\d+\)\s*)?([^\W\d_]+)", item)
            if match and not re.fullmatch(r"[IVX]+|unlinked", match[1]):
                yield Citation(row["Entry_Key"], match[1])


def read_sircar(root: Path, signs: dict[str, str]) -> Iterator[Citation]:
    """Sircar's Indian Epigraphical Glossary: ``CII 4; Ep. Ind., Vol. XXXV, p. 3``.

    Most references are to journals and handbooks, which date nothing; they have no sign."""
    sign = longest_sign(signs)
    for row in table(root / RAW / "sircar_ieg_1966/audit.csv"):
        for cited in row["Citations"].split("; "):
            if match := sign.match(cited):
                for key in row["Entry_Keys"].split():
                    yield Citation(key, match[1])


READERS = {
    "callewaert2009": read_bhakti,
    "sen1971bengali": read_sen,
    "gandhari": read_gandhari,
    "sircar1966ieg": read_sircar,
}


def stored_citations(root: Path) -> Iterator[Citation]:
    """The files that importers write for this step."""
    for path in sorted([*(root / RAW).glob("*/citations.csv"), *(root / RAW).glob("*/citations.csv.gz")]):
        for row in table(path):
            if not row.get("Role"):
                yield Citation(row["Entry_Key"], row["Siglum"])


# ---------------------------------------------------------------- CDIAL entries

# "RV", "KātyŚr", "ĀśvŚr": letters that begin with a capital; a full stop follows
ABBREVIATION = r"[A-ZĀĪŪŚṢṬḌṆÑ][\w\u0300-\u036f]*(?:\.?[A-ZĀĪŪŚṢṬḌṆ][\w\u0300-\u036f]*)*"
BEFORE_NAME = r"(?<![\w\u0300-\u036f°-])"
WORD = re.compile(r"°?(?:[^\W\d_][\u0300-\u036f]*)+\.?")
# "Pāṇ.com." is a commentary on Pāṇini and "Pāṇ.gaṇa" the word lists to him, not his grammar
OTHER_WORK = r"\s?(com|gaṇa)\b\.?"
LOCATOR = re.compile(r"(?:\s*[ivxlc]+\.?(?=[\s,.;)])|\s*\d[\d ,.]*|\s*\([^)]*\))*\s*[,;&]?\s*(?:and\s+)?")
COMPARISON = re.compile(r"\b[Cc]f\.|\b[Ss]ee\b|<|\bfrom\b|\brather\b")


def entry_text(html: str) -> str:
    """The words of a CDIAL entry, without its number and its addenda."""
    html = re.sub(r"<number>.*?</number>", "", html.split("<!--addendum-->")[0])
    return re.sub(r"<[^>]+>", "", html).replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


def same_stem(headword: str, word: str) -> bool:
    """Whether a word is another form of the headword: rājaká- of rā́jan, but not karāla- of káḍāra."""
    bare = [[c for c in unicodedata.normalize("NFD", w.lower()) if c.isalpha()] for w in (headword, word)]
    shared = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(*bare)))
    return shared >= min(len(bare[0]), max(3, len(bare[0]) - 2))


class FirstTexts:
    """Reads the texts that a CDIAL entry names first, for its headword.

    ``áśva m. 'horse', áśvā- f. RV., aśvaká- m. 'small horse' VS.`` gives RV. If more than one meaning
    stands before the first text, only other forms of the headword may stand between them, as in
    ``anyá 'other', °aká- 'another' RV.``; the text could belong to another word otherwise.
    A bracket before the first meaning speaks of a by-form: ``arcís n. (f. ŚBr.), arcí- m. 'ray' RV.``"""

    def __init__(self, signs: dict[str, str]):
        names = "|".join(map(re.escape, sorted(signs, key=len, reverse=True)))
        self.signs = signs
        self.name = re.compile(rf"{BEFORE_NAME}(?:{names}|{ABBREVIATION})\.(?:{OTHER_WORK}|(?!\w))")

    def __call__(self, entry: str) -> list[str]:
        head = re.split(r"\s2\.\s", entry.split("[")[0])[0]
        meaning = head.find("'") if "'" in head else len(head)
        head = re.sub(r"\([^()]*\)", "", head[:meaning]) + head[meaning:]
        first = self.name.search(head)
        if not first or COMPARISON.search(head, 0, first.start()):
            return []
        if head.count("'", 0, first.start()) > 2 and not self.one_word(head[:first.start()]):
            return []
        found = [first]
        while more := self.name.match(head, LOCATOR.match(head, found[-1].end()).end()):
            found.append(more)
        return [sign for match in found if (sign := match[1] or match[0].rstrip(".")) in self.signs]

    @staticmethod
    def one_word(entry: str) -> bool:
        """Whether all words of an entry are labels (``m.``) or forms of the first one."""
        headword, *others = WORD.findall(re.sub(r"'[^']*'", " ", entry))
        attested = "'*" not in entry  # a meaning with an asterisk is one that no text has
        return all(word[0] == "°" or word[-1] == "." or attested and same_stem(headword, word) for word in others)


def meant(sign: str, entry: str) -> str:
    """What a text tag stands for. A word from ``Pāṇ.com.`` has the tag ``Pāṇ`` as well."""
    works = re.findall(rf"{BEFORE_NAME}{re.escape(sign)}\.(?:{OTHER_WORK})?", entry)
    return works[0] if works and all(works) else sign


# ---------------------------------------------------------------- the build step

def source_keys(source: str) -> list[str]:
    return [part.split("[")[0].strip() for part in source.split(";") if part.strip()]


class Dater:
    def __init__(self, root: Path = ROOT):
        self.root = root
        self.catalogue = Catalogue(root)
        self.words: dict[str, dict[str, tuple[int, int] | None]] = defaultdict(dict)
        self.tags: dict[str, set[str]] = defaultdict(set)
        self.unknown: Counter[tuple[str, str]] = Counter()

    def cite(self, word: str, source: str, siglum: str, year: int | None = None, language: str = "") -> None:
        """Record that ``source`` cites ``word`` from the text ``siglum``."""
        text = self.catalogue.signs[source].get(siglum)
        if text is None:
            self.unknown[source, siglum] += 1
        elif text and (not language or self.catalogue.texts[text]["Language_ID"] == language):
            dates = (year, year) if year else self.catalogue.dates(text)
            known = self.words[word].get(text)
            if known and dates and known != dates:  # quotations of one text with years of their own
                dates = (min(known[0], dates[0]), min(known[1], dates[1]))
            self.words[word][text] = dates or known

    def read_keyed(self) -> None:
        """Citations that importers keep under their entry keys."""
        cited: dict[str, list[Citation]] = defaultdict(list)
        for citation in stored_citations(self.root):
            cited[citation.key].append(citation)
        for source, reader in READERS.items():
            for citation in reader(self.root, self.catalogue.signs[source]):
                cited[citation.key].append(citation)
        for row in table(self.root / "data/form-identities.csv"):
            key = row["Source_Key"]
            if not key or row["Status"] != "active":
                continue
            while key not in cited and VARIANT_KEY.search(key):
                key = VARIANT_KEY.sub("", key)
            for citation in cited.get(key, ()):
                source = source_keys(row["Source"])[0]
                language = row["Language_ID"] if source in ROWS_BY_TEXT_LANGUAGE else ""
                self.cite(row["Form_ID"], source, citation.siglum, citation.year, language)

    def read_forms(self) -> None:
        """Citations that the compiled words carry themselves: tags, entries, single-text sources."""
        cdial = self.catalogue.signs["CDIAL"]
        first_texts = FirstTexts(cdial)
        entries: dict[str, str] = {}
        tagged: dict[str, list[str]] = {}
        for row in table(self.root / "cldf/forms.csv"):
            sources = source_keys(row["Source"])
            tags = row["Tags"].split()
            # no text has a reconstructed word; those named in its entry have a related one
            attested = not row["Form"].startswith("*")
            article = row["Etymology"].startswith("<number>")  # some of Turner's headwords have no Source
            if (article or "CDIAL" in sources) and row["Language_ID"] == "Indo-Aryan" and not row["Redirect"]:
                if article:
                    entries[row["ID"]] = entry_text(row["Etymology"])
                named = [tag for tag in tags if tag in cdial]
                for tag in named:
                    self.tags[cdial[tag]].add(tag)
                if attested:
                    if named:
                        tagged[row["ID"]] = named
                    if article:
                        for sign in first_texts(entries[row["ID"]]):
                            self.cite(row["ID"], "CDIAL", sign)
            for tag in tags:
                if tag.startswith("Sheth:"):
                    siglum = tag.removeprefix("Sheth:")
                    self.cite(row["ID"], "sheth1923", siglum)
                    self.tags[self.catalogue.signs["sheth1923"].get(siglum, "")].add(tag)
            for source in sources if attested else ():
                if text := self.catalogue.whole.get((source, row["Language_ID"])):
                    self.words[row["ID"]][text] = self.catalogue.dates(text)
        # a word that is only named inside an entry has no text of its own
        parents = {row["Child_ID"]: row["Parent_ID"] for row in table(self.root / "cldf/edges.csv")
                   if row["Child_ID"] in tagged and row["Child_ID"] not in entries and row["Parent_ID"] in entries}
        for word, named in tagged.items():
            entry = entries.get(word) or entries.get(parents.get(word, ""), "")
            for sign in named:
                self.cite(word, "CDIAL", meant(sign, entry))

    def word_rows(self) -> Iterator[list]:
        for word in sorted(self.words):
            texts = self.words[word]
            dated = sorted((to, start, text) for text, dates in texts.items() if dates for start, to in [dates])
            undated = sorted(text for text, dates in texts.items() if not dates)
            if dated:
                yield [word, min(start for _, start, _ in dated), dated[0][0], dated[0][2],
                       " ".join([text for *_, text in dated] + undated)]
            elif undated:
                yield [word, "", "", "", " ".join(undated)]

    def text_rows(self) -> Iterator[list]:
        words = Counter(text for texts in self.words.values() for text in texts)
        for text, row in self.catalogue.texts.items():
            row = row | {"Tags": " ".join(sorted(self.tags[text])), "Words": words[text]}
            yield [row[column] for column in TEXT_COLUMNS]


def write(path: Path, header: list[str], rows: Iterator[list]) -> int:
    count = 0
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        for count, row in enumerate(rows, 1):
            writer.writerow(row)
    return count


def main() -> None:
    dater = Dater()
    dater.read_keyed()
    dater.read_forms()
    words = write(ROOT / "cldf/attestations.csv", WORD_COLUMNS, dater.word_rows())
    texts = write(ROOT / "cldf/texts.csv", TEXT_COLUMNS, dater.text_rows())
    dated = sum(any(cited.values()) for cited in dater.words.values())
    print(f"attestations.py: {words} words cited from {texts} texts, {dated} of them dated", file=sys.stderr)
    for (source, siglum), count in dater.unknown.most_common(20):
        print(f"  no text in {SIGLA} for {source} {siglum!r} ({count} citations)", file=sys.stderr)


if __name__ == "__main__":
    main()
