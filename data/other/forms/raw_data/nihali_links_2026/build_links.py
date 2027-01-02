#!/usr/bin/env python3
"""Write the origins of the Nihali words from the reviewed table ``words.tsv``.

The table has one line per Nihali word.  ``Records`` are the entries of the word in the six Nihali
sources, the main one first.  ``Origin`` is ``loan``, ``uncertain loan``, ``partly borrowed`` (a phrase
of which the donor covers only one word; it gets no link) or ``unknown``.  ``Basis`` says who names the
donor: the ``word`` stands in the source's own remark, the remark names only the ``language``, or the
origin was proposed in ``Jambu`` from form and meaning.  ``Donor`` is an entry of the database, the key
of a word in Molesworth's or Platts's dictionary, or ``new:…`` for a word that no source in Jambu has.

    python3 data/other/forms/raw_data/nihali_links_2026/build_links.py [--install]

From it come the links of the six sources (``data/other/forms/etymologies/``: every record of a loan
leads to the donor, every further record of another word to its main record), the donor records
(``data/other/params/20260901-nihali-provisional.csv``).  The labels ``loanword`` and ``uncertain`` that
the importer of the Nihali database took from the mere presence of a remark or a "?" are removed where
the table disagrees.  Offline; nothing here touches ``cldf/``.
"""

from __future__ import annotations

import csv
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
FORMS = ROOT / "data/other/forms"
sys.path.insert(0, str(ROOT))

from assign_form_ids import fingerprint, mint_id  # noqa: E402
from etymology_assignments import FIELDS  # noqa: E402

SOURCE = "nihali-provisional2026"
DATABASE = ["20260817-mundlay-nihali", "20260817-nagaraja-nihali-wiktionary",
            "20260817-nihali-database-bhattacharya", "20260817-nihali-database-konow"]
STEMS = [*DATABASE, "20260829-sil-noira", "20261231-mohan-nihali"]
PARAMS = ROOT / "data/other/params/20260901-nihali-provisional.csv"
# Dictionaries that are sources of Jambu themselves: a donor from one of them is its own word there.
DICTIONARIES = ["20261231-molesworth-marathi"]
# Donor records of 2026-09-01 that words of other languages lead to as well.  They keep their permanent
# IDs, and a Nihali word with the same donor leads to them too.
KEPT = {
    "f_ravane4ki3ewe": ["platts1884:p0663:e020", "H", "sikār", "hunting, the chase", "platts1884[p. 663]"],
    "f_6qttielo4g3ta": ["platts1884:p0485:e022", "H", "ḵẖālī", "empty, vacant, void, desert", "platts1884[p. 485]"],
    "f_nc5i5pyxldlxg": ["platts1884:p0204:e001:compound:364:variant:2", "H", "be-kār",
                        "without work or employment, unemployed, not in office, idle", "platts1884[p. 204]"],
    "f_x5maetd4zmsey": ["platts1884:p0387:e001", "H", "jaldī", "quickness, haste, speed, swiftness, celerity",
                        "platts1884[p. 387]"],
    "f_7ml5fdgjgadxu": ["platts1884:p0983:e012", "H", "mālik", "possessor, owner, master, lord", "platts1884[p. 983]"],
    "f_4bfd26dpljlzy": ["new:H:bhedra", "H", "bhedra", "tomato", SOURCE],
    "f_n4k6ek3nveppo": ["new:Eng:doctor", "Eng", "doctor", "doctor", SOURCE],
    "f_j3jiehdg5zrla": ["platts1884:ḵẖūb", "H", "ḵẖūb", "much, very", "platts1884[s.v. ḵẖūb]"],
}
NOTES = {"word": "", "language": "The source names only the language of the donor.",
         "Jambu": "Proposed in Jambu from form and meaning."}
DOUBTS = {"word": "The source names this donor, but form or meaning is not close enough to be sure.",
          "language": "The source names only the language of the donor; this word of it is a guess.",
          "Jambu": "Proposed in Jambu from form and meaning; not certain."}


def read(path: Path, delimiter: str = ",") -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream, delimiter=delimiter))


def write(path: Path, rows: list[list[str]]) -> None:
    crlf = path.exists() and b"\r\n" in path.read_bytes()[:10000]
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\r\n" if crlf else "\n").writerows(rows)


def read_words() -> list[dict[str, str]]:
    header, *lines = read(HERE / "words.tsv", "\t")
    words = [dict(zip(header, line, strict=True)) for line in lines]
    for word in words:
        word["Records"] = word["Records"].split(" ")
    return words


def donor_record(word: dict) -> tuple[str, list[str]]:
    """The name and the line of the record for a donor that has no entry in the database yet."""
    donor, language, form = word["Donor"], word["Donor_Language"], word["Donor_Form"]
    kept = next((form_id for form_id, line in KEPT.items() if line[0] == donor), "")
    book = re.fullmatch(r"(platts1884|molesworth1857):p0*(\d+):(.+)", donor)
    if book:
        name, source = f"nihali-donor-{donor.replace(':', '-')}", f"{book[1]}[p. {book[2]}]"
    else:
        slug = unicodedata.normalize("NFD", donor.removeprefix("new:"))
        name = "nihali-donor-" + re.sub(r"[^\w]+", "-", "".join(c for c in slug if not unicodedata.combining(c)))
        source = SOURCE
    name = kept or name
    return name, [name, language, form, word["Donor_Gloss"], source]


@lru_cache(maxsize=1)
def prepare():
    """The links by source, the donor records and the origin of every record."""
    words = read_words()
    rows, ids, own = {}, {}, {}
    registered = {line["Source_Key"]: line["Form_ID"] for line in csv.DictReader(
        (ROOT / "data/form-identities.csv").open(encoding="utf-8", newline=""))
        if line["Status"] == "active" and line["Language_ID"] in ("Ni", "M") and line["Source_Key"]}

    def identity(key: str, stem: str, number: int) -> str:
        # A source that no release has yet: the ID that the build will give the row.
        return registered.get(key) or mint_id(fingerprint({}, key), f"{stem}-{number}", set())

    first, repeats = {}, set()
    for stem in STEMS:
        once = "dedupe_by_meaning: village" in (FORMS / f"{stem}.yaml").read_text(encoding="utf-8")
        for number, row in enumerate(read(FORMS / f"{stem}.csv")):
            if row[0] == "Ni":
                rows[row[10]] = (stem, number, row)
                ids[row[10]] = identity(row[10], stem, number)
                # Where such a list gives a village the same word twice for one meaning, the build makes one
                # entry of both, with the ID and the links of the first.
                if once and (key := first.setdefault((stem, row[14], row[2], row[3]), row[10])) != row[10]:
                    repeats.add(row[10])
                    ids[row[10]] = ids[key]
    donor_keys = {word["Donor"] for word in words}
    for stem in DICTIONARIES:
        for number, row in enumerate(read(FORMS / f"{stem}.csv")):
            if row[10] in donor_keys:
                own[row[10]] = (identity(row[10], stem, number), row[2])
    word_of = {key: word for word in words for key in word["Records"]}
    if len(word_of) != sum(len(word["Records"]) for word in words):
        raise ValueError("words.tsv: a record stands with two words")
    for key, (_, _, row) in rows.items():
        # nagaraja2014-wiktionary:607:short is the reading with a short vowel of the same entry.
        word_of.setdefault(key, word_of.get(row[11]))
    if missing := [key for key, word in word_of.items() if word is None or key not in rows]:
        raise ValueError(f"words.tsv does not match the source files: {missing[:5]}")

    links: dict[str, list[dict]] = {stem: [] for stem in STEMS}
    donors = {form_id: [form_id, *line] for form_id, (_, *line) in KEPT.items()}

    def link(key: str, target: str, kind: str, status: str = "accepted", notes: str = "") -> None:
        if key in repeats or ids[key] == target:
            return
        links[rows[key][0]].append(dict(zip(FIELDS, (ids[key], target, kind, "1", status, SOURCE, notes, ""))) | {"key": key})

    for word in words:
        # A variant follows its main word, unless the source prints another word there.
        alone = [key for key in word["Records"] if not rows[key][2][11]]
        if word["Origin"] in ("loan", "uncertain loan"):
            donor = word["Donor"]
            if donor in own:
                donor, form = own[donor]
                if form != word["Donor_Form"]:
                    raise ValueError(f"words.tsv: {word['Donor']} is {form}, not {word['Donor_Form']}")
            elif not re.fullmatch(r"f_\w+|d?\d+\S*", donor):
                donor, line = donor_record(word)
                if donors.setdefault(donor, line) != line:
                    raise ValueError(f"words.tsv describes {word['Donor']} in two ways")
            others = [key for key in word["Records"] if rows[key][2][11] and word["Origin"] == "loan"
                      and word_of[rows[key][2][11]]["Donor"] != word["Donor"]]
            for key in alone + others:
                if rows[key][2][1].lstrip(">") != donor or word["Origin"] != "loan":
                    if word["Origin"] == "loan":
                        link(key, donor, "borrowed", "accepted", NOTES[word["Basis"]])
                    else:
                        link(key, donor, "borrowed", "uncertain", DOUBTS[word["Basis"]])
        elif word["Origin"] in ("unknown", "partly borrowed"):
            for key in alone[1:]:
                link(key, ids[alone[0]], "variant")
        else:
            raise ValueError(f"words.tsv: unknown origin {word['Origin']!r}")
    return links, donors, rows, word_of


def label(row: list[str], word: dict) -> list[str]:
    """The importer calls every word with a remark a loan and every "?" doubtful; the table knows better."""
    unreadable = any(unicodedata.category(char) == "Co" for char in row[2])
    tags = [tag for tag in row[14].split()
            if tag != "uncertain" and (tag != "loanword" or word["Origin"] != "unknown")]
    return [*row[:14], " ".join(tags + ["uncertain"] * unreadable)]


def outputs() -> dict[Path, list[list[str]]]:
    links, donors, rows, word_of = prepare()
    result = {PARAMS: sorted(donors.values())}
    for stem in STEMS:
        path = FORMS / f"etymologies/{stem}.csv"
        kept = [line for line in read(path)[1:] if line[FIELDS.index("Source")] != SOURCE] if path.exists() else []
        order = sorted(links[stem], key=lambda line: rows[line["key"]][1])
        result[path] = [FIELDS, *kept, *([line[field] for field in FIELDS] for line in order)]
    for stem in DATABASE:
        result[FORMS / f"{stem}.csv"] = [label(row, word_of[row[10]]) if row[0] == "Ni" else row
                                         for row in read(FORMS / f"{stem}.csv")]
    return result


def main() -> None:
    links, donors, _, _ = prepare()
    kinds = [(line["Kind"], line["Status"]) for lines in links.values() for line in lines]
    print({" ".join(kind): kinds.count(kind) for kind in sorted(set(kinds))}, f"{len(donors)} donor records")
    if "--install" in sys.argv[1:]:
        for path, lines in outputs().items():
            write(path, lines)


if __name__ == "__main__":
    main()
