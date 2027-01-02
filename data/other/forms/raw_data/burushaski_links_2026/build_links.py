#!/usr/bin/env python3
"""Lead Burushaski words to the words they belong to or come from.

Three reviewed tables, one line for each word; README.md says how they were made:

``words.tsv``   words of the other Burushaski sources that Berger's dictionary has too (``variant``), what is
                formed from one of its words (``derived``) and compounds and phrases of several, in order
                (``component``).  ``Berger`` has keys of ``../berger_reading_2026/reading.csv``, or of
                another source where Berger lacks the word.  ``Word`` is the word's own key, or its address
                where its source gives none (the survey of 1992).
``second-look.tsv``  the same for words of the older sources that had no link until Lorimer's Yasin vocabulary
                was there to compare.
``loans.tsv``   loanwords of Berger's, Yoshioka's, Sunny's, Munshi's, Biddulph's, Lorimer's, Zarubin's and Hayward's
                books and of the survey of 1992, and the foreign words they come from: a word that Jambu has (``f_…``), one
                that no release has yet by its key (``NEIGHBOURS``), a record that came with another source
                (``loan-munda-…``) or one of its own (``loan-bur-…``), which cites ``Donor_Source`` or else the
                page of the loanword.  A line without a foreign word says in ``Note`` why.

    python3 data/other/forms/raw_data/burushaski_links_2026/build_links.py [--install]

The script stops when a word or its counterpart no longer has the form and meaning that the table gives.
With ``--install`` it writes the links into ``data/other/forms/etymologies/``, where links that come from
elsewhere stay, and the records of foreign words into ``data/other/params/``.  Offline; nothing here
touches ``cldf/``.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))

from assign_form_ids import fingerprint, mint_id  # noqa: E402
from etymology_assignments import read_assignments, write_file  # noqa: E402
from source_files import legacy_prefix_files  # noqa: E402

FORMS = ROOT / "data/other/forms"
BERGER = ("20260726-berger-auto", "20220930-berger")
YOSHIOKA = "20260726-yoshioka-eastern-burushaski"
# Sources that no release has yet, so that the registry does not know their words.
NEW = ("20270101-sunny-yasin", "20270101-munshi-srinagar", "20270101-biddulph-nager", "20270101-lorimer-yasin",
       "20270101-zarubin-yasin", "20270102-hayward-dardistan")
# Words of other languages that no release has yet and that loans come from: Platts's Urdu dictionary, McGregor's
# Hindi and Steingass's Persian one, and the Shina and Khowar lists of Biddulph and Hayward, which share words with
# their Burushaski lists that Berger lacks.
NEIGHBOURS = (("20261231-platts-urdu", "H"), ("20261231-platts-urdu-persoarabic", "H"), ("20261231-mcgregor-hindi", "H"),
              ("20270101-steingass-persian", "Pers"), ("20270101-biddulph-hindukush", "Sh"), ("20270101-biddulph-hindukush", "Kho"),
              ("20270102-hayward-dardistan", "Sh"))
# The survey of 1992, whose words have no keys.
SURVEY = ("20230416-northern", "backstrom1992")
DONORS = ROOT / "data/other/params/20270101-burushaski-loan-donors.csv"
# Records there to which only words of other languages lead.  Burushaski loans led to the Persian ones before Jambu had
# Steingass's dictionary, and words of Kittel's Kannada dictionary, the Telugu basket makers' vocabulary and Thalho's Balochi
# and Sindhi list from Gadap do so still.  The Turki word is the source of a Wakhi and a Shughni word of Hayward's.
KEPT = (
    ("loan-bur-pers-haivan", "Pers", "haivān", "animal, brute", "steingass1892[p. 436]"),
    ("loan-bur-pers-kaman", "Pers", "kamān", "bow", "steingass1892[p. 1047]"),
    ("loan-bur-pers-mihr", "Pers", "mihr", "love, affection", "steingass1892[p. 1353]"),
    ("loan-bur-pers-pos", "Pers", "pōś", "covering, mantle, garment", "steingass1892[p. 260]"),
    ("loan-bur-pers-surnay", "Pers", "surnāy", "", "berger-auto[p. 386]"),
    ("loan-bur-pers-tas", "Pers", "tās", "cup, goblet", "steingass1892[p. 806]"),
    ("loan-bur-pers-xanjar", "Pers", "xanjar", "dagger", "steingass1892[p. 476]"),
    ("loan-bur-turkic-milteq", "TurkicUnspec", "milteq", "gun, musket", "shaw1880[p. 182]"),
)
SOURCE = "jambu2026burushaski-words"
# The version of Claude that worked the links out (data/cognate-sets/README.md).  Those of the first round,
# which lead the words of the older sources to Berger's, were made before versions were named.
CLAUDE = "claude-opus-5-6"


def read(path: Path, **options) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, **options))


@lru_cache(maxsize=1)
def registry() -> dict[str, dict[str, str]]:
    return {line["Form_ID"]: line for line in read(ROOT / "data/form-identities.csv") if line["Status"] == "active"}


@lru_cache(maxsize=None)
def rows(stem: str, language: str = "Bur") -> dict[str, tuple[str, str, str, str, str]]:
    """The words that a source file has of a language, by key: address, form, meaning, the file, the page."""
    known = {line["Source_Key"]: line["Form_ID"] for line in registry().values() if line["Language_ID"] == language}
    prefix = {Path(file).stem: prefix for prefix, file in legacy_prefix_files().items()}.get(stem, stem)
    result = {}
    with (FORMS / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
        for number, row in enumerate(csv.reader(stream)):
            if row[0] != language:
                continue
            # A word that no release has yet: the address that the build will give the row.
            address = known.get(row[10]) or mint_id(fingerprint({}, row[10]), f"{prefix}-{number}", set())
            result[row[10]] = (address, row[2], row[3], stem, row[7])
    return result


@lru_cache(maxsize=1)
def berger() -> dict[str, tuple[str, str, str, str, str]]:
    return rows(BERGER[0]) | rows(BERGER[1])


@lru_cache(maxsize=1)
def records() -> dict[str, tuple[str, str, str]]:
    """The records of foreign words that other sources brought: language, form, meaning."""
    result = {}
    for path in sorted(DONORS.parent.glob("*.csv")):
        if path != DONORS:
            with path.open(encoding="utf-8", newline="") as stream:
                result |= {row[0]: (row[1], row[2], row[3]) for row in csv.reader(stream)}
    return result


@lru_cache(maxsize=1)
def neighbours() -> dict[str, tuple[str, str, str, str]]:
    """The words of NEIGHBOURS by key: address, language, form, meaning."""
    return {key: (word[0], language, *word[1:3]) for stem, language in NEIGHBOURS for key, word in rows(stem, language).items()}


@lru_cache(maxsize=1)
def words() -> dict[str, tuple[str, str, str]]:
    """Every Burushaski word of the database by its key: address, form, meaning."""
    result = {line["Source_Key"] or line["Form_ID"]: (line["Form_ID"], line["Original"], line["Gloss"])
              for line in registry().values() if line["Language_ID"] == "Bur"}
    for stem in (*BERGER, *NEW):
        result |= {key: word[:3] for key, word in rows(stem).items()}
    return result


# Words that were corrected in their source (2027-01-01): a registry from before the rebuild still has these readings.
OLD_READINGS = {
    ("f_dppimruckfxxw", "dɪl", "oil (cooking); beat!"), ("f_hbgd6djx3jfb6", "dɪl", "oil (cooking); beat!"),
    ("zoller2023:18.7.13:p962:71:span9:lect1:form1", "ćak ́-t-", "to hack, chop up, knock s.th. to pieces"),
    ("bashir:donor:Bur:9e507b060d", "cf. hisk", "wrist"),
    ("bashir:donor:Bur:e875ea7250", "blʋš", "slowly, softly, quietly"),
}


def check(table: str, line: dict[str, str], seen: set[str]) -> None:
    _, form, gloss = words()[line["Word"]]
    current = (form, gloss) == (line["Form"], line["Gloss"]) or (line["Word"], form, gloss) in OLD_READINGS
    if not current or line["Word"] in seen:
        raise ValueError(f"{table}: {line['Word']} is {form} ‘{gloss}’ in its source, or stands twice")
    seen.add(line["Word"])


def credit(page: str, named: bool) -> str:
    """Who stands behind a link: this package, the page of the book behind it, and the version of Claude."""
    return ";".join(filter(None, (SOURCE, page, CLAUDE if named else "")))


def assignment(address: str, target: str, kind: str, line: dict[str, str], source: str, place: str = "") -> dict:
    return {"Form_ID": address, "Etymon_ID": target, "Kind": kind, "Rank": "1", "Status": line["Status"],
            "Source": source, "Notes": line["Note"], "Pos": place}


def links() -> dict[str, list[dict]]:
    """The links of words.tsv and second-look.tsv, by source file."""
    known, result, seen = words(), {}, set()
    for table in ("words.tsv", "second-look.tsv"):
        for line in read(HERE / table, delimiter="\t"):
            check(table, line, seen)
            targets = [known[key] for key in line["Berger"].split(" + ")]
            if " + ".join(target[1] for target in targets) != line["Berger_Form"]:
                raise ValueError(f"{table}: {line['Berger']} is {[target[1] for target in targets]}")
            if (line["Kind"] == "component") != (len(targets) > 1) or (line["Status"] == "uncertain") != bool(line["Note"]):
                raise ValueError(f"{table}: {line['Word']}: only a compound has parts, only a doubt has a reason")
            # What a word of Berger's own is formed from, the dictionary says itself.
            page = berger()[line["Word"]][4] if line["Source"] in BERGER else ""
            source = credit(page, named=table == "second-look.tsv" or line["Source"] in NEW)
            result.setdefault(line["Source"], []).extend(
                assignment(known[line["Word"]][0], target[0], line["Kind"], line, source,
                           str(place) if line["Kind"] == "component" else "")
                for place, target in enumerate(targets, 1)
            )
    return result


def loans() -> tuple[dict[str, list[dict]], list[list[str]]]:
    """The links of loans.tsv, by source file, and the records of the foreign words that Jambu lacks."""
    result, donors, seen = {}, {}, set()
    borrowers = {key: word for stem in (*BERGER, YOSHIOKA, *NEW) for key, word in rows(stem).items()}
    borrowers |= {line["Form_ID"]: (line["Form_ID"], line["Original"], line["Gloss"], SURVEY[0], "")
                  for line in registry().values() if line["Language_ID"] == "Bur" and line["Source"] == SURVEY[1]}
    for line in read(HERE / "loans.tsv", delimiter="\t"):
        check("loans.tsv", line, seen)
        address, _, _, stem, page = borrowers[line["Word"]]
        page = page.split(";")[0]  # Yoshioka's words also cite the books that Yoshioka compares
        donor = line["Donor"]
        record = (line["Donor_Language"], line["Donor_Form"], line["Donor_Gloss"])
        if not donor:
            if not line["Note"] or any(record):
                raise ValueError(f"loans.tsv: {line['Word']} has no foreign word and no reason")
            continue
        if donor.startswith("loan-bur-"):
            if donors.setdefault(donor, [donor, *record, line["Donor_Source"] or page])[1:4] != list(record):
                raise ValueError(f"loans.tsv: two records are called {donor}")
        else:
            found = registry().get(donor)
            known = (neighbours()[donor][1:] if donor in neighbours()
                     else (found["Language_ID"], found["Original"], found["Gloss"]) if found else records()[donor])
            if record != known:
                raise ValueError(f"loans.tsv: {donor} is {known}")
            donor = neighbours()[donor][0] if donor in neighbours() else donor
        if line["Status"] == "uncertain" and not line["Note"]:
            raise ValueError(f"loans.tsv: {line['Word']}: a doubt needs its reason")
        result.setdefault(stem, []).append(assignment(address, donor, "borrowed", line, credit(page, named=True)))
    return result, sorted([*donors.values(), *map(list, KEPT)])


def in_place(before: list[dict], lines: list[dict]) -> list[dict]:
    """The lines in the order of the file as it is; a word that it lacks follows the one before it in ``lines``."""
    places: dict[tuple[str, ...], int] = {}
    for number, line in enumerate(before):
        places.setdefault(tuple(line.values()), number)
        places.setdefault((line["Form_ID"],), number)
    placed, last = [], -1
    for line in lines:
        last = places.get(tuple(line.values()), places.get((line["Form_ID"],), last))
        placed.append((last, line))
    return [line for _, line in sorted(placed, key=lambda pair: pair[0])]


def main() -> None:
    borrowed, donors = loans()
    result = links()
    for stem, own in borrowed.items():
        result.setdefault(stem, []).extend(own)
    install = "--install" in sys.argv[1:]
    for stem, own in result.items():
        print(stem, dict(Counter(line["Kind"] for line in own)))
        if install:
            path = FORMS / f"etymologies/{stem}.csv"
            before = read_assignments([path])
            others = [line for line in before if not line["Source"].startswith(SOURCE)]
            if twice := {line["Form_ID"] for line in own} & {line["Form_ID"] for line in others}:
                raise ValueError(f"{path.name} already links {sorted(twice)}")
            if Counter(tuple(line.values()) for line in before) != Counter(tuple(line.values()) for line in [*others, *own]):
                write_file(path, in_place(before, [*others, *own]))  # a file that only other lines have moved in stays as it is
    print(len(donors), "records of foreign words")
    if install:
        with DONORS.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(donors)


if __name__ == "__main__":
    main()
