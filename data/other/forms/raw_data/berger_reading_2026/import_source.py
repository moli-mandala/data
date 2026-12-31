#!/usr/bin/env python3
"""Install the December 2026 reading of Berger's Burushaski dictionary (1998, part III).

``reading.csv`` is the reading itself: one line for each headword, each second form, each irregular
plural and each Yasin form that Berger cites.  Correct a word there and run

    python data/other/forms/raw_data/berger_reading_2026/import_source.py --install

which writes the two source files, both alias files and, with them, the Hunza--Yasin sets of
``data/burushaski_cognates.csv``.  Without ``--install`` nothing is written; ``--sample SEED``
prints twenty entries beside the text of the scan.  README.md describes the columns.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))

READING = HERE / "reading.csv"
RETIRED = HERE / "retired.csv"
DICTIONARY = ROOT / "data/other/forms/20260726-berger-auto.csv"
HAND_ENTERED = ROOT / "data/other/forms/20220930-berger.csv"
ALIASES = ROOT / "data/other/form_aliases/20261231-berger-reading.csv"
SEPTEMBER_ALIASES = ROOT / "data/other/form_aliases/20260914-berger.csv"
CATALOG = ROOT / "data/burushaski_cognates.csv"
FORMER_SETS = HERE / "former-sets.csv"

DIALECTS = {
    "HZ": "dialect:Bur:Berger-HZ:Hunza",
    "NG": "dialect:Bur:Berger-NG:Nager",
    "NH": "dialect:Bur:Berger-NH:NH",
    "YS": "dialect:Bur:Berger-YS:Yasin",
}
ALIAS_FIELDS = ["Retired_Source_Key", "Target_Source_Key", "Reason"]

# The words that were typed by hand in 2022 stay in their own file, in its order.
HAND_KEYS = """
berger-entry-27 berger-entry-40 berger-entry-43 berger-entry-52 berger-entry-57 berger-entry-58
berger-entry-58-dialect-1 berger-entry-69 berger-entry-78 berger-entry-87 berger-entry-117
berger-entry-166 berger-entry-189 berger-entry-204-dialect-1 berger-entry-289 berger-entry-310
berger-entry-311 berger-entry-323 berger-entry-328 berger-entry-333 berger-entry-334
berger-entry-334-dialect-1 berger-entry-347 berger-entry-359 berger-entry-364 berger-entry-386
berger:gold:cdial9237:biedo berger:gold:cdial11225:baidaar berger:gold:cdial8431:bakor
berger-entry-441 berger:gold:cdial9408:bala berger:gold:cdial6658:balaac-man
berger:gold:cdial11406:balan-man berger:gold:cdial11406:balanees-man
berger:gold:cdial9166:balando berger-entry-450 berger-entry-450-dialect-1
""".split()


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def notes(entry: dict[str, str], by_key: dict[str, dict[str, str]]) -> str:
    """What Berger says of the word itself, in English."""
    said = []
    if entry["plural"]:
        # Where the word itself is a plural, the ending after it makes what Berger calls "D.pl.".
        double = "pl" in entry["number"].split() and not re.search("double|like the", entry["plural"])
        name = "Plural stem" if "verb" in entry["pos"].split() else "Double plural" if double else "Plural"
        said.append(f"{name}: {entry['plural']}.")
    if entry["stem"]:
        said.append(f"Present stem: {entry['stem']}.")
    if entry["article"]:
        said.append(f"Berger gives it under {by_key[entry['article']]['form']}.")
    if entry["base"] and entry["turner"]:
        # One word cannot hang on Turner's entry and on its base at once.
        said.append(f"Derived from {by_key[entry['base']]['form']}.")
    authority = entry["authority"]
    if authority.startswith("marked "):
        said.append(f"Berger marks this form {authority.split()[1]}.")
    elif authority:
        said.append(f"Berger has this form from {authority}.")
    if entry["doubt"]:
        said.append("The accent or a dot of this word is not certain in the text of the scan.")
    return " ".join(said)


def tags(entry: dict[str, str], loans: set[str]) -> str:
    found = entry["pos"].split() + entry["number"].split()
    found += ["Burushaski-class-" + name for name in entry["classes"].split()]
    found += [DIALECTS[name] for name in entry["dialects"].split()]
    if entry["kind"] != "entry":
        found.append("alternate")
    if entry["base"]:
        found.append("derived")
    if (entry["of"] or entry["key"]) in loans:
        found.append("loanword")
    if entry["doubt"]:
        found.append("uncertain")
    return " ".join(found)


def source_rows(reading: list[dict[str, str]]) -> tuple[list[list[str]], list[list[str]]]:
    """The rows of the dictionary file and of the hand-entered file."""
    by_key = {entry["key"]: entry for entry in reading}
    if len(by_key) != len(reading):
        raise ValueError("a key stands twice in reading.csv")
    loans = {entry["key"] for entry in reading if entry["loan"]}
    rows = {}
    for entry in reading:
        of, base = entry["of"], entry["base"]
        if (entry["kind"] == "entry") == bool(of) or (of and base):
            raise ValueError(f"{entry['key']}: a second form belongs to one word, a headword to none")
        if of and (by_key[of]["of"] or entry["turner"]):
            raise ValueError(f"{entry['key']}: hangs on a second form, or has a Turner number of its own")
        if not entry["form"] or not entry["gloss"]:
            raise ValueError(f"{entry['key']}: no form or no meaning")
        source = "berger" if entry["key"] in HAND_KEYS else "berger-auto"
        rows[entry["key"]] = [
            "Bur", entry["turner"], entry["form"], entry["gloss"], "", "", notes(entry, by_key),
            f"{source}[p. {entry['page']}]", "", entry["etymology"], entry["key"], of, "",
            "" if entry["turner"] else base, tags(entry, loans),
        ]
    return (
        [row for key, row in rows.items() if key not in HAND_KEYS],
        [rows[key] for key in HAND_KEYS],
    )


def follow(key: str, retired: dict[str, str]) -> str:
    seen = set()
    while key in retired:
        if key in seen:
            raise ValueError(f"redirects of {key} go in a circle")
        seen.add(key)
        key = retired[key]
    return key


def alias_rows(
    reading: list[dict[str, str]], sets: list[dict[str, str]]
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Redirects for the words that this reading drops, and the September ones, led on to words
    that are still there.  A set that is gone leads to the set or the word its headword is in now."""
    keys = {entry["key"] for entry in reading}
    retired = {row["retired_key"]: row["target_key"] for row in read(RETIRED)}
    new = [
        {"Retired_Source_Key": row["retired_key"], "Target_Source_Key": row["target_key"],
         "Reason": f"2026-12-31 new reading of Berger 1998: {row['reason']}."}
        for row in read(RETIRED)
    ]
    in_set = {key: row["Set_ID"] for row in sets for key in row["Evidence_Keys"].split("|")}
    present = {row["Set_ID"] for row in sets}
    for row in read(FORMER_SETS):
        if row["Set_ID"] in present:
            continue
        word = follow(row["Head_Key"], retired)
        target = f"proto-burushaski:{in_set[word]}" if word in in_set else word
        new.append({
            "Retired_Source_Key": f"proto-burushaski:{row['Set_ID']}", "Target_Source_Key": target,
            "Reason": "2026-12-31 new reading of Berger 1998: "
                      + ("the same word is in this set." if word in in_set else
                         "the word is a loan or a derived word, or Berger gives no Yasin form of it."),
        })
    september = [
        {**row, "Target_Source_Key": follow(row["Target_Source_Key"], retired)}
        for row in read(SEPTEMBER_ALIASES)
    ]
    for row in [*new, *september]:
        target = row["Target_Source_Key"]
        if target not in keys and target.removeprefix("proto-burushaski:") not in present:
            raise ValueError(f"{row['Retired_Source_Key']}: leads to the missing word {target}")
        if row["Retired_Source_Key"] in keys:
            raise ValueError(f"{row['Retired_Source_Key']}: is retired and present at once")
    return sorted(new, key=lambda row: row["Retired_Source_Key"]), september


def name_sets(sets: list[dict[str, str]]) -> list[dict[str, str]]:
    """A set is named after its headword.  Where that name belonged to the set of another word before,
    as in seven cases, it gets a new one, so that the old address does not lead to the wrong word."""
    retired = {row["retired_key"]: row["target_key"] for row in read(RETIRED)}
    former = {row["Set_ID"]: follow(row["Head_Key"], retired) for row in read(FORMER_SETS)}
    return [
        {**row, "Set_ID": row["Set_ID"] + "-2026"}
        if row["Set_ID"] in former and former[row["Set_ID"]] not in row["Evidence_Keys"].split("|") else row
        for row in sets
    ]


def write_rows(path: Path, rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(rows)


def write_dicts(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def install() -> None:
    import burushaski_cognates

    reading = read(READING)
    dictionary, hand_entered = source_rows(reading)
    write_rows(DICTIONARY, dictionary)
    write_rows(HAND_ENTERED, hand_entered)
    others = [row for row in read(CATALOG) if not row["Set_ID"].startswith("berger-")]
    sets = sorted(name_sets(burushaski_cognates.berger_sets()) + others, key=lambda row: row["Set_ID"])
    burushaski_cognates.write_catalog(sets, CATALOG)
    new, september = alias_rows(reading, sets)
    write_dicts(ALIASES, new, ALIAS_FIELDS)
    write_dicts(SEPTEMBER_ALIASES, september, ALIAS_FIELDS)
    berger_sets = sum(row["Set_ID"].startswith("berger-") for row in sets)
    print(f"{len(dictionary)} + {len(hand_entered)} words, {berger_sets} sets with a Yasin form, "
          f"{len(new)} new and {len(september)} earlier redirects")


def scan_text(entry: dict[str, str], pages: dict[int, dict], cleanup) -> str:
    """The lines of the scan's text from the headword on, as the September package keeps them."""
    page = pages[int(entry["pdf_page"])]
    centers = cleanup.repair.column_starts(page)
    half = 2 * (int(entry["page"]) % 2)  # the odd page is the right half of the scan
    column = half + int(entry["column"]) - 1
    top = int(entry["top"])
    lines = [
        line["text"] for line in sorted(page["lines"], key=lambda line: line["top"])
        if cleanup.repair.column(line["left"], centers) == column and top - 5 <= line["top"] <= top + 420
    ]
    return " / ".join(lines)


def sample(seed: int, size: int = 20) -> list[tuple[dict[str, str], str]]:
    sys.path.insert(0, str(HERE.parent))
    import berger_cleanup

    pages = {page["pdf_page"]: page for page in berger_cleanup.load_pages(berger_cleanup.CACHE_DIR)}
    entries = [entry for entry in read(READING) if entry["kind"] == "entry"]
    chosen = random.Random(seed).sample(entries, size)
    return [(entry, scan_text(entry, pages, berger_cleanup)) for entry in chosen]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--install", action="store_true", help="write the source files, aliases and sets")
    parser.add_argument("--sample", type=int, metavar="SEED", help="print twenty entries beside the scan's text")
    args = parser.parse_args()
    if args.install:
        install()
    elif args.sample is not None:
        for entry, text in sample(args.sample):
            print(f"{entry['key']} | {entry['form']} | {entry['gloss']} | {entry['dialects']} "
                  f"| {entry['plural']} | {entry['etymology']}\n    p. {entry['page']}: {text}\n")
    else:
        dictionary, hand_entered = source_rows(read(READING))
        print(f"{len(dictionary)} + {len(hand_entered)} words; nothing written (use --install)")


if __name__ == "__main__":
    main()
