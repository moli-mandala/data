"""Write Jambu's Kholosi list from the reviewed tables of this folder.

    uv run python data/other/forms/raw_data/kholosi_2026/import_source.py --check
    uv run python data/other/forms/raw_data/kholosi_2026/import_source.py --install
    uv run python data/other/forms/raw_data/kholosi_2026/import_source.py --link

``words.csv`` holds the words, ``sentences.csv`` the example sentences, and ``records.csv`` says for
every record of every source which word it went to. ``--install`` writes the word list, the example
texts and the redirects from the addresses of the list that this one replaced. ``--link`` writes the
etymology sidecar for the words in the column ``Linked_To``, whose origin is a word that Jambu has
from another source; the sidecar needs permanent IDs, so it can only be made after a build. The build
refuses a link to a word that has no origin itself, so such a source word gets a row in ``words.csv``.
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
STEM = "20220913-kholosi"
FORMS = ROOT / f"data/other/forms/{STEM}.csv"
TEXTS = ROOT / f"data/other/entry_texts/{STEM}.csv"
ALIASES = ROOT / "data/other/form_aliases/20261231-kholosi.csv"
LINKS = ROOT / f"data/other/forms/etymologies/{STEM}.csv"
REGISTRY = ROOT / "data/form-identities.csv"
COMPILED = ROOT / "cldf/forms.csv"
# The list that this one replaces, as it was installed until 2026.
REPLACED = HERE.parent / "kholosi_2021/source-stage-parent-delimiter-addendum/whole-proposed.csv"

OLD_LIST = "Jambu's list until 2026"
SOURCES = {
    "living-kholosi2026", "kholosi", "anonby2016kholosi", "arora2021numerals", "nourzaei2020iranica",
    "nourzaei2022kholosi", "nourzaei2024kholosi",
}
PARENTS = ("Variant_Of", "Borrowed_From", "Derived_From")
CDIAL = re.compile(r"id:\d+(-\d+)?")
CITATION = re.compile(r"([a-z0-9-]+)(?:\[([^\[\];]+)\])?")


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def replaced_rows() -> list[list[str]]:
    with REPLACED.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


def split(value: str) -> list[str]:
    return [part for part in value.split("|") if part]


# ---------------------------------------------------------------- checks


def problems(words, sentences, records) -> list[str]:
    """Everything that is wrong with the reviewed tables; empty if they can be installed."""
    found = []
    keys = {word["Key"]: word for word in words}
    if len(keys) != len(words):
        found.append(f"repeated keys: {[key for key, n in Counter(w['Key'] for w in words).items() if n > 1]}")
    known_tags = {row["Tag"] for row in read(ROOT / "cldf/tags.csv")}
    for word in words:
        name = f"{word['Key']} ({word['Form']})"
        if not word["Form"].strip() or not word["Gloss"].strip():
            found.append(f"{name}: no form or no gloss")
        for column in PARENTS:
            for parent in split(word[column]):
                if parent == word["Key"] or (parent not in keys and not CDIAL.fullmatch(parent)):
                    found.append(f"{name}: {column} names {parent}")
        if keys.get(word["Variant_Of"], {}).get("Variant_Of"):
            found.append(f"{name}: variant of a variant")
        if sum(bool(word[column]) for column in (*PARENTS, "Parameter_ID", "Linked_To")) > 1:
            found.append(f"{name}: more than one origin")
        has_origin = any(word[column] for column in ("Parameter_ID", "Borrowed_From", "Derived_From", "Linked_To"))
        if word["Language_ID"] == "Khol" and word["Origin_By"] not in (("kholosi", "Jambu") if has_origin else ("",)):
            found.append(f"{name}: who names the origin?")
        if unknown := set(word["Tags"].split()) - known_tags:
            found.append(f"{name}: unknown tags {sorted(unknown)}")
        for citation in word["Source"].split(";"):
            match = CITATION.fullmatch(citation)
            if not match or match[1] not in SOURCES:
                found.append(f"{name}: citation {citation!r}")
    for sentence in sentences:
        if not sentence["Text"] or not sentence["Translation"]:
            found.append(f"sentence without text or translation: {sentence['Records']}")
        if missing := [key for key in split(sentence["Words"]) if key not in keys]:
            found.append(f"{sentence['Records']}: no such word {missing}")

    # every record of every source is accounted for exactly once
    seen = Counter((record["Source"], record["Record"], record["Form"], record["Gloss"]) for record in records)
    if repeated := [record for record, n in seen.items() if n > 1]:
        found.append(f"records listed twice: {repeated[:5]}")
    by_source = defaultdict(dict)
    for record in records:
        by_source[record["Source"]][record["Record"]] = record
        target = keys.get(record["Key"])
        if record["Result"] == "left out":
            if record["Key"] or not record["Remark"]:
                found.append(f"left out without a reason: {record['Record']}")
        elif not target:
            found.append(f"{record['Record']}: no such word {record['Key']}")
        elif record["Result"] in ("word", "form") and (record["Result"] == "form") != bool(target["Variant_Of"]):
            found.append(f"{record['Record']}: {record['Result']} {record['Key']}")
    old = {row[10] for row in replaced_rows()}
    if old != set(by_source[OLD_LIST]):
        found.append("records.csv does not list the rows of the replaced list")
    for key in old:
        record = by_source[OLD_LIST].get(key)
        if record and (key in keys) != (record["Result"] in ("word", "form")):
            found.append(f"{key}: {record['Result']}, but the key is {'still' if key in keys else 'not'} in use")
    entries = {row["Entry"] for row in read(HERE / "living-dictionary.csv")}
    if entries != set(by_source["Kholosi Living Dictionary"]):
        found.append("records.csv does not list the entries of the Living Dictionary")
    cited = set(re.findall(r"living-kholosi2026\[entry (\w+)\]", " ".join(word["Source"] for word in words)))
    if cited != entries:
        found.append(f"entries of the Living Dictionary that no word cites: {sorted(entries - cited)}")
    numerals = {row["Number"] for row in read(HERE / "numerals-2021.csv")}
    if numerals != set(by_source["Numerals (Arora 2021)"]):
        found.append("records.csv does not list the numerals")
    list_2016 = Counter(form for row in read(HERE / "anonby-2016.csv") for form in row["Kholosi"].split(", "))
    if list_2016 != Counter(r["Form"] for r in records if r["Source"] == "Anonby and Mohebbi Bahmani 2016"):
        found.append("records.csv does not list the words of 2016")
    stories = {row["Story"] + row["Sentence"]: row for row in read(HERE / "nourzaei-2022.csv")}
    for sentence in sentences:
        place = sentence["Records"].removeprefix("nourzaei2022kholosi:")
        if place in stories and stories[place]["Text"].rstrip(".") != sentence["Text"]:
            found.append(f"{place}: the text differs from the source")
    return found


# ---------------------------------------------------------------- tables


def form_rows(words) -> list[list[str]]:
    return [
        [
            word["Language_ID"], word["Parameter_ID"], word["Form"], word["Gloss"], "", word["Phonemic"],
            word["Notes"], word["Source"], "", word["Etymology"], word["Key"], word["Variant_Of"],
            word["Borrowed_From"], word["Derived_From"], word["Tags"],
        ]
        for word in words
    ]


PLACE = re.compile(r"(?:(pp?\.|entry|sentences\.csv rows?) )?(\w+)")
MANY = {"p.": "pp.", "sentences.csv row": "sentences.csv rows"}


def joined_citation(citations: list[str]) -> str:
    """One citation for several places of one source."""
    parts = defaultdict(set)
    for citation in citations:
        source, locator = CITATION.fullmatch(citation).groups()
        label = ""
        for place in locator.split(", "):
            new_label, number = PLACE.fullmatch(place).groups()
            label = {"pp.": "p.", "sentences.csv rows": "sentences.csv row"}.get(new_label, new_label) or label
            parts[label].add(number)
    places = []
    for label, numbers in parts.items():
        order = sorted(numbers, key=lambda number: (re.sub(r"\d", "", number), int(re.sub(r"\D", "", number) or 0)))
        places.append(f"{MANY.get(label, label) if len(order) > 1 else label} {', '.join(order)}".strip())
    return f"{source}[{', '.join(places)}]"


def text_rows(words, sentences) -> list[list[str]]:
    """The example sentences of each word, one text for each source."""
    order = ["kholosi", "living-kholosi2026", "nourzaei2022kholosi"]
    examples = defaultdict(lambda: defaultdict(list))
    for sentence in sentences:
        for key in split(sentence["Words"]):
            examples[key][sentence["Source"].split("[")[0]].append(sentence)
    rows = []
    for word in words:
        for position, source in enumerate(sorted(examples[word["Key"]], key=order.index), 1):
            lines = [f"- *{s['Text']}* ‘{s['Translation']}’" for s in examples[word["Key"]][source]]
            citation = joined_citation([s["Source"] for s in examples[word["Key"]][source]])
            rows.append(["", word["Key"], str(position), "usage", "markdown", "\n".join(lines), citation])
    return rows


REASON = {
    "merged": "2026-12-31 one row for each word: this was another record of the same word.",
    "example": "2026-12-31 this was a sentence; it is now an example under the word it shows.",
}


def alias_rows(records) -> list[list[str]]:
    return [
        [record["Record"], record["Key"], REASON[record["Result"]]]
        for record in records
        if record["Source"] == OLD_LIST and record["Result"] in REASON
    ]


def link_rows(words, registry, compiled) -> list[list[str]]:
    ids = {row["Source_Key"]: row["Form_ID"] for row in registry if row["Status"] == "active" and row["Source_Key"]}
    statuses = {row["ID"]: row["Status"] for row in compiled}
    places = defaultdict(list)  # where the dictionary has a word or one of its forms
    for word in words:
        places[word["Variant_Of"] or word["Key"]] += [c for c in word["Source"].split(";") if c.startswith("kholosi[")]
    rows = []
    for word in words:
        for link in split(word["Linked_To"]):
            etymon, kind, status = link.split(":")
            if statuses.get(etymon, "unlinked") == "unlinked":
                raise ValueError(f"{word['Form']}: {etymon} is missing or has no origin, so the build refuses the link")
            source, note = "claude-opus-5-6", "Origin proposed for Jambu; the source names none."
            if word["Origin_By"] == "kholosi":
                source, note = places[word["Key"]][0], ""
            rows.append([ids[word["Key"]], etymon, kind, "1", status, source, note, ""])
    return rows


def as_text(rows, head=None) -> str:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    if head:
        writer.writerow(head)
    writer.writerows(rows)
    return stream.getvalue()


def outputs() -> dict[Path, str]:
    words, sentences, records = (read(HERE / f"{name}.csv") for name in ("words", "sentences", "records"))
    if found := problems(words, sentences, records):
        raise ValueError("\n".join(found))
    return {
        FORMS: as_text(form_rows(words)),
        TEXTS: as_text(text_rows(words, sentences),
                       ["Form_ID", "Entry_Key", "Position", "Kind", "Format", "Content", "Source"]),
        ALIASES: as_text(alias_rows(records), ["Retired_Source_Key", "Target_Source_Key", "Reason"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="compare the installed files with the reviewed tables")
    action.add_argument("--install", action="store_true", help="write the installed files")
    action.add_argument("--link", action="store_true", help="write the etymology sidecar, after a build")
    arguments = parser.parse_args()
    if arguments.link:
        head = ["Form_ID", "Etymon_ID", "Kind", "Rank", "Status", "Source", "Notes", "Pos"]
        rows = link_rows(read(HERE / "words.csv"), read(REGISTRY), read(COMPILED))
        LINKS.write_text(as_text(rows, head), encoding="utf-8")
        print(len(rows), "links")
        return
    for path, content in outputs().items():
        if arguments.install:
            path.write_text(content, encoding="utf-8")
        elif path.read_text(encoding="utf-8") != content:
            sys.exit(f"{path.relative_to(ROOT)} differs from the reviewed tables")
        print(path.relative_to(ROOT), content.count("\n"), "lines")


if __name__ == "__main__":
    main()
