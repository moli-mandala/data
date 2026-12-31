#!/usr/bin/env python3
"""Install Maniku's *A Concise Etymological Vocabulary of Dhivehi Language* (2000).

    uv run python data/other/forms/raw_data/maniku_dhivehi_2000/import_source.py            # dry run
    uv run python data/other/forms/raw_data/maniku_dhivehi_2000/import_source.py --install
    uv run python data/other/forms/raw_data/maniku_dhivehi_2000/import_source.py --sample SEED

``parse_entries.py`` reads the 2,231 entries of the digital edition (``source_entries.csv``) with
the corrections of ``corrections.csv``.  This script turns them into rows with the decisions of
five tables that are kept by hand beside it:

* ``glosses.csv``     meanings whose wording cannot be divided by rule into gloss and remark;
* ``note_forms.csv``  forms in notes that ``parse_entries`` cannot read by rule, among them all words
  that have a meaning of their own, with the entries of their parts if they are compounds;
* ``components.csv``  entries that the author explains as a compound of other entries;
* ``links.csv``       the CDIAL entry of a word, or the candidates that were not accepted;
* ``loans.csv``       further loanwords, with the donor word where the source names one.

An entry gives one row, one more for each variant and each other word in its notes, and one for a
named donor word.  Every line of the five tables has to fit an entry, and every word of an entry has
to end up in one of its rows; otherwise the script stops.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(HERE))

import parse_entries as parse  # noqa: E402

SOURCE = "maniku2000"
STEM = "20261231-maniku-dhivehi"
FORMS = ROOT / f"data/other/forms/{STEM}.csv"
AUDIT = HERE / "audit.csv"

FORM_FIELDS = [
    "Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source",
    "Cognateset", "Etymology", "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key",
    "Derivation_Parent_Keys", "Tags",
]
AUDIT_FIELDS = [
    "Entry_Key", "Kind", "Status", "Page", "Entry", "Printed_Thaana", "Printed_Latin",
    "Printed_Label", "Printed_Text", "Corrections", "Language_ID", "Form", "Phonemic", "Gloss",
    "Tags", "Relation", "CDIAL", "Basis", "Candidates", "Parents", "Reason",
]

# Region codes of parse_entries.REGIONS -> the code and the name in cldf/dialects.csv
DIALECTS = {
    "add": ("add", "Addu"), "fuv": ("fuv", "Fuvahmulah"), "huv": ("huv", "Huvadhu"),
    "min": ("dhivehi_minicoy", "Minicoy"), "had": ("dhivehi_hadhdhunmathi", "Hadhdhunmathi"),
    "kol": ("dhivehi_kolhumadulu", "Kolhumadulu"), "mul": ("dhivehi_mulaku", "Mulaku"),
    "thi": ("dhivehi_thiladhunmathi", "Thiladhunmathi"), "fel": ("dhivehi_felidhu", "Felidhu"),
    "lha": ("dhivehi_lhaviyani", "Lhaviyani"),
    "maa": ("dhivehi_south_maalhosmadulu", "South Maalhosmadulu"),
}
LANGUAGE_NAMES = {"Urd": "Urdu", "Hind": "Hindi", "Pers": "Persian", "Ar": "Arabic",
                  "Eng": "English", "Port": "Portuguese", "Tam": "Tamil"}


def dialect_tag(region: str) -> str:
    code, name = DIALECTS[region]
    return f"dialect:Md:{code}:{quote(name)}"


# ---------------------------------------------------------------------------------- meanings

_NUMBER_WORD = (
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|nought|half|quarter)"
)
_NUMERAL = re.compile(rf"{_NUMBER_WORD}(?:(?: and a |[- ]){_NUMBER_WORD})*(?=$|[;,.]| \()", re.I)

_OTHER_NUMERALS = ("lakka", "laksh'a", "sumeh")      # a hundred thousand; zero

# Words that keep their capital at the beginning of a meaning.
PROPER = set("""
    Azadirachta Bo Buddhist China Christian Circassian Dhivehi Dutchman Equus Eugenia European
    Friday Gallicrex God I Indian Java Jew's Malabar Malay Maldivian Monday Negro Piper
    Plantagonaceae Saturday Sri Sultan Sultan's Sunday Thursday Tringa Tuesday Wednesday
""".split())
# Ordinary words that the source capitalises inside a meaning, mostly in names of plants.
_COMMON = re.compile(r"\b(?:" + "|".join(r"""
    Agal Almond Aloewood Apple Banyan Basil Beach Chebulic Class Climbing Coral Deodar Dolor Dusky
    East Family Fanditha Flower Foreign Genus Glory Grass Hair Henna Jasmine Jujube Lily Margosa
    Monsoon Morning Mulberry Myrobalan Neem Nut Occident Orange Order Papaw Papaya Peacock Poon
    Potato Puller Pumpkin Rambutan Replica Sandarac Screwpine Screw-pine Sea Sedge Shearwater Soft
    Stone Suborder Sweet Sweetheart Thorn Tree Triton West Wood Ylang (?<=Sea\s)Hibiscus
    (?<=Tanner's\s)Cassia
""".split()) + r")\b(?![\w'])(?! [a-z]+\))")

# Sentences of a definition that say something about the word or the thing and do not state a
# meaning.  They go to the notes.
_REMARK = re.compile(
    r"(?:In (?:the old|the archaic|later|that)|As an? (?:adjective|singular)|Archaic forms? |"
    r"The panegyric|It |This |Now |Originally |When |Similarly |Also (?:called|prefix)|"
    r"The person |If bothered|But it |They may|Sometimes |Playing this|Bodu-kekuri|e\. g\.)")
_BRACKETED_REMARK = re.compile(
    r"\s*\(((?:[Tt]his (?:comes|type|word|office)|Now this|Their |Pre-Islamic|Used in the|"
    r"not an? (?:very )?respect|derogatory|See )[^()]*)\)")
_QUOD_VIDE = re.compile(r"\s*\(\s*q+\s?\.\s?v\s?\.?\s*\)|\s*\(q\.?\)")
_LABEL = r"(?:n|v|adj|adv)"
_INNER_LABEL = re.compile(
    rf"[,;.]*\s+(?:\((?P<b>{_LABEL}|arch)\.?\)|(?P<l>{_LABEL}(?: & {_LABEL})?)\.)\s+(?=[A-Za-z])")


def lower_first(text: str) -> str:
    match = re.match(r"((?:\([a-z&. ]+\) )?[(“\"'‘]*)([A-Za-z][\w'’-]*)", text)
    if not match or match[2] in PROPER or (len(match[2]) > 1 and match[2].isupper()):
        return text
    word = match[2][0].lower() + match[2][1:]
    return match[1] + word + text[match.end():]


def sentences(text: str) -> list[str]:
    """Split at full stops, but not inside brackets."""
    out, depth, start = [], 0, 0
    for match in re.finditer(r"[()]|(?<=[.?!])\s+(?=[A-Z(“\"'])", text):
        if match[0] in "()":
            depth = max(0, depth + (1 if match[0] == "(" else -1))
        elif not depth:
            out.append(text[start:match.start()].strip())
            start = match.end()
    return [*out, text[start:].strip()]


def clean_meaning(definition: str) -> tuple[str, list[str], list[str]]:
    """Divide a definition into the gloss, the remarks that belong in the notes, and the tags of
    the labels inside it (``dimness. adj. dark`` -> ``dimness; (adj.) dark``)."""
    tags: list[str] = []

    def inner_label(match: re.Match) -> str:
        if match["b"] == "arch":
            return ". (archaic) "
        label = (match["l"] or match["b"]).replace(" &", ". &") + "."
        tags.extend(parse.label_tags(label))
        return f". ({label}) "

    remarks = [match[1].strip() for match in _BRACKETED_REMARK.finditer(definition)]
    text = _QUOD_VIDE.sub("", _BRACKETED_REMARK.sub("", definition))
    text = re.sub(r"\.\s*;", ";", re.sub(r"\s+(?=[,;])", "", text))
    text = _INNER_LABEL.sub(inner_label, text)
    parts = []
    for sentence in sentences(text):
        if parts and _REMARK.match(sentence):
            remarks.append(sentence)
        elif sentence.strip(" .;,:"):
            parts.append(sentence)
    gloss = ""
    for part in parts:
        part = re.sub(r"^[Nn]umber (?=\w)|^The number (?=\w)", "", part)
        part = lower_first(re.sub(r"(?<!etc)(?<![.?!])\.$", "", part.strip(" ;,:")).strip(" ;,:"))
        if gloss:
            gloss += " " if gloss[-1] in "?!" or re.fullmatch(r"\([^()]*\)", part) else "; "
        gloss += _COMMON.sub(lambda match: match[0].lower(), part)
    return gloss, remarks, tags


# ------------------------------------------------------------------------------------- notes

_REGISTER = ("archaic", "colloquial")
_PARADIGM = {"Vr": "verbal root", "Pr": "present", "Ft": "future", "F": "future", "Pt": "past"}


def write_out(sentence: str) -> str:
    """Write out the four abbreviations of the verb paradigms."""
    if not re.search(r"\b(?:Vr|Pr|Pt|Ft)\.", sentence):
        return sentence
    sentence = re.sub(r"[.,;]\s*(?=(?:Pr|Ft?|Pt)\.\s*[-a-z])", ", ", sentence)
    sentence = re.sub(r"\b(Vr|Pr|Ft?|Pt)\.\s*(?=[-a-z])", lambda m: _PARADIGM[m[1]] + " ", sentence)
    if re.search(r"\b(?:Vr|Pr|Pt|Ft)\.", sentence):
        raise ValueError(f"unread verb paradigm: {sentence!r}")
    return sentence


def as_sentence(text: str) -> str:
    text = " ".join(text.split())
    text = text[:1].upper() + text[1:]
    return text if text[-1:] in ".?!" else text + "."


def shown_label(label: str) -> str:
    """The label of one numbered meaning as it is shown in the gloss: ``(adj., archaic) ``."""
    shown = " & ".join(re.findall(r"\b(?:n|v|adj|adv|prep)\.", label))
    if "(arch)" in label:
        shown = f"{shown}, archaic" if shown else "archaic"
    return f"({shown}) " if shown else ""


# ----------------------------------------------------------------------------- tables and rows

class Decisions:
    """The tables kept by hand.  A line is handed out once, so that ``unused`` finds misfits."""

    COLUMNS = {
        "glosses.csv": ("Key", "Sense"), "note_forms.csv": ("Key", "Sentence"),
        "components.csv": ("Key",), "links.csv": ("Key",), "loans.csv": ("Key",),
    }

    def __init__(self) -> None:
        self.tables: dict[str, dict[tuple, list[dict[str, str]]]] = {}
        for name, columns in self.COLUMNS.items():
            table = self.tables[name] = defaultdict(list)
            for row in parse.read_rows(name):
                table[tuple(row[column] for column in columns)].append(row)

    def take(self, name: str, *key: str) -> list[dict[str, str]]:
        return self.tables[name].pop(key, [])

    def one(self, name: str, *key: str) -> dict[str, str]:
        rows = self.take(name, *key)
        if len(rows) > 1:
            raise ValueError(f"{name}: {key} occurs {len(rows)} times")
        return rows[0] if rows else defaultdict(str)

    def sentences(self, key: str) -> list[str]:
        return [sentence for entry, sentence in self.tables["note_forms.csv"] if entry == key]

    def unused(self) -> list[str]:
        return [f"{name}: {', '.join(key)}" for name, table in self.tables.items() for key in table]


def read_sentence(key: str, sentence: str, decisions: Decisions):
    """Read one sentence of a note.

    Returns the forms that it gives, the regions to which it restricts the headword, and whether
    the notes of the headword still need it.  They do not when all it says is told by variants.
    """
    rows = decisions.take("note_forms.csv", key, sentence)
    if not rows:
        kind, forms, regions = parse.read_note(sentence)
        if kind == "unread":
            raise ValueError(f"{key}: enter this sentence in note_forms.csv: {sentence!r}")
        return forms, regions, not forms
    forms = [
        parse.NoteForm(row["Form"], tuple(row["Regions"].split()), row["Kind"],
                       tuple(row["Tags"].split()), row["Gloss"], sentence, row["CDIAL"],
                       row["Parts"])
        for row in rows
    ]
    regions = tuple(code for form in forms if form.relation == "headword" for code in form.regions)
    needed = any(form.relation != "variant" for form in forms)
    return forms, regions, needed


def join_tags(*groups) -> str:
    return " ".join(dict.fromkeys(tag for group in groups for tag in group))


def phonemes_of(form: str, model: str) -> str:
    """Phonemes of a form printed only in Latin letters, where final ``h`` is ambiguous: it has the
    value that it has in ``model``, the headword or the last part of a compound."""
    phonemes = parse.latin_to_phonemes(form)
    if phonemes.endswith("ʔ") and model[-1:] in "ʂh":
        phonemes = phonemes[:-1] + model[-1]
    return phonemes


def entry_rows(entry: parse.Entry, decisions: Decisions,
               phonemes: dict[str, str]) -> tuple[list[dict], list[dict]]:
    """The rows of one entry and the audit lines for them.  ``phonemes`` has those of every
    headword."""
    several = len(entry.senses) > 1
    notes, glosses, regions, found = [], [], [], []
    register = [tag for tag in parse.label_tags(entry.label) if tag in _REGISTER]
    of_entry = [tag for tag in parse.label_tags(entry.label) if tag not in _REGISTER]
    word_class = list(of_entry)
    for sense in entry.senses:
        fixed = decisions.one("glosses.csv", entry.key, str(sense.number))
        gloss, remarks, inner = clean_meaning(sense.definition)
        if fixed:
            gloss, remarks, inner = fixed["Gloss"], sentences(fixed["Remark"]), []
        of_sense = [tag for tag in parse.label_tags(sense.label) if tag not in _REGISTER]
        of_sense = [*(of_sense or of_entry), *inner]
        word_class.extend(tag for tag in of_sense if tag not in word_class)
        glosses.append(f"({sense.number}) " * several + shown_label(sense.label) + gloss)
        for note in [remarks, *map(parse.note_sentences, sense.notes)]:
            kept = []
            for sentence in note:
                forms, only, needed = read_sentence(entry.key, sentence.rstrip("."), decisions)
                here = sense is not entry.senses[-1] or "in this context" in sentence.lower()
                if not (several and here):      # the place of one sense is not that of the word
                    regions.extend(only)
                found.extend((form, *((gloss, of_sense) if here else ("", None)))
                             for form in forms)
                if needed:
                    kept.append(as_sentence(write_out(sentence)))
            if kept:
                here = sense is not entry.senses[-1] or note is remarks or re.search(
                    r"\b[Tt]his (?:context|meaning)\b", kept[0])
                notes.append(f"({sense.number}) " * bool(several and here) + " ".join(kept))
    for sentence in decisions.sentences(entry.key):         # in the middle of a definition or list
        if sentence not in entry.text:
            raise ValueError(f"{entry.key}: no such sentence: {sentence!r}")
        forms = read_sentence(entry.key, sentence, decisions)[0]
        found.extend((form, "", None) for form in forms)
    notes.extend(as_sentence(text) for text in entry.cross_references)
    whole = "; ".join(glosses)
    number = ["num"] if _NUMERAL.match(whole) or entry.latin in _OTHER_NUMERALS else []

    link = decisions.one("links.csv", entry.key)
    parts = decisions.one("components.csv", entry.key)
    loan = decisions.one("loans.csv", entry.key)
    accepted = link["Relation"] in ("inherited", "borrowed")
    compound = bool(parts) and not (accepted and link["Basis"] == "turner")
    etymon = ">" * (link["Relation"] == "borrowed") + link["CDIAL"]       # > for a loan
    if compound:
        etymon = ""
    source = f"{SOURCE}[p. {entry.page}, entry {entry.number}]"
    borrowed = ["loanword"] if loan or link["Relation"] == "borrowed" else []
    rows, audit = [], []

    def add(kind: str, number: int, etymon: str = "", **values: str) -> dict[str, str]:
        key = entry.key if kind == "headword" else f"{entry.key}:{kind}:{number}"
        row = dict.fromkeys(FORM_FIELDS, "") | {"Source": source, "Entry_Key": key} | values
        cdial = etymon.lstrip(">")
        # The build also takes ">1343" in Parameter_ID for a loan, but it tags such a row as
        # "marked borrowing", and this author marks none.
        if etymon != cdial:
            row["Borrowed_From_Key"] = f"id:{cdial}"
        else:
            row["Parameter_ID"] = cdial
        rows.append(row)
        line = {field: row.get(field, "") for field in AUDIT_FIELDS} | {
            "Kind": kind, "Status": "ingested", "Page": str(entry.page),
            "Entry": str(entry.number), "CDIAL": cdial,
            "Parents": row["Variant_Of_Key"] or values.get("Borrowed_From_Key", "")
            or row["Derivation_Parent_Keys"],
        }
        line["Relation"] = (
            "variant" if row["Variant_Of_Key"] else "compound" if row["Derivation_Parent_Keys"]
            else "borrowed" if row["Borrowed_From_Key"]
            else "inherited" if row["Parameter_ID"] else "unlinked")
        audit.append(line)
        return line

    donor = f"{entry.key}:donor:1" if loan["Donor_Form"] else ""
    line = add(
        "headword", 0, etymon, Language_ID="Md", Form=entry.latin, Gloss=whole,
        Native=entry.thaana, Phonemic=phonemes[entry.key],
        Notes=" ".join(notes), Etymology=entry.comparison_text, Borrowed_From_Key=donor,
        Derivation_Parent_Keys=parts["Parts"] if compound else "",
        Tags=join_tags(word_class, number, register, borrowed, ["compound"] if compound else [],
                       map(dialect_tag, regions)),
    )
    line["Basis"] = "parts" if compound else "donor" if donor else link["Basis"]
    line["Candidates"] = link["CDIAL"] if compound and accepted else link["Candidates"]
    line["Reason"] = "; ".join(filter(None, [
        link["Note"], loan["Note"], parts["Evidence"],
        "" if link or loan or parts else "no related word named" if not entry.comparisons
        else "no CDIAL entry fits the words named",
    ]))

    counts: Counter = Counter()
    for form, gloss, classes in found:
        kind = form.relation
        if kind in ("headword", "none"):
            continue
        counts[kind] += 1
        own = [tag for tag in form.tags if tag in ("noun", "adj", "adv", "verb")]
        added = [tag for tag in form.tags if tag not in own]
        latin = form.form.replace("sh", "sh'") if kind == "old" else form.form   # ś in 1194
        model = phonemes.get(form.parts.split("|")[-1], phonemes[entry.key])
        values = {
            "Form": form.form, "Gloss": form.gloss or gloss or whole,
            "Phonemic": phonemes_of(latin, model),
            "Tags": join_tags(own or classes or word_class, number, added,
                              borrowed if kind == "variant" else [],
                              ["compound"] if form.parts else [],
                              map(dialect_tag, form.regions)),
        }
        told = as_sentence(write_out(form.evidence))
        if kind == "variant":
            line = add(kind, counts[kind], Language_ID="Md", Notes=told, Variant_Of_Key=entry.key,
                       **values)
        elif kind == "word":
            line = add(kind, counts[kind], Language_ID="Md", Derivation_Parent_Keys=form.parts,
                       Notes=f"In the entry {entry.latin}: {told}", **values)
            line["Basis"] = "parts" if form.parts else ""
        elif kind == "old":
            line = add(kind, counts[kind], {"": etymon, "none": ""}.get(form.cdial, form.cdial),
                       Language_ID="OMd", Notes=f"In the entry {entry.latin}: {told}", **values)
        elif kind == "elsewhere":
            audit.append(dict.fromkeys(AUDIT_FIELDS, "") | {
                "Entry_Key": f"{entry.key}:{kind}:{counts[kind]}", "Kind": kind,
                "Status": "not ingested", "Page": str(entry.page), "Entry": str(entry.number),
                "Form": form.form, "Reason": "given in another entry"})
            line = audit[-1]
        else:
            raise ValueError(f"{entry.key}: unknown kind {kind!r}")
        line["Printed_Text"] = form.evidence

    if donor:
        named = [(comparison.languages, meaning) for comparison in entry.comparisons
                 for form, meaning in comparison.forms if form == loan["Donor_Form"]]
        if not named:
            raise ValueError(f"{entry.key}: the source does not name {loan['Donor_Form']!r}")
        languages = " and ".join(LANGUAGE_NAMES[name] for name in named[0][0])
        line = add("donor", 1, Language_ID=loan["Donor_Language"], Form=loan["Donor_Form"],
                   Gloss=named[0][1], Notes=f"Cited as {languages} in the entry {entry.latin}.")
        line["Relation"] = ""
        line["Reason"] = "donor word named by the source"
    return rows, audit


# -------------------------------------------------------------------------------------- checks

# Words of the source that a row expresses in another way: labels as tags or written out, and
# "(q.v.)", which the glosses leave out.
_EXPRESSED = {"n", "v", "adj", "adv", "prep", "arch", "q", "qv", "qq", "vr", "pr", "ft", "f", "pt",
              "number", "the", "is"}


def words(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", parse.nfc(text).lower()))


def missing_words(entry: parse.Entry, rows: list[dict[str, str]]) -> set[str]:
    """Words of the corrected source text that no row of the entry contains."""
    fields = ("Form", "Gloss", "Notes", "Etymology")
    kept = words(" ".join(row[field] for row in rows for field in fields))
    return words(entry.text) - kept - _EXPRESSED


def check(entries, rows, decisions) -> None:
    problems = [f"unused decision: {name}" for name in decisions.unused()]
    keys = Counter(row["Entry_Key"] for row in rows)
    problems += [f"key used twice: {key}" for key, count in keys.items() if count > 1]
    for row in rows:
        parents = [row["Variant_Of_Key"], row["Borrowed_From_Key"],
                   *row["Derivation_Parent_Keys"].split("|")]
        problems += [f"{row['Entry_Key']}: no such row: {key}" for key in parents
                     if key and key not in keys and not re.fullmatch(r"id:\d+[a-z]?(?:-\d+)?", key)]
        if not row["Form"] or not row["Phonemic"] and row["Language_ID"] in ("Md", "OMd"):
            problems.append(f"{row['Entry_Key']}: empty form")
        if any(text != parse.nfc(text) or "\ufffd" in text for text in row.values()):
            problems.append(f"{row['Entry_Key']}: damaged text")
    for entry in entries:
        if not parse.same_spelling(entry.thaana, entry.latin):
            problems.append(f"{entry.key}: {entry.thaana} is not {entry.latin}")
        own = [row for row in rows if (row["Entry_Key"] + ":").startswith(entry.key + ":")]
        missing = missing_words(entry, own)
        if missing:
            problems.append(f"{entry.key}: not in any row: {', '.join(sorted(missing))}")
    if problems:
        raise ValueError("\n".join(problems))


def build() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """All rows of the source and the audit."""
    printed = {row["Key"]: row for row in parse.read_rows("source_entries.csv")}
    fixes = defaultdict(list)
    for fix in parse.read_rows("corrections.csv"):
        fixes[fix["Key"]].append(f"{fix['Field']}: {fix['Printed']} -> {fix['Corrected']}")
    entries, decisions = parse.load_entries(), Decisions()
    phonemes = {entry.key: parse.thaana_to_phonemes(entry.thaana) for entry in entries}
    rows, audit = [], []
    for entry in entries:
        new_rows, new_audit = entry_rows(entry, decisions, phonemes)
        raw = printed[entry.key]
        new_audit[0] |= {
            "Printed_Thaana": raw["Thaana"], "Printed_Latin": raw["Roman"],
            "Printed_Label": raw["Label"], "Printed_Text": raw["Text"],
            "Corrections": "; ".join(fixes[entry.key]),
        }
        rows.extend(new_rows)
        audit.extend(new_audit)
    check(entries, rows, decisions)
    places = defaultdict(list)
    for row in rows:
        places[row["Form"]].append(row["Entry_Key"])
    for line in audit:
        if line["Kind"] == "elsewhere":
            line["Parents"] = "|".join(places[line["Form"]])
            if not line["Parents"]:
                raise ValueError(f"{line['Entry_Key']}: {line['Form']!r} has no entry elsewhere")
    return rows, audit


def write(path: Path, fields: list[str], rows: list[dict[str, str]], header: bool) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        if header:
            writer.writeheader()
        writer.writerows(rows)


def print_sample(rows: list[dict[str, str]], audit: list[dict[str, str]], seed: str) -> None:
    """Twenty entries, the printed text beside the rows made from it."""
    entries = [line for line in audit if line["Kind"] == "headword"]
    for line in sorted(random.Random(seed).sample(entries, 20), key=entries.index):
        print(f"\n{line['Entry_Key']}  {line['Printed_Thaana']}  {line['Printed_Latin']}  "
              f"{line['Printed_Label']}\n  {line['Printed_Text']}")
        for row in rows:
            if (row["Entry_Key"] + ":").startswith(line["Entry_Key"] + ":"):
                print("  =>", {name: value for name, value in row.items() if value})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--install", action="store_true", help="write the source CSV and the audit")
    parser.add_argument("--sample", metavar="SEED", help="print 20 entries beside their rows")
    arguments = parser.parse_args()
    rows, audit = build()
    if arguments.sample:
        print_sample(rows, audit, arguments.sample)
        return
    for name in ("Kind", "Status", "Relation"):
        print(name, dict(Counter(line[name] for line in audit)))
    print(len(rows), "rows from", sum(line["Kind"] == "headword" for line in audit), "entries")
    if arguments.install:
        write(FORMS, FORM_FIELDS, rows, header=False)
        write(AUDIT, AUDIT_FIELDS, audit, header=True)
        print("installed", FORMS.relative_to(ROOT), "and", AUDIT.relative_to(ROOT))


if __name__ == "__main__":
    main()
