#!/usr/bin/env python3
"""One spelling for the reconstructed forms of each family.

The books write the same sound in different letters, and Proto-Dravidian even in two systems.  This step of the build
rewrites the column ``Form`` of the reconstructions in ``cldf/forms.csv`` in one standard for each family.  ``Original``
keeps the spelling of the book (it is filled in where it was empty), and nothing else changes there.  The headwords in
``cldf/pdr-headword-audit.csv`` follow.  Aryaman Arora accepted the rules on 2026-12-31.  README.md says what the
standards are.

    uv run python reconstruction_spelling.py           # rewrites the table; the build runs it after assign_form_ids.py
    uv run python reconstruction_spelling.py --list    # what each rule changes, without writing anything

A rule joins signs that stand for one sound.  Where two books reconstruct different sounds, both forms stay as they are,
except in Proto-Dravidian, where Starostin's system is written in Krishnamurti's (the rules under ``SYSTEM``).
"""

from __future__ import annotations

import collections
import csv
import re
import sys
import unicodedata
from pathlib import Path
from typing import Callable, Iterable, NamedTuple

from edges_util import DRAVIDIAN_BRANCHES

ROOT = Path(__file__).resolve().parent
FORMS = ROOT / "cldf/forms.csv"
EDGES = ROOT / "cldf/edges.csv"
HEADWORDS = ROOT / "cldf/pdr-headword-audit.csv"

BRANCHES = set(DRAVIDIAN_BRANCHES)
DRAVIDIAN = {"PDr", *BRANCHES}
# Books that write Proto-Dravidian in Krishnamurti's system
KRISHNAMURTI = {"krishnamurti", "pfeiffer2018", "southworth2006proto", "southworth2005m", "kobayashi2022", "jambu2026dravidian"}
STAROSTIN = {"starostin2006dravidian", "merriam2026dravidiandb"}
RECONSTRUCTED = DRAVIDIAN | {"Indo-ir", "Indo-Aryan", "PIr", "PNur", "PKher"}

# Remarks inside a form, which no rule may touch: (caus. *maṭ-), (Nalknad dial.), (Lush.), (BRR)
REMARK = re.compile(r"\([A-Z][A-Za-z ]+\.?\)|\b(?:caus|obl|pl|p\.t)\.|\b(?:past|future)\b")

csv.field_size_limit(2**31 - 1)


class Rule(NamedTuple):
    old: str
    new: str
    applies: Callable[[dict], bool]
    change: Callable[[dict, str], str]
    reason: str


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def nfd(text: str) -> str:
    return unicodedata.normalize("NFD", text)


def replace(pattern: str, new: str) -> Callable[[dict, str], str]:
    compiled = re.compile(nfc(pattern))
    return lambda row, form: compiled.sub(new, form)


def marks(old: str, new: str, after: str = "") -> Callable[[dict, str], str]:
    """Exchange a mark that Unicode may join to its letter."""
    compiled = re.compile(f"(?<=[{after}]){old}" if after else old)
    return lambda row, form: nfc(compiled.sub(new, nfd(form)))


def books(row: dict) -> set[str]:
    return {part.strip().split("[", 1)[0] for part in row["Source"].split(";") if part.strip()}


# ------------------------------------------------------------------------------- Dravidian


def is_dravidian(row: dict) -> bool:
    return row["Language_ID"] in BRANCHES or row["Language_ID"] == "PDr" and "*" in row["Form"]


def in_starostins_system(row: dict) -> bool:
    """A Proto-Dravidian form of Starostin's, or of the database that took it over.  An entry that such a form heads
    carries the same sources; ``Head`` is empty when the form at its head was already chosen or written by us."""
    found = books(row)
    if row["Language_ID"] != "PDr" or "*" not in row["Form"] or found & KRISHNAMURTI:
        return False
    return row["Head"] == "merriam-pdr" if row["Status"] == "entry" else bool(found & STAROSTIN)


# Forms of Merriam and Fuls's own that do not follow Starostin.  In these j is the affricate, as in Kannada, Telugu or
# Tulu ...
AFFRICATES = {"*gījaga", "*gījuga", "*gōju", "*kojapu", "*koṇajè"}
# ... and in these the voiceless stop is the single one, as in Tamil or Malayalam (kaṭi, katavu, ēkuka, miṭai, icai)
SINGLE = {"*ūtu (ūti-)", "*ēkuka", "*kaṭi (-v-, -nt-)", "*katavu (katavi-)", "*kaintalai", "*ēc-", "*pic-", "*maṭa", "*miṭ-",
          "*vicar- (*-e-)", "*ujt-", "*uyt-", "*patl-i"}


def glides(row: dict, form: str) -> str:
    """Starostin's j is the glide.  The others also write the affricate so: *vir-anj, *gejje, *juñjuru."""
    if "starostin2006dravidian" in books(row):
        return re.sub("(?<!ñ)j", "y", form)
    return form if form in AFFRICATES else re.sub("(?<![*nñj])j(?!j)", "y", form)


def underlined(row: dict, form: str) -> str:
    return form.replace("t_t_", "ṯṯ").replace("r_", "ṟ").replace("d_", "ḏ").replace("t_", "ṯ")


def nasals(row: dict, form: str) -> str:
    form = re.sub("n(?=-?[kg])", "ŋ", form.replace("ṅ", "ŋ"))
    return re.sub("n(?=-?[ṭḍ])", "ṇ", re.sub("n(?=-?[cj])", "ñ", form))


def without_accents(row: dict, form: str) -> str:
    """Take off the acute and the grave, but not where they are part of a consonant (ć ś ź ń ǵ)."""
    return nfc(re.sub("(?<![cszng])[\u0300\u0301]", "", nfd(form)))


OBSTRUENTS = "ptṭkcṯbdḍgjḏṟsśzźć"


def stops(row: dict, form: str) -> str:
    """Weak and strong stops (g : k) become single and double ones (k : kk).  At the beginning of a word, where
    Krishnamurti has one row, and beside another stop or a sibilant both become the single one."""
    if form in SINGLE and "starostin2006dravidian" not in books(row):
        return form
    weak = {"b": "p", "d": "t", "ḍ": "ṭ", "g": "k", "j": "c"}
    out, first, at = [], True, 0
    while at < len(form):
        letter = form[at]
        if letter in "* /~,(":
            first = True
        if letter in weak:
            out.append(weak[letter])
            first = False
        elif form[at + 1:at + 2] == letter and letter in "ptṭkcṯ":  # not Starostin's: *koppaḷi, (-pp-, -tt-)
            out.append(letter * 2)
            first = False
            at += 1
        elif letter in "ptṭkcṯ" and not first and not re.match(f"-?[{OBSTRUENTS}]", form[at + 1:]) and not re.search(
                f"[{OBSTRUENTS}]-?$", form[:at]):
            out.append(letter * 2)
        else:
            first = first and not letter.isalpha()
            out.append(letter)
        at += 1
    return "".join(out)


def sibilants(row: dict, form: str) -> str:
    return re.sub("n(-?)c", "ñ\\1c", re.sub("[sśzźć]", "c", form))


SIGNS = [
    Rule("j", "y", is_dravidian, glides, "Starostin writes the glide j"),
    Rule("ǯ", "j", is_dravidian, replace("ǯ", "j"), "the voiced affricate is j in all other words"),
    Rule("ń", "ñ", is_dravidian, replace("ń", "ñ"), "one palatal nasal"),
    Rule("r_ d_ t_", "ṟ ḏ ṯ", is_dravidian, underlined, "the line under the letter had become a sign of its own"),
    Rule("n_", "n", is_dravidian, replace("n_", "n"), "only n is alveolar in Proto-Dravidian, so the line says nothing"),
    Rule("nk nc nṭ", "ŋk ñc ṇṭ", is_dravidian, nasals, "a nasal is written as it sounds before the next stop"),
    Rule("**", "*", is_dravidian, replace(r"\*\*", "*"), "only Pfeiffer has two asterisks"),
]
SYSTEM = [
    Rule("á à", "a", in_starostins_system, without_accents, "only Starostin sets accents"),
    Rule("k̂ ɣ", "k", in_starostins_system, lambda row, form: nfc(form).replace(nfc("k̂"), "k").replace("ɣ", "g"),
         "two sounds of Starostin's that Krishnamurti does not have"),
    Rule("g : k", "k : kk", in_starostins_system, stops, "a weak and a strong stop are a single and a double one"),
    Rule("s ś z ź ć", "c", in_starostins_system, sibilants, "Krishnamurti has one sound here"),
    Rule("ṟ ḏ", "ṯ", in_starostins_system, replace("[ṟḏ]", "ṯ"), "Krishnamurti has one alveolar stop"),
]

# ------------------------------------------------------------------------------- the other families


def language(code: str) -> Callable[[dict], bool]:
    return lambda row: row["Language_ID"] == code


def is_cheungs(row: dict) -> bool:
    return row["Language_ID"] == "PIr" and "cheung2007ediv" in books(row)


def palatals(row: dict, form: str) -> str:
    """Cheung writes the outcomes of *ć and *ȷ́ like the old *s and *z.  The Proto-Indo-Iranian parent tells them apart.
    Without one, *s before a stop or n is left as it is, since both are possible there."""
    if parent := nfc(row["Parent"]).lower():
        if "ć" in parent:
            form = re.sub("s(?![ptkčfθx])", "ś", form) if re.search("s(?![ptkčfθx])", form) else form.replace("s", "ś", 1)
        return re.sub("z(?![dbg])", "ź", form) if nfc("ȷ́") in parent else form
    return re.sub("z(?![dbgḍ])", "ź", re.sub("s(?![ptkčfθxn])", "ś", form))


syllabic = marks("\u0325", "\u0329", after="rl")
aspirated = "(?<=[kgcjṭḍtdpb])h"

FAMILIES = {
    "Proto-Dravidian and its branches": SIGNS + SYSTEM,
    "Proto-Indo-Iranian": [
        Rule("r̥", "r̩", language("Indo-ir"), syllabic, "as in all other Indo-Aryan words"),
    ],
    "Old Indo-Aryan": [
        Rule("r̥", "r̩", language("Indo-Aryan"), syllabic, "the roots had r̥, the words r̩"),
        Rule("kh dh", "kʰ dʰ", lambda row: row["Language_ID"] == "Indo-Aryan" and row["Form"].startswith("√"),
             replace(aspirated, "ʰ"), "aspirates have a raised h in all words"),
        Rule("ṅ", "ŋ", language("Indo-Aryan"), replace("ṅ", "ŋ"), "the words have ŋ"),
    ],
    "Proto-Iranian": [
        Rule("u̯ i̯", "w y", language("PIr"), lambda row, form: nfc(nfd(form).replace("u\u032f", "w").replace("i\u032f", "y")),
             "the same sounds are w and y in Proto-Indo-Iranian"),
        Rule("ϑ", "θ", language("PIr"), replace("ϑ", "θ"), "one letter in two shapes"),
        Rule("r̥", "r̩", language("PIr"), syllabic, "as in Proto-Indo-Iranian"),
        Rule("s z", "ś ź", is_cheungs, palatals, "Old Persian (θ, d) and ESIJa keep them apart from the old *s and *z"),
        Rule("baH", "baH-", is_cheungs, replace("(?<!-)$", "-"), "Cheung's entries are roots; ESIJa ends a root in a hyphen"),
    ],
    "Proto-Nuristani": [
        Rule("ċ j̈ c̣", "ʦ ʣ ʦ̣", language("PNur"), lambda row, form: nfc(
            nfd(form).replace("c\u0307", "ʦ").replace("j\u0308", "ʣ").replace("c\u0323", "ʦ\u0323")), "Strand's letters"),
        Rule("ṁk ṁṭ ṁt", "ŋk ṇṭ nt", language("PNur"), lambda row, form: re.sub("ṁ(?=[ṭḍ])", "ṇ", re.sub(
            "ṁ(?=[td])", "n", re.sub("ṁ(?=[kg])", "ŋ", form))), "a nasal is written as it sounds before the next stop"),
        Rule("dh ch", "dʰ cʰ", language("PNur"), replace(aspirated, "ʰ"), "aspirates have a raised h in all words"),
    ],
    "Proto-Kherwarian": [
        Rule("ʈ ɖ ɽ ɳ ɲ ɟ ɡ", "ṭ ḍ ṛ ṇ ñ j g", language("PKher"),
             lambda row, form: form.translate(str.maketrans("ʈɖɽɳɲɟɡ", "ṭḍṛṇñjg")), "the letters of all other words"),
        Rule("w", "v", language("PKher"), replace("w", "v"), "as in all other words"),
    ],
}


def uncover(form: str, remarks: list[str]) -> str:
    """Put the remarks back in place of the sign that covered them, one that no rule knows."""
    for remark in remarks:
        form = form.replace("\ufffc", remark, 1)
    return form


def respell(rows: list[dict], parents: dict[str, str], heads: dict[str, str]) -> dict[tuple[str, int], list[tuple[str, str, str]]]:
    """Rewrite ``Form`` in place.  ``parents`` has the parent of each form, ``heads`` how the head of an entry of DEDR
    was found.  Returns what each rule (its family and number) did: (ID, before, after)."""
    form_of = {row["ID"]: row["Form"] for row in rows if row["Language_ID"] == "Indo-ir"}
    done = collections.defaultdict(list)
    for row in rows:
        context = None
        before = nfc(row["Form"])
        remarks, form = REMARK.findall(before), REMARK.sub("\ufffc", before)
        for family, rules in FAMILIES.items():
            for number, rule in enumerate(rules):
                if context is None:
                    context = {**row, "Parent": form_of.get(parents.get(row["ID"], ""), ""), "Head": heads.get(row["ID"], "")}
                if not form or not rule.applies(context):
                    continue
                after = nfc(rule.change(context, form))
                if after != form:
                    done[family, number].append((row["ID"], uncover(form, remarks), uncover(after, remarks)))
                    form = after
        form = uncover(form, remarks)
        if form != before:
            row["Original"] = row["Original"] or row["Form"]
            row["Form"] = form
    return done


def is_respelled(rows: list[dict]) -> bool:
    """The rules of Starostin's system must not run twice: his k becomes kk, and his g then k."""
    return not any("ǯ" in row["Form"] for row in rows if row["Language_ID"] in DRAVIDIAN)


def write(path: Path, columns: list[str], rows: Iterable[dict]) -> None:
    """Replace a table row by row, so that its rows may come from the table itself."""
    new = path.with_suffix(".respelled.csv")
    with new.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    new.replace(path)


def main() -> None:
    with FORMS.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["Language_ID"] in RECONSTRUCTED]
    if is_respelled(rows):
        sys.exit("cldf/forms.csv is respelled already; build it again from the sources first (make forms)")
    with HEADWORDS.open(encoding="utf-8", newline="") as handle:
        audit = list(csv.DictReader(handle))
    heads = {row["Parameter_ID"]: row["Strategy"] for row in audit}
    iranian = {row["ID"] for row in rows if row["Language_ID"] == "PIr"}
    with EDGES.open(encoding="utf-8", newline="") as handle:
        parents = {edge["Child_ID"]: edge["Parent_ID"] for edge in csv.DictReader(handle)
                   if edge["Child_ID"] in iranian and edge["Rank"] == "1"}
    spelt = {row["ID"]: row["Form"] for row in rows}
    done = respell(rows, parents, heads)
    for family, rules in FAMILIES.items():
        for number, rule in enumerate(rules):
            found = done.get((family, number), [])
            print(f"{family}: {rule.old} > {rule.new}: {len(found)}")
            if "--list" in sys.argv[1:]:
                for form_id, old, new in found:
                    print(f"    {form_id}\t{old}\t{new}")
    if "--list" in sys.argv[1:]:
        return
    changed = {row["ID"]: row for row in rows if row["Form"] != spelt[row["ID"]]}
    with FORMS.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        write(FORMS, reader.fieldnames, (changed.get(row["ID"], row) for row in reader))
    for row in audit:
        if row["Parameter_ID"] in changed:
            row["Headword"] = changed[row["Parameter_ID"]]["Form"]
    write(HEADWORDS, list(audit[0]), audit)
    print(f"{len(changed)} reconstructions respelled")


if __name__ == "__main__":
    main()
