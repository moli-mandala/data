"""List the CDIAL entries that may hold a word of Macalister's, as material for a review by hand.

    uv run python data/other/forms/raw_data/macalister_jaipuri_1898/find_links.py

Macalister gives no etymologies.  A CDIAL entry is a candidate when Jambu already files the same
word under it, either for a language that CDIAL itself quotes or for a dialect in the Rajasthani
survey lists: the same consonants in the same order, the same first vowel apart from length and
nasalisation, and definitions with a content word in common.  This writes all of them to
link_candidates.csv.  The ones that were accepted are in links.csv, which no script writes.

Needs the compiled tables with the real cldf/forms.csv, not its Git LFS pointer.
"""

from __future__ import annotations

import csv
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

from segments.tokenizer import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT)]

from import_source import build, write  # noqa: E402

# Languages of CDIAL around Jaipur, nearest first, with the ending of the verb form that it cites.
CITED = {"Marw": "bo|ṇo|vo", "OMarw": "ai|i|bo", "had": "bo", "mewati_jhambaus": "ṇo", "Malw": "ṇo", "Brj": "no|nau|bo",
         "H": "nā", "OH": "nā|ai", "G": "vũ", "OG": "ai|ivaũ", "P": "ṇā|nā", "S": "aṇu|ṇu", "M": "ṇẽ", "N": "nu"}
WEAK = set(
    "a an and any are as at be been being but by etc for from had has have having he her him his in into is it its kind like "
    "made make not of off on one or out over own partic particular person place put small some sort species still such than "
    "that the their them then thing to up upon used very was when where which while who with without would".split())


def spelling(form: str) -> str:
    return re.sub(r"[^\w\u0300-\u036f]+|\d", "", unicodedata.normalize("NFC", form.casefold()))


def skeleton(form: str) -> tuple[str, str]:
    """The consonants, without length and with v = b and all nasals and laterals alike, and the first vowel."""
    plain = unicodedata.normalize("NFD", spelling(form)).replace("ʰ", "h")
    plain = "".join(c for c in plain if c == "\u0323" or not unicodedata.combining(c))
    vowel = re.search("[aeiouəɛɔ]", plain)
    plain = re.sub("[vw]", "b", re.sub("[nl]\u0323|ŋ", lambda m: "l" if m[0][0] == "l" else "n", plain))
    return re.sub(r"(.)\1+", r"\1", re.sub("[aeiouəɛɔ]", "", plain)), vowel[0] if vowel else ""


def content(gloss: str) -> tuple[set[str], set[str]]:
    """The words of a definition cut back to a stem: those that say something, and all of them."""
    strong, every = set(), set()
    for word in re.findall("[a-z]+", unicodedata.normalize("NFD", gloss.casefold())):
        forms = {word} | {word[: -len(e)] for e in ("ing", "ed", "es", "s", "er", "ly", "y", "e")
                          if word.endswith(e) and len(word) - len(e) >= 3}
        every |= forms
        if word not in WEAK and (len(word) > 2 or word in ("ox", "go")):
            strong |= forms
    return strong, every


def agree(one: str, other: str) -> bool:
    (strong, every), (strong2, every2) = content(one), content(other)
    if not (strong and strong2):
        return bool(every & every2)
    return bool(strong & strong2) or any(
        a.startswith(b) or b.startswith(a) for a in strong for b in strong2 if min(len(a), len(b)) > 4)


def linked_words() -> dict[tuple[str, str, bool], list[dict]]:
    """Every word that Jambu files under an entry, by skeleton; verbs without their ending as well."""
    def table(name: str):
        with (ROOT / "cldf" / name).open(encoding="utf-8", newline="") as stream:
            if stream.readline().startswith("version https://git-lfs"):
                raise SystemExit(f"cldf/{name} is a Git LFS pointer; fetch the real file first")
            stream.seek(0)
            yield from csv.DictReader(stream)

    survey = {row["ID"] for row in table("languages.csv") if row["Clade"] == "Rajasthanic"}
    words, heads = {}, {}
    for row in table("forms.csv"):
        if row["Language_ID"] == "Indo-Aryan":
            heads[row["ID"]] = f"{row['Form']} ‘{row['Gloss']}’"
        elif row["Language_ID"] in survey or row["Language_ID"] in CITED and "CDIAL" in row["Source"]:
            if "macalister1898" not in row["Source"] and row["Gloss"]:
                words[row["ID"]] = row
    found = defaultdict(list)
    for edge in table("edges.csv"):
        row = words.get(edge["Child_ID"])
        if row and edge["Rank"] == "1" and edge["Kind"] == "reflex":
            language, form = row["Language_ID"], spelling(row["Form"])
            word = {"parent": edge["Parent_ID"], "head": heads.get(edge["Parent_ID"], ""), "language": language, "form": row["Form"],
                    "gloss": row["Gloss"], "rank": list(CITED).index(language) if language in CITED else -1}
            found[(*skeleton(form), False)].append(word)
            stem = re.sub(f"(?:{CITED.get(language, 'ṇ[oɔāū]|n[oɔāū]|b[oɔ]|v[oɔ]')})$", "", form)
            if stem and stem != form:
                found[(*skeleton(stem), True)].append(word)
    return found


def main() -> None:
    words, lines = linked_words(), []
    convert = Tokenizer(str(ROOT / "conversion/cdial.txt"))
    for row in build()[0]:
        form = convert(row[2], column="IPA").replace(" ", "").replace("#", " ")
        verb = "verb" in row[14].split() and "conjunct-verb" not in row[14].split()
        stem = re.sub("(?:bo|vo|bā|vā)$", "", spelling(form)) if verb else form
        parents = defaultdict(list)
        for word in words.get((*skeleton(stem), verb), []):
            if agree(row[3], word["gloss"]):
                parents[word["parent"], word["head"]].append(word)
        for (parent, head), matches in sorted(parents.items(), key=lambda item: min(w["rank"] for w in item[1])):
            shown = dict.fromkeys(f"{w['language']} {w['form']} ‘{w['gloss']}’" for w in sorted(matches, key=lambda w: w["rank"]))
            lines.append([row[10], row[2], row[3], parent, head, "; ".join(list(shown)[:4])])
    write(HERE / "link_candidates.csv", ["Entry_Key", "Form", "Gloss", "Parameter_ID", "Headword", "Same_Word"], lines)
    print(f"{len(lines)} candidates for {len({line[0] for line in lines})} rows")


if __name__ == "__main__":
    main()
