#!/usr/bin/env python3
"""Install the word lists of Grainger and Grainger 1980, "A preliminary survey of the languages of Sind, Pakistan".

``words.tsv`` is section A of the Data Supplement as printed: one line for each of its 122 questions,
one column for each of its 22 lists.  README.md explains the signs and which answers are left out.

    python3 data/other/forms/raw_data/grainger_sind_1980/import_source.py --install
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, row, sha256  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20261231-grainger-sind"
SOURCE = "grainger1980sind"
SCAN = "https://archive.org/details/a-preliminary-survey-of-the-languages-of-sind-pakistan"
SEED = 1980

# List: the language in Jambu and the place or places, each with its registry ID and name.
# Lists 2 and 12 come from two places; where these differ, "/" stands between their words.
LISTS = {
    2: ("S", ("hyderabad", "Hyderabad and Dadu"), ("shikarpur", "Shikarpur (Hindu speaker)")),
    3: ("srk", ("shikarpur", "Shikarpur")),
    4: ("thar", ("mithi", "Mithi")),
    5: ("thar", ("jodhpur", "Kariya (Jodhpur)")),
    6: ("Marw", ("meghwar", "Meghwar (Jaisalmer)")),
    7: ("Marw", ("bhil-mirpur-khas", "Bhil (Mirpur Khas)")),
    8: ("Marw", ("bhil-jodhpur", "Bhil (Jodhpur)")),
    9: ("G", ("hyderabad", "Hyderabad (Sindh)")),
    10: ("kachi_koli", ("hyderabad", "Hyderabad")),
    11: ("parkari_koli", ("nagar-parkar", "Nagar Parkar")),
    12: ("parkari_koli", ("kunri", "Kunri"), ("mirpur-khas", "Mirpur Khas")),
    13: ("WK", ("mirpur-khas", "Mirpur Khas")),
    14: ("WK", ("tharadari", "Tharadari Koli")),
    15: ("od", ("dadu", "Dadu")),
    16: ("od", ("shikarpur", "Shikarpur")),
    17: ("od", ("pithoro", "Pithoro")),
    18: ("bagri_fatehabad", ("shikarpur", "Shikarpur")),
    19: ("vaghri", ("tando-adam", "Tando Adam")),
    20: ("Sansi", ("shikarpur", "Shikarpur")),
    21: ("Bal", ("kunri", "Makrani (Kunri)")),
    22: ("Brahui", ("shikarpur", "Shikarpur")),
}

# What a cell says where the ordinary signs do not show it: ";" between words, "~" between two
# pronunciations of a word, "/" between the two places, "?" after a doubtful meaning.
READINGS = {
    ("11", 12): "sombɽo / sombɽi",
    ("15", 22): "nʌt̪",
    ("16", 10): "maɳʌ; ad̪mi",
    ("16", 19): "vɪrto ~ verto",
    ("20", 2): "ɓarᵒ / kako",
    ("20", 6): "ɓaɽ ~ ɓaɭ",
    ("20", 10): "gʌgo",
    ("20", 17): "",
    ("25", 21): "kotʃhɛk ~ kotʃhɪk; s̪ʌg",
    ("28", 12): "bhɛh / bhe ~ bhɛ",
    ("32", 19): "ʃẽgɽo ~ sẽgɽo",
    ("38", 4): "pʌ̃kh ~ pãkh",
    ("39", 17): "nag bʌla ~ bʌla",
    ("40", 2): "makoɽi ~ mʌkoɽi; kɪvli",
    ("49", 22): "d̪ir ~ ɗ̪ir",
    ("52", 21): "dʒu: ~ dʒo:",
    ("66", 10): "ghʌr; dzupɽõ",
    ("69", 9): "d̪ʌrvadʒo",
    ("71", 9): "bʌŋgɖi ~ bʌŋgɽi",
    ("79", 12): "õmbɽʌⁱ / õmbɽi",
    ("80", 12): "kevɽo / kevɽo; kelo",
    ("83", 10): "t̪rʌɳ ~ t̪rʌn",
    ("84", 12): "ᶑɛh / ᶑeh",
    ("89", 2): "suʈho / suʈho; tʃʌŋgo",
    ("94", 21): "s̪ofed̪ ~ ɪs̪ped",
    # The survey asked for "we" with and without the hearer and could not tell which word is which.
    ("117", 9): "ʌme; apɽe",
    ("117", 10): "ʌme; apɽe",
    ("117", 12): "ʌme; ape ?; apɳã ?",
    ("117", 13): "ʌm:e; apɽe",
}
NOTES = {  # item, list, word
    ("15", 22, "nʌt̪"): "Printed “nʌt̪ [na tʃʌmba]”.",
    ("20", 2, "kako"): "Feminine kaki.",
    ("20", 10, "gʌgo"): "Feminine gʌgi.",
    ("38", 4, "pãkh"): "The survey marks this pronunciation as doubtful.",
    ("80", 2, "kevʌɽe dʒi phʌri"): "Literally “fruit of the banana”.",
}
TWO_WORDS_FOR_WE = "The survey asked for “we” with and without the hearer and does not say which word is which."

HEADINGS = {
    "[finger] ring": "ring", "[uncooked] rice": "rice (uncooked)", "you [plural]": "you (plural)",
    "we: incl. - excl.": "we", "he/she/it: near": "he, she, it (near)", "he/she/it: far": "he, she, it (far)",
    "they: near": "they (near)", "they: far": "they (far)", "thou": "you (singular)",
    "fly": "fly (insect)", "well": "well (for water)",
}
VERBS = {"sees": "see", "goes": "go", "flies": "fly"}

# The present tense of the verbs: the pronoun before the verb, and what follows it.
PRONOUN = {2: "hu", 9: "t̪e", 10: "u", 11: "õ", 12: "õ", 13: "i", 14: "i", 19: "pelo", 20: "jo", 21: "ai", 22: "e"}
AUXILIARY = {
    2: "t̪ho", 3: "pijae", 4: "t̪o", 5: "t̪o", 7: "he", 9: "tʃhe", 10: "se", 11: "rijo", 12: "rijo|se", 13: "se",
    14: "herõ|hero|dʒo|se", 15: "tʃhɛ", 16: "pɪla|tʃɪla|tʃʌla|gɪla|ubɪla", 17: "pʌɭa|gile|he", 18: "rijo|gijo",
    19: "vo", 20: "hɛ",
}
PARTICIPLE = {3, 20}  # pind̪a pijae, pit̪a hɛ: the verb itself is a participle
VERB_READINGS = {
    ("96", 12): "õ pije rijo / õ pije se",
    ("96", 22): "e kunɪŋʈini ~ e kunɪŋʈine",
    ("99", 12): "õ hombɭe rijo / õ hombɽe rijo",
    ("100", 12): "õ ghae rijo / õ hut̪o rijo",
    ("103", 21): "ai ped̪ake; ai vad̪ɪje",
    ("104", 12): "õ ɓeʈho rijo / õ bijat̪ho rijo",
    ("104", 20): "jo ɓest̪a hɛ ~ jo best̪a hɛ",
    ("105", 20): "jo ubha hɛ",
    ("106", 12): "õ ɗ̪ee rijo / õ dehe se",
    ("106", 21): "ai d̪ʌnt̪e ~ ai d̪ʌnt̪ʌ",
    ("107", 12): "õ lee rijo / õ lee se",
    ("108", 2): "hu ɠalhaet̪ho ~ hu ɠʌlhaet̪ho",
    ("108", 12): "õ ɓole rijo / õ bole se",
}


def word_class(item: str) -> list[str]:
    number = int(re.match(r"\d+", item)[0])
    if number <= 80:
        return ["noun"]
    if number <= 84:
        return ["num"]
    if number <= 95:
        return ["adj"]
    if number <= 108:
        return ["verb"]
    if item in ("109", "111"):
        return ["pron", "interr"]
    if number <= 113:
        return ["adv", "interr"]
    return {"114": ["pron", "1sg"], "115": ["pron", "2sg"], "116a": ["pron", "3sg", "prox"], "116b": ["pron", "3sg", "dist"],
            "117": ["pron", "1pl"], "118": ["pron", "2pl"], "119a": ["pron", "3pl", "prox"],
            "119b": ["pron", "3pl", "dist"], "120": ["conj"]}[item]


def bare_verb(text: str, number: int) -> str:
    """``o pije tʃhɛ`` without the pronoun and the auxiliary."""
    pronoun = PRONOUN.get(number, "o")
    if not text.startswith(pronoun + " "):
        raise ValueError(f"list {number}: {text!r} does not begin with {pronoun}")
    verb = text[len(pronoun) + 1:]
    if ending := AUXILIARY.get(number):
        verb = re.sub(rf" ?(?:{ending})$", "", verb)
    return verb.strip()


def words(text: str) -> list[list[tuple[str, bool]]]:
    """The words of a cell, each with its pronunciations; True marks a doubtful meaning."""
    found = []
    for part in re.split(r"[;,]", text):
        heard = []
        for form in part.split("~"):
            doubtful = "?" in form
            form = form.replace("?", "").strip()
            # A sound in square brackets can drop.
            heard += [(reading, doubtful) for reading in dict.fromkeys(
                (re.sub(r"[\[\]]", "", form), re.sub(r"\[.*?\]", "", form).strip())) if reading]
        if heard:
            found.append(heard)
    return found


def load() -> list[dict]:
    with (HERE / "words.tsv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows: dict[tuple, list[str]] = {}
    answers: dict[str, list[str]] = {}  # for a verb: the whole answer and where it was given
    audit = []
    for line in load():
        item, heading = line["Item"], line["Heading"]
        tags = word_class(item)
        verb = tags == ["verb"]
        asked = heading.replace("he [it]", "it")
        gloss = HEADINGS.get(heading, heading.rstrip("?"))
        if verb:
            present = asked.split()[1]
            gloss = "to " + VERBS.get(present, present.removesuffix("s"))
        for number in range(1, 23):
            printed, cell = line[f"List_{number}"], (item, number)
            if not printed:
                continue
            record = {"record": f"{SOURCE}:{item}:{number}", "raw": f"{heading} | {printed}"}
            if number == 1:
                audit.append({**record, "status": "Urdu, a control list"})
                continue
            language, *places = LISTS[number]
            text = (VERB_READINGS if verb else READINGS).get(cell, printed)
            shares = text.split("/")
            if len(shares) > 1 and len(shares) != len(places):
                raise ValueError(f"unreviewed cell: {record}")
            keys = []
            for index, share in enumerate(shares):
                here = [places[index]] if len(shares) > 1 else places  # without "/" both places have the same words
                marks = [dialect_tag(language, f"grainger-{language.replace('_', '-').lower()}-{slug}", name) for slug, name in here]
                found = words(share)
                for order, heard in enumerate(found, 1):
                    first = ""
                    for turn, (form, doubtful) in enumerate(heard, 1):
                        extra, notes = [], [NOTES[cell + (form,)]] if cell + (form,) in NOTES else []
                        if verb:
                            whole, form = form, bare_verb(form, number)
                            extra += ["participle"] if number in PARTICIPLE else ["3sg", "pres"]
                        elif item == "117" and "<?>" in printed:
                            notes.append(TWO_WORDS_FOR_WE)
                        if doubtful:
                            extra.append("uncertain")
                            notes.append("The survey marks the meaning as doubtful.")
                        if " " in form:
                            extra.append("multiword-expression")
                        # A word that several places of a language share is one row.
                        same = (language, item, form, first, " ".join(notes))
                        if same not in rows:
                            key = f"{SOURCE}:{item}:{number}" + ("ab"[index] if len(shares) > 1 else "")
                            key += (f":{order}" if order > 1 else "") + (f":v{turn}" if turn > 1 else "")
                            rows[same] = row(language, form, gloss, f"{SOURCE}[Data Supplement, section A, item {item}]", key,
                                             notes=" ".join(notes), variant_of=first, tags=[*tags, *extra])
                        item_row = rows[same]
                        item_row[14] = " ".join(dict.fromkeys([*item_row[14].split(), *marks]))
                        keys.append(item_row[10])
                        first = first or item_row[10]
                        if verb:
                            whole = printed if cell not in VERB_READINGS and not doubtful else whole
                            names = " and ".join(re.sub(r" \(.*", "", name) for _, name in here)
                            answers.setdefault(item_row[10], []).append(f"“{whole}” ({names})")
            audit.append({**record, "status": "ingested" if keys else "no word given", "keys": list(dict.fromkeys(keys))})
        for item_row in rows.values():
            if verb and item_row[10] in answers and not item_row[6].startswith("Asked"):
                item_row[6] = " ".join(filter(None, [f"Asked as “{asked}”: {', '.join(answers[item_row[10]])}.", item_row[6]]))
    return list(rows.values()), audit


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    # A row can answer for several cells; the first of them names it.
    named: set[str] = set()
    for item in audit:
        item["shared"] = [key for key in item.get("keys", []) if key in named]
        item["keys"] = [key for key in item.get("keys", []) if key not in named]
        named.update(item["keys"])
        for name in ("shared", "keys"):
            if not item[name]:
                del item[name]
    inputs = {"scan": SCAN, "words.tsv": sha256(HERE / "words.tsv")}
    summary = finish(STEM, HERE, "grainger-sind", rows, audit, seed=SEED, inputs=inputs, install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
