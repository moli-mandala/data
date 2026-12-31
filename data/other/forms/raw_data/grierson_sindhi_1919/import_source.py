#!/usr/bin/env python3
"""Install the Sindhi, Lasi, Lari, Kachchhi and Khetrani words of the Linguistic Survey of India, vol. VIII, part I.

list.tsv            the Survey's 241 words and sentences in standard Sindhi, Lasi, Lari and Kachchhi, pp. 214-231
additions.tsv       words of the standard Sindhi, Lari and Kachchhi columns that Jambu lacked; it has the
                    others from the Survey's volume I, part 2 (1928), which prints the three columns again
sentence-words.tsv  words taken out of the sentences 220-241 and the postpositions
vocabulary.tsv      the lists of Lari and Lasi words, pp. 173-177 and 162-163
khetrani.tsv        the Khetrani vocabulary, pp. 373-379

README.md explains the spelling and what is left out.

    python3 data/other/forms/raw_data/grierson_sindhi_1919/import_source.py --install
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, row, sha256, tabbed  # noqa: E402
from survey_list import answers, from_sentences  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20261231-grierson-sindhi"
SOURCE = "grierson1919lsi8"
SCAN = "https://archive.org/details/in.ernet.dli.2015.227024"
SEED = 1919

LARI = dialect_tag("S", "la", "Lari")
VARIETIES = {"Standard": ("S", ""), "Lasi": ("lasi", ""), "Lari": ("S", LARI), "Kachchhi": ("kcch", "")}
# The first number on each pair of facing pages; Lari and Kachchhi stand on the right-hand page.
PAGES = {1: 214, 26: 216, 53: 218, 80: 220, 107: 222, 134: 224, 161: 226, 188: 228, 215: 230}

# Forms of the list with a meaning of their own, and what the book says of a form.
GLOSSES = {
    "barkatᵃ": "one (in counting)", "barkhatᵃ": "one (in counting)", "barkhᵘ": "one (in counting)",
    "wanī": "bride", "kũwārᵉ": "bride", "ṭā̃ḍō": "live coal", "bbakiriū̃": "she-goats", "hariṇiū̃": "female deer (plural)",
}
FEMININE = {"wanī", "kũwārᵉ", "bbakiriū̃", "hariṇiū̃"}
NOTES = {
    ("Lari", 79, "vē"): "The root is veh.", ("Lari", 82, "bī"): "The root is beh.",
    ("Lari", 84, "ḍḍē"): "The root is ḍḍi.", ("Standard", 84, "ḍḍē"): "The root is ḍḍi.",
}

GRAMMAR = {"m.": "noun m", "f.": "noun f", "n.": "noun", "v.": "verb", "adj.": "adj", "adv.": "adv", "adj., adv.": "adj adv",
           "postpos.": "postp", "pron.": "pron", "interj.": "interj", "num.": "num"}
# Words of vocabulary.tsv without a word class, or with a meaning that needs other words.
WORDS = {
    "ā̃": ("you (plural)", "pron 2pl obl", "The oblique case of the plural of tū̃ ‘thou’."),
    "ā̃ī̃": ("you (plural)", "pron 2pl", "The plural of tū̃ ‘thou’."),
    "ā̃ṭō": ("", "noun", None), "bbījō": ("second; another, different", "adj", None),
    "chãbaṛᵃ-kāṭhī": ("", "noun", "The same as chhimkiṇī."), "chhimkiṇī": ("", "noun f", "The same as chãbaṛᵃ-kāṭhī."),
    "jiᵃ̃": ("", "adv", None), "tiᵃ̃": ("", "adv", None), "khīrᵃ": ("", "interj", None), "piṇᵉ": ("", "adv", None),
    "iᵘ": ("this, he (near)", "pron prox", "Feminine iᵃ; oblique singular inᵃ."),
    "ū 2": ("that, he", "pron dist", "Plural ū or ūᵉ."),
    "kēō": ("what, which", "pron interr", None), "kōhᵘ 1": ("what", "pron interr", None), "kujjāṛō": ("what", "pron interr", None),
    "kōhᵘ 2": ("why", "adv interr", None), "kī̃": ("how, in what way", "adv interr", None),
    "mahãdēriṛō": ("a little before another in time or place; somewhat earlier, a short time ago; a little forward, a little in front",
                   "adj adv", None),
    "bbehãdō": ("bringing the bride home from her relations after the honeymoon", "noun m", None),
    "ayī": ("she-goat", "noun f sg", None), "mā": ("mother", "noun f", None), "pē": ("father", "noun m", None),
    "phushiṇī": ("cat", "noun f", None), "tārā": ("star", "noun m", "For tārō."),
    "gharaṇᵘ": ("to walk", "verb", None), "gẽhaṇᵘ": ("to buy", "verb", "Past participle ggīṛō. A Lari word as well."),
    "jjērō": ("fire", "noun m", None), "ghāṭō": ("much, very", "adj", "Standard Sindhi has ghaṇō."),
    "ḵẖāṣō": ("good", "adj", None), "khū̃haṛᵘ": ("well (for water)", "noun m", None),
    "mā̃dahᵉ": ("before, in front of", "adv", "Lari has mā̃dᵉ."),
    "khāwāraṇᵘ": ("to eat", "verb", "The book takes it for an irregular causative."),
    "uggāraṇᵘ": ("to spend", "verb", "In standard Sindhi it means ‘to chew the cud’."),
    "vēsᵘ": ("robe", "noun m", "In standard Sindhi it means ‘disguise’."),
    "uchhaṇᵘ": ("to arise", "verb", "For uthaṇᵘ."),
    "bhuṇaṇᵘ": ("to roam", "verb", "The past participle forms intensive compounds, as in bhuṇō likhaṇᵘ ‘to keep on writing’."),
    "chhī": ("fie, tush; the sound by which cattle are called to water", "interj",
             "Phrase: chhī karaṇᵘ ‘(of a child) to make water’."),
    "ggarᵉ": ("to, near, with", "postp", "Phrase: ggarᵉ laggaṇᵘ ‘to embrace’. Compare gganē and ggarō."),
    "ggarō": ("neck, bosom", "noun m", "Phrase: ggarē laggaṇᵘ ‘to embrace’."),
    "ṭāmiṛī": ("copper pot", "noun f", "Phrase: ṭāmiṛī haṇaṇᵘ ‘to be sunburnt; to be fired with rage’."),
    "ṭhō̃giṛō": ("knock on the head with a knuckle", "noun m", "Phrase: ṭhō̃giṛō haṇaṇᵘ ‘to pick lice from the head’."),
}

VARIANT_OF = {"phushiṇī": f"{SOURCE}:list:71:lasi"}  # the list has phūshiṇī

# Khetrani: the meaning in the order of ordinary English, where the book puts the noun first.
MEANINGS = {
    "Boar (wild)": "wild boar", "Camel, m.": "male camel", "Camel, f.": "female camel", "Camel (herd of)": "herd of camels",
    "Camel (young)": "young camel", "Caravan (large)": "large caravan", "Caravan (small)": "small caravan",
    "Cousin (son of paternal uncle)": "cousin (son of the father’s brother)", "Dāl (masūr)": "lentils (masūr)",
    "Deer (i.e. ravine deer or gazelle)": "ravine deer, gazelle", "Dove (grey)": "grey dove",
    "Flock (sheep or goats)": "flock (of sheep or goats)", "Fly": "fly (insect)", "Fowl (domestic)": "fowl (domestic)",
    "Ghī": "ghee", "Goat, m.": "he-goat", "Goat, f.": "she-goat", "Goat (kid)": "kid (young goat)",
    "Jawār (millet)": "millet (jowar)", "Kite": "kite (bird)", "Leek (wild)": "wild leek", "Mark̲h̲ōr": "markhor (wild goat)",
    "Nephew (brother's son)": "nephew (brother’s son)", "Ōbārā (the bird, Otis Houbara)": "houbara bustard",
    "Olive-tree (wild)": "wild olive-tree", "Onion (wild)": "wild onion", "Pagṛī": "turban", "Powder (gun-)": "gunpowder",
    "Race (horse-)": "horse-race", "Right-hand": "right hand", "Torrent-bed (small)": "small torrent-bed",
    "Left (-hand)": "left", "Right (-hand)": "right", "50": "fifty", "60": "sixty", "70": "seventy", "80": "eighty",
    "90": "ninety", "100": "hundred", "Thou": "you (singular)", "You": "you (plural)", "He, this": "this, he (near)",
    "He, that": "that, he (far)", "Mine": "my, mine", "Thine": "your, yours (singular)", "His, of this": "his, of this",
    "Well": "well (for water)", "Fast": "fast, fasting", "Dear": "dear, expensive",
}
PRONOUNS = {"We": "1pl", "Thou": "2sg", "You": "2pl", "He, this": "prox", "He, that": "dist", "Mine": "1sg gen",
            "Thine": "2sg gen", "His, of this": "3sg gen", "What?": "interr", "Which?": "interr"}
SECTIONS = {"noun": "noun", "adjective": "adj", "numeral": "num", "pronoun": "pron", "verb": "verb", "adverb": "adv"}
KHETRANI_NOTES = {
    "asē": "", "peū": "", "abbā": "Used by children.", "lāwan": "Past tense lāas ‘he touched’.", "ēthā̃": "Literally “this place”.",
    "chālī ta dah": "Literally “forty and ten”.", "saṭh ta dah": "Literally “sixty and ten”.",
    "chār vīhā̃": "Literally “four twenties”.", "chār vīhā̃ dah": "Literally “four twenties, ten”.",
    "bā": "The book says that the other numerals up to forty are those of Lahnda.",
}
SAME_WORD = {  # two spellings of one word, where the book lists synonyms in the same way
    "mēhī": "mē̃h", "tarwāl": "talwār", "tūhā": "tāhā", "tā̃jā": "thā̃jā", "bī": "bīā", "vijraī": "vijhāī", "het-vich": "het",
}


def page(item: int, variety: str) -> int:
    return PAGES[max(first for first in PAGES if first <= item)] + (variety in ("Lari", "Kachchhi"))


def cite(where: str) -> str:
    return f"{SOURCE}[{where}]"


def plain(meaning: str) -> str:
    """The meaning without the article before its first word."""
    meaning = meaning.replace("(trans.)", "(transitive)").replace("(intrans.)", "(intransitive)").replace("(intr.)", "(intransitive)")
    return re.sub(r"^(?:an?|the) (?=\w)(?!little)", "", meaning).replace("'", "’")


def survey_list(rows: list, audit: list) -> None:
    extra: dict[tuple, dict] = {}
    for line in tabbed(HERE / "additions.tsv"):
        extra[int(line["Item"]), line["Variety"], line["Form"].lower()] = line
    lines = {int(line["Item"]): line for line in tabbed(HERE / "list.tsv")}
    for item, line in lines.items():
        for variety, (language, dialect) in VARIETIES.items():
            printed = line[variety]
            if not printed:
                continue
            record = {"record": f"{SOURCE}:list:{item}:{variety.lower()}", "raw": f"{line['English']} | {printed}"}
            prompt, forms = answers(item, lines, variety)
            if variety != "Lasi":
                forms = [form for form in forms if extra.pop((item, variety, form), None) is not None]
            if prompt["Not_Installed"] or not forms:
                status = f"not installed: {prompt['Not_Installed']}" if prompt["Not_Installed"] else \
                    "in Jambu from the Survey’s volume I, part 2 (1928)"
                audit.append({**record, "status": status})
                continue
            keys = []
            for number, form in enumerate(forms, 1):
                key = record["record"] + (f":{number}" if number > 1 else "")
                gloss = GLOSSES.get(form, prompt["Gloss"])
                tags = [*prompt["Tags"].split(), "f" if form in FEMININE else "", "multiword-expression" if " " in form else "", dialect]
                rows.append(row(language, form, gloss, cite(f"p. {page(item, variety)}, item {item}"), key,
                                notes=" ".join(filter(None, [NOTES.get((variety, item, form)), REMARKS.get((item, variety, form))])),
                                tags=tags))
                keys.append(key)
            audit.append({**record, "status": "ingested", "keys": keys})
    if extra:
        raise ValueError(f"additions.tsv names forms that the list does not have: {list(extra)}")


def vocabulary(rows: list, audit: list) -> None:
    for number, line in enumerate(tabbed(HERE / "vocabulary.tsv"), 1):
        language, dialect = VARIETIES[line["Variety"]]
        key = f"{SOURCE}:{line['Variety'].lower()}:{number}"
        words = line["Word"].split("; ")
        first = re.sub(r" \([mf]\.\)$", "", words[0])
        gloss, tags, note = WORDS.get(first, ("", "", None))
        gloss = gloss or plain(line["Meaning"])
        tags = tags or GRAMMAR[line["Grammar"]]
        if note is None:
            note = re.sub(r"\bpast part\. ", "past participle ", line["Remark"])
            note = "" if re.match(r"item|Parable|also Lāṛī|both in", note) else re.sub(r"^\w", lambda m: m[0].upper(), note)
            note = re.sub(r"\bCf\. ", "Compare ", note)
            note += "." if note and note[-1] != "." else ""
        keys = []
        for turn, word in enumerate(words, 1):
            gender = re.search(r" \(([mf])\.\)$", word)
            form = re.sub(r" \([mf]\.\)$| \d$", "", word)
            keys.append(key + (f":v{turn}" if turn > 1 else ""))
            rows.append(row(language, form, gloss, cite(f"p. {line['Page']}"), keys[-1], notes=note if turn == 1 else "",
                            variant_of=key if turn > 1 else VARIANT_OF.get(form, ""), tags=[*tags.split(), gender[1] if gender else "", dialect]))
        audit.append({"record": key, "status": "ingested", "keys": keys,
                      "raw": " | ".join([line["Variety"], *(line[name] for name in ("Word", "Grammar", "Meaning", "Remark"))])})


def khetrani(rows: list, audit: list) -> None:
    for number, line in enumerate(tabbed(HERE / "khetrani.tsv"), 1):
        key, meaning, section = f"{SOURCE}:khetrani:{number}", line["Meaning"], line["Section"]
        gloss = MEANINGS.get(meaning) or plain(meaning[0].lower() + meaning[1:]).rstrip("?")
        gloss = f"to {gloss}" if section == "verb" else gloss
        tags = [SECTIONS[section], *PRONOUNS.get(meaning, "").split()]
        if meaning.endswith("?") and "interr" not in tags:
            tags.append("interr")
        if gender := re.search(r", ([mf])\.$", meaning):
            tags.append(gender[1])
        remark = line["Remark"]
        if section == "verb" and remark == "past participle":
            tags, remark = [*tags, "pp"], ""
        if remark == "the book adds a question mark":
            tags.append("uncertain")
        remark = KHETRANI_NOTES.get(line["Word"], f"{remark[0].upper()}{remark[1:]}." if remark else "")
        keys: list[str] = []
        by_form: dict[str, str] = {}
        for turn, word in enumerate(line["Word"].split("; "), 1):
            form = word.removesuffix(", -ī")
            feminine = "Feminine in -ī." if form != word else ""
            keys.append(key + (f":{turn}" if turn > 1 else ""))
            by_form[form] = keys[-1]
            extra = ["f"] if form == "harnī" else ["multiword-expression"] * (" " in form)
            rows.append(row("khet", form, gloss, cite(f"p. {line['Page']}"), keys[-1],
                            notes=" ".join(filter(None, [KHETRANI_NOTES.get(form, remark), feminine])),
                            variant_of=by_form.get(SAME_WORD.get(form, ""), ""), tags=[*tags, *extra]))
        audit.append({"record": key, "status": "ingested", "keys": keys,
                      "raw": " | ".join(line[name] for name in ("Section", "Meaning", "Word", "Remark"))})


REMARKS = {(int(line["Item"]), line["Variety"], line["Form"].lower()): line["Remark"] for line in tabbed(HERE / "additions.tsv")}


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows: list[list[str]] = []
    audit: list[dict] = []
    survey_list(rows, audit)
    from_sentences(HERE / "sentence-words.tsv", VARIETIES, SOURCE, page, rows, audit)
    vocabulary(rows, audit)
    khetrani(rows, audit)
    return rows, audit


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"scan": SCAN, **{path.name: sha256(path) for path in sorted(HERE.glob("*.tsv"))}}
    summary = finish(STEM, HERE, "grierson-sindhi", rows, audit, seed=SEED, inputs=inputs, install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
