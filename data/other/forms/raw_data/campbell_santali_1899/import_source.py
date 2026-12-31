#!/usr/bin/env python3
"""Install Campbell, *A Santali-English Dictionary* (Pokhuria: Santal Mission Press, 1899).

``records.csv`` is the dictionary as a table, read by OCR from two scans of different copies: one
line to a printed entry, with its headwords ("Bạuṛaha (M.) | Bạuṛahi (F.)" where a brace joins
several) and its meaning.  ``corrections.csv`` lists what was put right against the page images.
README.md says how the table was made and what the audit records.

    python3 data/other/forms/raw_data/campbell_santali_1899/import_source.py --install
"""

from __future__ import annotations

import csv
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import arguments, finish, nfc, row, sha256  # noqa: E402

STEM = "20261231-campbell-santali"
SOURCE = "CSED"  # the siglum under which Rau 2019 cites it
PREFIX = "campbell1899santali"
LANGUAGE = "sa"
SEED = 1899
SUPPLEMENT = 677  # the page on which the alphabet starts again
GENDER = {"M.": "m", "F.": "f"}

# Words that keep their capital at the beginning of a meaning.
NAMES = set("""
    April Argemone August Bengali Bihar Bombay Brahman Brahmin Bursera Cashmere Ceylon China Christ Christian Christmas
    Combretum Deccani December Dom England English Epsilon Equisetum European Europeans February Friday Ganges God
    Gorakhpur Gossypium Hindi Hindu Hindui Hinduised Hinduized Hindus Hindustani India Indian January Jesus July June
    Kali Kharwar Krishna Laggera Mahadeo Mahommedan Mahommedans March Monday Moses Muhammadan Musalman November
    October Persian Phaseolus Raniganj Santal Santali Santals Satan Saturday Scottice September Sida Sir Siva Smilax St
    Sunday Thursday Tuesday Utricularia Venus Wednesday
""".split())
# A point that belongs to an abbreviation and stays at the end of a meaning: "etc.", the names of botanists.
AUTHORS = """
    Ait Anders Arg Beauv Bedd Benn Benth Bl Br Bth Buch Burm Cass Cuv Cyr Edgew Endl Fab Gaertn Gibs Ging Gloxin Gærtn Ham
    Hassk Hierw Jacq Jerd Juss Korth L'Herit Lam Lamk Less Lin Lindl Linn Ln Lour Miq Moq Mull Pers Poit Retz Rich
    Roxb Salisb Sauss Schult Semm Sm Soland Spreng Sw Thunb Vent Wall Wedd Wendl Willd Zucc
""".split()
ABBREVIATION = re.compile(rf"(?:\b(?:etc|sp|[ap]\. m)|(?<=\W )(?:[A-Z]|{'|'.join(AUTHORS)})|(?<=\w )(?:[A-Z]|{'|'.join(AUTHORS)}))\.$")
WHICH_SEE = re.compile(r"\s*\([qv]\. v\.\)?|,? which see\b|[,.]? q\. v\.")  # one of them is printed "(v. v."
# "To growl. to howl": the tail of a comma is often lost in print.  After a small word the point is a speck.
LOST_TAIL = re.compile(r"(?<![\w.])([A-Za-z]\w*)\. (?=[a-z]\w* ?|\w+$)")
NO_COMMA = set("a and in make of or the to".split())
SHORTENED = set("cf cor comp etc fil hook horask horssk indef lit met nov opp sp st sub var".split())
REFERENCE = re.compile(r"\s*\(?\b(?:Cf[.,]?|C\.(?= [a-zạ])|A\.(?= Khiciń))(?: ([^.()]+))?[.)]*,?(?=\s|$)")
FORM_OF = re.compile(
    r"^(?P<own>.*?)[\s,;.]*\b(?:(?:the|an?) )?(?P<kind>reciprocal|intensive|emphatic|abbreviated|short|weak|poetical) "
    r"(?:forms?|from) of \"?(?P<base>[^\",;.]+?)\"?(?:[,;.]+(?P<rest>.*)|(?: to| thou)\b.*)?$", re.I)
CORRUPTION = re.compile(
    r"^(?P<own>.*?)[\s,;]*\b(?:an? )?cor[.,] of\.? (?:the )?(?P<english>English ?)?(?:legal )?(?:terms?|words?)?"
    r"(?P<rest>.*)$", re.I)
KIND = {"reciprocal": "reciprocal", "intensive": "intensive", "emphatic": "emph", "poetical": "poetic"}
OPENING = (  # what the first words of a meaning say about the word
    (re.compile(r"an? (?:\w+ )?prefix\b", re.I), "prefix"), (re.compile(r"an affix|affixed to", re.I), "affix"),
    (re.compile(r"an? (?:\w+ )?particle(?! ?,)", re.I), "part"),
    (re.compile(r"(?:an )?(?:interjection|exclamation)\b", re.I), "interj"), (re.compile(r"imitative of", re.I), "onomatopoeia"))
VOICED = {"k̓": "g", "c̓": "j", "t̓": "d", "p̓": "b"}  # a checked consonant before the vowel of an ending

# Two names of one sept: the word before them goes with both.
TWO_NAMES = re.compile(r"^(Mạńjhi khil|Sada) (\S+) or (.+)$")

# References in which Campbell spells a word otherwise than in its own entry.
SPELT = {
    "baṭaṅ baṭaṅ": "paṭaṅ baṭaṅ", "hal boṭaṛiạ": "hal baṭoriạ", "boyo boyol": "boyol boyol", "candon": "candan",
    "ḍhombak̓": "ḍhumbak̓", "ḍhuḍhwạ": "ḍhuḍhuạ", "gabhãḍ": "gabhãnḍ", "ganḍuc̓ gunḍuc̓": "gandac̓ gunduc̓",
    "hosoc̓": "hosec̓", "bele jạru": "bele jạrum", "lodho dhoṛo": "lodo dhoṛo", "mohjud": "mạhjud", "ńolhot̓": "ńolhat̓",
    "piḍgạ": "piḍgạk̓", "phajet": "phajhet", "nana porkar": "nana parkar", "rambaṛ rombaṛ": "rambaṛ romboṛ",
    "rasok̓ marte": "rasak̓ marte", "sạkhiạt": "sạkhiyạt", "sạudạ": "saoda", "sahosi": "sahosia", "samphala": "samphola",
    "sarańjam": "sarańjan", "ṭolṭol": "ṭolmol", "ṭhokea bạjiạ̃": "ṭhokiã bạjiã", "enẽlgol": "enẽlngol",
}


# Forms whose base has several entries, the first of which is meant: "bad", "we two", "to bewitch", "to lead", "to peck".
FIRST_BASE = {"030a06", "362b02", "442a03", "646b06", "654a07"}
# Two words in one brace with a meaning each.
OWN_MEANING = {"146b08": ("bachelorhood", "spinsterhood")}


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def correct(records: list[dict], corrections: list[dict]) -> None:
    """Put the printed text in the place of what the OCR read."""
    by_number = {record["Record"]: record for record in records}
    for item in corrections:
        record = by_number[item["Record"]]
        if record[item["Field"]] != item["Read"]:
            raise ValueError(f"the reading is not the one that was corrected: {item}")
        record[item["Field"]] = item["Printed"]
        record["_read"] = True


def headwords(cell: str) -> list[tuple[str, tuple[str, ...]]]:
    """The words of an entry in small letters, each with its gender tag.

    ``Bạuṛaha (M.) | Bạuṛahi (F.)`` has two words; ``Aṭo, oṭo`` and ``Abuk (abukok̓)`` give the
    second one after a comma or in brackets.
    """
    found = {}
    for part in cell.split(" | "):
        gender = re.search(r" \(([MF]\.)\)$", part)
        part = part[: gender.start()] if gender else part
        names = TWO_NAMES.match(part)
        for form in [f"{names[1]} {name}" for name in names.groups()[1:]] if names else re.split(r"[(,]", part):
            form = nfc(form.lower()).strip(" .)")
            if form:
                found.setdefault(form, (GENDER[gender[1]],) if gender else ())
    return list(found.items())


def loose(form: str) -> str:
    """A word without accents, hyphens and spaces, to find the entry that a reference means."""
    letters = unicodedata.normalize("NFD", form.lower())
    return re.sub(r"[^a-z]", "", "".join(c for c in letters if not unicodedata.combining(c)))


def small(text: str) -> str:
    """The first letter small, unless it begins a name."""
    match = re.match(r"(\W*)([A-Z][\w'’]*)", text)
    if not match or match[2] in NAMES or len(match[2]) == 1 and match[2] not in "AO":
        return text
    return match[1] + match[2][0].lower() + text[match.end(1) + 1:]


def tidy(text: str) -> str:
    """The text of a meaning without its closing point, spaces beside a hyphen and commas left over by a removal."""
    text = re.sub(r"(?<=\w)(?: -|- )(?=\w)", "-", text)
    text = re.sub(r"\s+([,;.])", r"\1", re.sub(r"\s+", " ", text)).strip(" ,;").replace(".)", ")")
    text = re.sub(r"^[.,; ]+|([,;]) ?[,;.]+(?= |$)", r"\1", text)
    return text if ABBREVIATION.search(text) else text.rstrip(". ")


def ascii_only(text: str) -> bool:
    return all(char < "\x80" for char in text)


def references(text: str, known: set[str]) -> tuple[str, list[str]]:
    """The text without "Cf. …", and the words that Campbell refers to.

    "Cf. repec̓ ipicạk̓, to dispute, to altercate." goes on with the meaning: after the first word
    only a headword or a word with Santali letters is another reference.
    """
    found, kept, end = [], [], 0
    for match in REFERENCE.finditer(text):
        kept.append(text[end: match.start()])
        end = match.end()
        parts = [part.strip(" ;,\"") for part in re.split(r",? and |, |; ", match[1] or "")]
        for number, part in enumerate(filter(None, parts)):
            if number and ascii_only(part) and loose(part) not in known:
                kept.append("; " + ", ".join(parts[number:]) + ". ")
                break
            found.append(nfc(part.lower()))
    return "".join(kept) + text[end:], found


def commas(text: str) -> str:
    """The commas whose tail is lost, and the dots of "some…others", which Campbell sets off in several ways."""
    def comma(match: re.Match) -> str:
        word, after = match[1], text[match.end():]
        if word.lower() in SHORTENED or word in AUTHORS or len(word) == 1:
            return match[0]
        return word + (" " if word.lower() in NO_COMMA or re.match(r"(?:and|of|or)\b", after) else ", ")
    return re.sub(r"\s*…\s*", " … ", LOST_TAIL.sub(comma, text))


def senses(text: str) -> str:
    """"(1) Time. (2) Possession." and "1. Time; 2. possession." as "time; possession"."""
    text = commas(text)
    if text.startswith("1. "):
        text = re.sub(r"(^|; )\d\. ", r"\1", text)
    parts = [part.strip() for part in re.split(r"(?:^|(?<=\s))\(\d\)\.?\s*", text) if part.strip()]
    text = "; ".join(small(tidy(part)) for part in parts) if len(parts) > 1 else small(tidy(text))
    return text + ")" * (text.count("(") - text.count(")"))  # three brackets are not closed in print


def analyse(printed: str, known: set[str]) -> dict:
    """What an entry says: its meaning, the words it refers to, and what it calls the word itself."""
    text = re.sub(r"&c(?:\.,|,\.|,,|,)", "etc.,", printed).replace("&c.", "etc.").replace("&c", "etc.")
    text = WHICH_SEE.sub("", text)
    text = text.replace(")", "") if ")" in text and "(" not in text else text  # "of ḍanḍom q. v.)"
    entry = dict(references=[], tags=[], etymology="", base="", kind="", own="", rest="")
    if match := CORRUPTION.match(text):  # Prison, cor. of the English "guard."
        words, after = re.match(r'"?([^",;.]*(?:, and \w+)?)[",;.]*(.*)$', match["rest"].strip()).groups()
        words = [word.strip() for word in words.split(", and ") if word.strip()]
        entry["etymology"] = f"Corruption of English {' and '.join(f'“{word}”' for word in words) or 'word'}."
        entry["tags"] = ["loanword"]
        entry["gloss"] = senses(match["own"]) or senses("; ".join([*words, *filter(None, [after.strip()])]))
        return entry
    text, entry["references"] = references(text, known)
    entry["tags"] = [tag for pattern, tag in OPENING if pattern.match(text.strip())]
    if (match := FORM_OF.match(text)) and loose(match["base"]) in known:  # Reciprocal form of hoyo; to shave each other.
        entry.update(base=nfc(match["base"].lower()).strip(), kind=match["kind"].lower(),
                     own=senses(match["own"]), rest=senses(match["rest"] or ""))
    entry["gloss"] = senses(text)
    return entry


def short(gloss: str) -> str:
    """A meaning to quote inside another one: its first senses."""
    while len(gloss) > 60 and re.search(r"[,;] ", gloss):
        gloss = re.split(r"[,;] (?!.*[,;] )", gloss)[0]
    return gloss


def similar(one: str, other: str) -> float:
    """Share of the letters that two words have in common, in the same order."""
    a, b = loose(one), loose(other)
    if not a or not b:
        return 0.0
    line = [0] * (len(b) + 1)
    for x in a:
        before = 0
        for place, y in enumerate(b, 1):
            before, line[place] = line[place], before + 1 if x == y else max(line[place], line[place - 1])
    return 2 * line[-1] / (len(a) + len(b))


def alike(one: str, other: str) -> bool:
    """Two spellings of a word; o and u, e and i often change places (``uku``, ``oko``)."""
    if min(len(loose(one)), len(loose(other))) < 4 and abs(len(loose(one)) - len(loose(other))) > 1:
        return False  # Mase. Cf. ma.
    high = str.maketrans("ui", "oe")
    return max(similar(one, other), similar(loose(one).translate(high), loose(other).translate(high))) >= 0.6


def with_ending(base: str) -> set[str]:
    """``abukok̓`` beside ``abuk``, ``sujok̓`` beside ``suc̓``: the verb with the ending -ok̓; ``ajak̓`` beside ``ac̓``."""
    voiced = base[:-2] + VOICED[base[-2:]] if base[-2:] in VOICED else base
    return {stem + ending for stem in (base, voiced) for ending in ("ok̓", "k̓", "jok̓", "yok̓", "gok̓", "ak̓")}


def infixed(base: str, form: str) -> bool:
    """``apaṛak̓`` beside ``aṛak̓``: -p- after the first vowel makes the reciprocal."""
    letters, first = loose(form), re.match(r"([^aeiou]*[aeiou])(.*)$", loose(base))
    return bool(first) and any(letters == first[1] + "p" + vowel + first[2] for vowel in "aeiou")


def relation(form: str, word: str, entry: dict) -> str:
    """How a word that only refers to another one belongs to it; ``entry`` is the other one's."""
    asking, target = form.split(" "), word.split(" ")
    if len(asking) > len(target) and any(asking[k: k + len(target)] == target for k in range(len(asking))):
        return "parent"  # Adra ạdri. Cf. adra.
    if form in with_ending(word):
        return "parent"
    if infixed(word, form):
        return "reciprocal"
    others = [word, *(other for other, _ in entry["words"])]
    if any(loose(form) == loose(other) for other in others):
        return "variant"
    if len(asking) < len(target) and any(similar(form, part) > 0.7 for part in target):
        return ""  # Phosol. Cf. dhoṅgol phosol.
    return "variant" if any(alike(form, other) for other in others) else ""


def build(records: list[dict]) -> tuple[list[list[str]], list[dict]]:
    entries = [dict(record=record, words=headwords(record["Headwords"]), main=int(record["Page"]) < SUPPLEMENT)
               for record in records]
    exact, near = defaultdict(list), defaultdict(list)
    for entry in entries:
        for form, _ in entry["words"]:
            exact[form].append(entry)
            near[loose(form)].append(entry)
    known = set(near) - {""}
    for entry in entries:
        entry.update(analyse(entry["record"]["Meaning"], known))

    def find(word: str, asking: dict) -> list[dict]:
        """The entries that a reference may mean, the likeliest ones only."""
        word = SPELT.get(word, word)
        for table, key in ((exact, word), (near, loose(word))):
            found = [entry for entry in table.get(key, []) if entry is not asking]
            if not found:
                continue
            for better in (lambda entry: entry["gloss"],
                           lambda entry: loose(entry["words"][0][0]) == loose(word),
                           lambda entry: entry["main"] or not asking["main"],
                           lambda entry: any(form in entry["references"] for form, _ in asking["words"])):
                found = [entry for entry in found if better(entry)] or found
            return found
        return []

    def resolve(entry: dict, depth: int = 0) -> list[tuple[dict, str]]:
        """The entries that hold the meaning of one that only says "Cf.", and the word that names each."""
        found = []
        for word in entry["references"]:
            for target in find(word, entry):
                goals = [(target, word)] if target["gloss"] else resolve(target, depth + 1) if depth < 3 else []
                found += [goal for goal in goals if goal[0] is not entry and goal[0] not in [item for item, _ in found]]
        return found

    def key_of(entry: dict) -> str:
        return f"{PREFIX}:{entry['record']['Record']}"

    rows, audit = [], []
    for entry in entries:
        record, words, key = entry["record"], entry["words"], key_of(entry)
        item = {"record": record["Record"], "page": int(record["Page"]), "status": "installed", "keys": [],
                "raw": f"{record['Headwords']}: {record['Meaning']}"}
        if record.get("_read"):
            item["corrected"] = True
        audit.append(item)
        gloss, notes, tags, parents, variant_of = entry["gloss"], [], list(entry["tags"]), [], ""
        if gloss:
            if entry["references"]:
                notes.append(f"Cf. {', '.join(entry['references'])}.")
            if entry["base"]:
                bases = find(entry["base"], entry)
                if entry["kind"] == "reciprocal":  # that of a verb, not of a noun that is spelt like it
                    bases = [base for base in bases if base["gloss"].startswith("to ")] or bases
                bases = bases[:1] if record["Record"] in FIRST_BASE else bases
                statement = f"{entry['kind']} form of {entry['base']}"
                quoted = " or ".join(f"‘{short(base['gloss'])}’" for base in bases if base["gloss"])
                quoted = f"{statement} {quoted}".strip()
                if entry["own"]:
                    gloss = "; ".join(filter(None, [entry["own"], entry["rest"]]))
                elif entry["rest"] and not re.match(r"(?:used|applied)\b", entry["rest"]):
                    gloss = entry["rest"]
                else:
                    gloss = ", ".join(filter(None, [quoted, entry["rest"]]))
                if gloss[: len(statement)] != statement:
                    notes.append(f"{statement[0].upper()}{statement[1:]}.")
                tags += filter(None, [KIND.get(entry["kind"])])
                if len(bases) == 1:
                    parents = [key_of(bases[0])]
                item["form_of"] = [base["record"]["Record"] for base in bases]
        else:
            if not entry["references"]:
                item["status"] = "no meaning"
                continue
            targets = resolve(entry)
            item["refers_to"] = [target["record"]["Record"] for target, _ in targets]
            if not targets:
                item["status"] = "reference not found"
                continue
            if any(infixed(word, words[0][0]) for word in entry["references"]):  # the reciprocal of a verb, not of a noun
                targets = [goal for goal in targets if goal[0]["gloss"].startswith("to ")] or targets
            listed = {form for target, _ in targets for form, _ in target["words"]}
            words = [(form, gender) for form, gender in words if form not in listed]
            if not words:
                item["status"] = "listed with the entry that it refers to"
                continue
            meanings = list(dict.fromkeys(target["gloss"] for target, _ in targets))
            gloss = "; ".join(meanings)
            notes.append(f"Campbell gives only “Cf. {', '.join(entry['references'])}”.")
            if len(targets) > 1:
                item["status"] = "reference to several entries"
                if len(entry["references"]) == 1 and len(meanings) > 1:
                    notes.append("That word has several entries; their meanings are given here together.")
            else:
                target, word = targets[0]
                link = relation(words[0][0], SPELT.get(word, word), target)
                item["link"] = link or "none"
                variant_of = key_of(target) if link == "variant" else ""
                parents = [key_of(target)] if link in ("parent", "reciprocal") else []
                tags += ["reciprocal"] if link == "reciprocal" else []
        for place, (form, gender) in enumerate(words):
            own = key if place == 0 else f"{key}:v{place + 1}"
            derived = place > 0 and form in with_ending(words[0][0])
            gloss = OWN_MEANING[record["Record"]][place] if record["Record"] in OWN_MEANING else gloss
            rows.append(row(
                LANGUAGE, form, gloss, f"{SOURCE}[p. {record['Page']}]", own,
                notes=" ".join(notes), etymology=entry["etymology"],
                variant_of="" if derived else variant_of or (key if place else ""),
                parents=[key] if derived else [] if place else parents, tags=[*gender, *tags]))
            item["keys"].append(own)
    return rows, audit


def main() -> None:
    options = arguments(__doc__)
    records = read(HERE / "records.csv")
    correct(records, read(HERE / "corrections.csv"))
    rows, audit = build(records)
    summary = finish(STEM, HERE, "campbell", rows, audit, seed=SEED, install=options.install,
                     inputs={name: sha256(HERE / name) for name in ("records.csv", "corrections.csv")})
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
