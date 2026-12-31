#!/usr/bin/env python3
"""Install the Gutob, Gtaʔ, Remo, Ho, Sora, Santali and Korku Living Dictionaries.

``<name>-entries.jsonl.gz`` holds the lexical fields of each public snapshot (export_snapshot.py).
Words and phrases are installed; sentences, commands and other whole clauses are not, nor are the
Remo entries that copy Bhattacharya 1968, which Jambu has from its own source.  An entry recorded
several times with the same form and gloss is one row that cites every entry.

    python3 data/other/forms/raw_data/munda_living_2026/import_source.py --install
"""

from __future__ import annotations

import gzip
import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import arguments, finish, row, sha256, split_top_level, squeeze  # noqa: E402

STEM = "20261231-{}-living"
# language ID, sample seed, SHA-256 of the public <name>.db.gz retrieved on 2026-12-31
DICTIONARIES = {
    "gutob": ("gu", 13338, "2f4618de"),
    "gta": ("gt", 6378, "207e18ef"),
    "remo": ("re", 5138, "7702654f"),
    "ho": ("ho", 3029, "f5939af7"),
    "sora": ("so", 1417, "b84ffed8"),
    "santali": ("sa", 463, "06a938dc"),
    "korku": ("ko", 69, "96d7bb4a"),
}
DIALECTS = {
    ("gta", "Hill"): "dialect:gt:living-gta-hill:Hill",
    ("gta", "Plains"): "dialect:gt:living-gta-plains:Plains",
    ("gta", "Hill-Plains mixed/transitional"): "dialect:gt:living-gta-transitional:Hill%E2%80%93Plains%20transitional",
    ("remo", "Hill Remo"): "dialect:re:bhattacharya1968bonda-hill:Hill%20Bondo",
    ("remo", "Hill Remo, from Oriya"): "dialect:re:bhattacharya1968bonda-hill:Hill%20Bondo",
    ("sora", "West Bengal Sabar"): "dialect:so:living-sora-west-bengal:West%20Bengal%20Sabar",
    ("sora", "Lanjia Sor"): "dialect:so:living-sora-lanjia:Lanjia%20Sora",
    ("sora", "Lanjia-sor"): "dialect:so:living-sora-lanjia:Lanjia%20Sora",
    ("santali", "Singhbhum"): "dialect:sa:zoller-sa-singhbhum:Singhbhum",
    ("santali", "Assam Santali"): "dialect:sa:living-santali-assam:Assam",
}

POS = {"n": "noun", "v": "verb", "adj": "adj", "adv": "adv", "pro": "pron", "pron": "pron", "no": "num",
       "q": "interr", "interr.pro": "pron interr", "quan": "quantifier", "det": "determiner", "prep": "adposition",
       "adp": "adposition", "post": "adposition", "prepositional phrase": "adposition", "conj": "conj",
       "int": "interj", "exclamation": "interj", "exclamative": "interj", "evocative": "part", "imp": "impv",
       "poss": "poss", "pr.n": "proper-noun", "n pl": "noun pl", "adverbial affix": "affix",
       "verbal affix": "affix", "noun": "noun", "verb": "verb", "adjective": "adj", "adverb": "adv",
       "preposition": "adposition", "conjunction": "conj"}
DOMAINS = {"verbs": "verb", "adjectives": "adj", "pronouns": "pron", "numerals": "num", "adverbs": "adv",
           "adpositions": "adposition", "postpositions": "adposition", "interjections": "interj",
           "conjunctions": "conj", "quantifiers": "quantifier", "kin terms": "kinship", "abstract nouns": "noun",
           "people/kinship": "kinship", "kinship": "kinship", "reduplicated": "reduplicated",
           "reduplication": "reduplicated", "number": "num"}
LABELS = {"vb": "verb", "v": "verb", "vt": "verb tr", "vi": "verb intr", "tr.vb": "verb tr", "itr.vb": "verb intr",
          "tr": "tr", "itr": "intr", "n": "noun", "adj": "adj", "adv": "adv", "pl": "pl", "plural": "pl", "sg": "sg"}
LABEL = re.compile(r"\s*\((" + "|".join(re.escape(label).replace(r"\.", r"\.\s?") for label in
                                         sorted(LABELS, key=len, reverse=True)) + r")\.?\)")

# A gloss that is a whole clause: a pronoun or determined subject with its verb, or a command.
CLAUSE = re.compile(
    r"^\W*(?:(?:I|you|he|she|we|they|it)\s+(?!(?:two|all|both|or|and|obj|she|goat|buffalo|means|\d\S*|ourselves)\b)[a-z]"
    r"|(?:I'll|I'm|it's|he's|she's|let's|let us|don't|do not)\b|there is\b|here is\b"
    r"|(?:we|you|they)\s(?:two|all|both)\s(?:is|are|was|were|will|have|has|had|do|did|can)\b|when the\b|(?:the|two)\s(?:[\w-]+\s){0,3}?(?:is|are|was|were|has|have|will)\b"
    r"|(?:this|that|his|her|my|your)\s(?:[\w-]+\s){0,10}?(?:is|are|was|were|has|have|will)\b"
    r"|(?:what|where|who|when|how)\s+(?:is|are|was|were|do|does|did)\b)", re.IGNORECASE)
# Words that keep their capital: calendar, faiths, peoples, places, names of plants and fish, "I".
NAMES = re.compile(r"(?:April|August|December|February|January|July|June|March|May|Sept(?:ember)?|(?:Sun|Mon|Tues|Wednes|Thurs|Fri|"
                   r"Satur)day|God|I|Indian|Hindu|Desia|Magur|Orda|Boyla|Bhatra|Kandh|Brahmin|China|OK|MLA)\b")
NO_GLOSS = {"id to be determined",  # the dictionary's own placeholder, and two glosses that only repeat the word
            "dãhadãhalata", "aki"}
# Slips of typing in the glosses.
GLOSS_REPAIRS = [(r"<([^<>]*)>(?= \w)", r"(\1)"), (r"\s*//\s*", ", "), (r",\s*,", ","), (r"(?<=\w)_(?=\))", ""), (r";(?=\w)", "; "),
                 (r"^([^()]*)\)$", r"\1"), (r"(?<=[a-z])- (?=\w)", "-"), (r"(?<=\w)-$", ""), (r"\b1st(?=[A-Z])", "1st "),
                 (r"^([^'‘]*)'$", r"\1"), (r"‘(\w+)'", r"‘\1’"), (r"^sed in\b", "used in"), (r"(?<=north) >", " to")]
NOT_LEXICAL = {"my name is", "[it] is one hundred [kilometers]", "food be obstructed in my throat while eating",
               "our district… our village"}

# Verbs whose "to" or "be" stands at the end without a comma ("chop to, with axe", "proud be").
STRANDED = [(r"^([\w ]+), (cause|want|try) to$", r"to \2 to \1"), (r"^([\w ]+), has to$", r"has to \1"),
            (r"^pieces, bring to$", "to bring to pieces"), (r"^squeeze, tight to$", "to squeeze tight"),
            (r"^wounded, be to$", "to be wounded"), (r"^break, spoiled be$", "to break, be spoiled"),
            (r"^(?:be )?(\w+)(?: to)? be(?=,|$)", r"to be \1"),
            (r"^(?!.*\bup to\b)(?!(?:in|due|has|according|where)\b)((?:\w+ ){0,2}\w+(?:, \w+)?) to(?=$|, (?:with|to)\b)", r"to \1")]

# Botanical names that the Gtaʔ dictionary runs together ("Azadirachtaindica").
GENUS = re.compile(r"\b(Alangium|Alternanthera|Andrographis|Anogeissus|Anthocephalus|Ardisia|Aristolochia|"
                   r"Azadirachta|Barleria|Buchnania|Capparis|Careya|Caryota|Caryplolepis|Casytha|Catharanthus|"
                   r"Cissus|Cleistanthus|Coelognathus|Dalbergia|Dendropthoe|Desmodium|Dillenia|Diplocyclos|"
                   r"Euploea|Ficus|Glycosmis|Grewia|Haldinia|Hiptage|Holarrhena|Hypericum|Ichnocarpus|Lannea|"
                   r"Ludwigia|Millettia|Myrtagyna|Olax|Phyllanthus|Pterocarpus|Pygmaeopremna|Solanum|Soymida|"
                   r"Streblus|Symphorema|Terminalia|Tragia|Urginea|Ventilago|Vernonia|Vitex|Xylia|Zingiber|"
                   r"Ziziphus|or(?=Phyll))(?!aceae)(?=[a-zP])")

# What the entry notes say beyond the date, place, transcriber, list number and image credits.
NOTES = {
    "from Hindi": ("", "From Hindi", "loanword"),
    "from English": ("", "From English", "loanword"),
    "from Hindi/English": ("", "From Hindi or English", "loanword"),
    "(trans.)": ("", "", "tr"),
    "(verbal affix)": ("", "", "affix"),
    "(verbal suffix)": ("", "", "suffix"),
    "(intrans.); 2. verb (trans.)": ("sense 1 is intransitive, sense 2 transitive", "", ""),
    "(rengeʔ also means 'hungry')": ("rengeʔ also means ‘hungry’", "", ""),
    "final glottal is artifact of elicitation and not etymological. Includes combining form for 'hand, arm' -si":
        ("the final glottal stop is an artefact of elicitation; includes the combining form -si ‘hand, arm’", "", ""),
    "causative in form, middle in inflection": ("causative in form, middle in inflection", "", ""),
    "-kul is combining form for rice or porridge": ("-kul is the combining form for rice or porridge", "", ""),
    "-sa ‘fruit'": ("-sa ‘fruit’", "", ""),
    "-se ‘fire'": ("-se ‘fire’", "", ""),
    "same as Olive Ridley sea turtle": ("also of the Olive Ridley sea turtle", "", ""),
}
RECORDING = re.compile(
    r"<[^>]*>|'?\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\. \d+, ?\d{4}'*"
    r"|^(?:AN|BP|Adj|Adv|Pro|Cult|Num|AdP|HU|Col|O|NP|b) ?\d*\s*;|\d+/\d+/\d+|\b20\d\d;? transcribed \w+;?|^20\d\d$")

# Letters of the typed forms that stand for another one, with the reason in README.md.
TYPING = {"\ufeff": "", "\uf180": "", "\u2011": "-", "ı": "ɪ", "…": ""}
FORM_REPAIRS = {
    ("gutob", "tSotSon"): "tʃotʃon", ("gutob", "eke ulo(F)"): "eke ulo", ("gutob", "tape~ga"): "tapẽga",
    ("gta", "I"): "ɪ", ("gta", "(?)"): "", ("gta", "tʰu)pʰ"): "tʰupʰ",
    ("gta", "(-ho[ʔ])"): "(-hoʔ)", ("ho", "niʔI"): "niʔi",
}
# The Gtaʔ entries without a dialect label come from another transcriber, who writes j for dʒ
# (joŋgukʰoʔɽeʔ beside dʒongu koʔɽeʔ 'purple heron').  njaʔ 'grandmother' has the glide (Remo ija).
SURVEY_GLIDE = {"njaʔ"}
NASAL = str.maketrans({vowel: unicodedata.normalize("NFC", vowel + "\u0303") for vowel in "aeiouæɛɔəǝ"})
OPTIONAL = re.compile(r"[(\[]([^()\[\]]*)[)\]]")


def readings(name: str, text: str) -> list[str]:
    """The headword and its written alternates: ``a ~ b``, ``a, b``, ``a(b)``, ``a(b/c)``."""
    text = unicodedata.normalize("NFC", text)
    for old, new in TYPING.items():
        text = text.replace(old, new)
    for (dictionary, old), new in FORM_REPAIRS.items():
        if dictionary == name:
            text = text.replace(old, new)
    text = re.sub(r"([aeiouæɛɔəǝ])~", lambda m: m[1].translate(NASAL), squeeze(text))
    found = []
    for piece in split_top_level(re.sub(r"\s~\s|\s/\s", ",", text), ",;"):
        if alternate := re.search(r"\s\(([^()]{4,})\)$", piece):  # a second form in brackets
            pieces = [piece[:alternate.start()], alternate[1]]
        else:
            pieces = [piece]
        for piece in pieces:
            options = OPTIONAL.findall(piece)
            choices = max([option.count("/") + 1 for option in options], default=1)
            for index in range(choices if choices > 1 else 2 if options else 1):
                def fill(match):
                    parts = match[1].split("/")
                    return parts[index] if len(parts) > 1 else match[1] if index == 0 else ""
                form = squeeze(re.sub(r"[=-](?==)|(?<==)-", "", OPTIONAL.sub(fill, piece)))
                form = re.sub(r"\s*\.$|\?$", "", form).strip(" ,;")
                if form and form not in found:
                    found.append(form)
    return found


def turn(match: re.Match) -> str:
    """An inverted "enter, to" or "tired, be" in running order."""
    word = match[1]
    return f"{match[2]} {word[0].lower() + word[1:] if word[1:2].islower() else word}"


def tidy_gloss(gloss: str) -> tuple[str, list[str], str]:
    """(gloss, tags, etymology); grammar labels leave the gloss and inverted verbs are turned round."""
    tags, etymology = [], ""
    gloss = GENUS.sub(r"\1 ", squeeze(gloss.replace("ʼ", "’")))
    if re.search(r"<\s*Or\.?", gloss):
        gloss, etymology, tags = squeeze(re.sub(r"\s*<\s*Or\.?", "", gloss)), "From Oriya", ["loanword"]
    for match in LABEL.finditer(gloss):
        tags += LABELS[re.sub(r"\s", "", match[1])].split()
    gloss = re.sub(r"\s+(?=[,;])", "", squeeze(LABEL.sub("", gloss))).strip(" ,;")
    if gloss.endswith("?") or "??" in gloss:
        tags.append("uncertain")
        gloss = re.sub(r"\s*\?\?+", "", gloss)
    if re.fullmatch(r"[‘'][^‘’']*['’]", gloss):
        gloss = gloss[1:-1]
    for old, new in GLOSS_REPAIRS:
        gloss = re.sub(old, new, gloss)
    gloss = re.sub(r"(?<!\bsp)(?<!\betc)(?<!\bpl)\s*\.$", "", gloss)
    turned = re.sub(r"(?:(?<=^)|(?<=[,;] ))([^,;]+), (to be|to|be)(?=[,;]|$)", turn, gloss)
    if re.match(r"[A-Z][a-z]", turned):  # the Gutob list also has "Drench to", "Deaf be"
        turned = re.sub(r"^([^,;]+) (to be|to|be)$", turn, turned)
    if re.search(r"(?:^|[,;] )to (?!be |selves|the |you|me|us|him|her|where|some|a |an )[a-z]", turned):
        tags.append("verb")
    for old, new in STRANDED:
        turned = re.sub(old, new, turned)
    turned = re.sub(r"^(to (?:be )?)([A-Z])(?=[a-z])", lambda m: m[1] + m[2].lower(), turned)
    groups = [split_top_level(group, ",") for group in split_top_level(turned, ";")]
    if any(len(group) > len(set(group)) for group in groups):  # "kick, kick" once its two labels are gone
        turned = "; ".join(", ".join(dict.fromkeys(group)) for group in groups)
    return turned, [tag for tag in tags if tag], etymology


def lower_case(name: str, gloss: str) -> str:
    """The Gutob and Santali lists often start a gloss with a capital ("Go to hunt", "Police Station")."""
    if name in ("gutob", "santali") and gloss[:1].isupper():
        return re.sub(r"\b[A-Z][a-z]*(?:-[a-z]+)?", lambda m: m[0] if NAMES.match(m[0]) else m[0].lower(), gloss)
    return gloss


def is_clause(name: str, item: dict, gloss: str) -> bool:
    """Sentences by the dictionary's own label, or by a gloss that is a full clause or command."""
    labels = item.get("parts_of_speech", [])
    if "sent" in labels or "Sentences" in " ".join(item.get("write_in_semantic_domains", [])):
        return True
    words = len(re.sub(r"\([^()]*\)", "", gloss).split())
    if name == "gutob" and item.get("phonetic"):  # interlinear gloss: only its single words are lexical
        return " " in item["lexeme"]["default"] or "=" in item["lexeme"]["default"] or words > 1 or \
            bool(re.search(r"[:~=]|-(?=\w)", item["phonetic"])) or item["phonetic"].count(" ") > 1
    if CLAUSE.match(gloss) or gloss.casefold().strip(" .?!") in NOT_LEXICAL:
        return True
    command = "imp" in labels or gloss.endswith("!")
    return command and (words > 2 or words > 1 and " " in item["lexeme"]["default"])


def explain(name: str, item: dict) -> tuple[list[str], str, list[str]]:
    """(notes, etymology, tags) from an entry's note, analysis and dialect fields."""
    notes, etymology, tags = [], "", []
    text = (item.get("notes") or {}).get("default", "").replace("&#039;", "'")
    left = squeeze(re.sub(r"\s*,?\s*$", "", RECORDING.sub(" ", text)).strip(" ;,."))
    left = re.sub(r"^\(verbal affix\),$", "(verbal affix)", left)
    if left in NOTES:
        note, etymology, tag = NOTES[left]
        notes += [note] if note else []
        tags += [tag] if tag else []
    if "FLAG" in text and re.search(r"transcriptions|variation", text):
        notes.append("the dictionary flags differing transcriptions of this word")
        tags.append("uncertain")
    tags += ["reduplicated"] if text.startswith("(reduplicated)") else []
    notes += ["idiomatic"] if text.startswith("(idiomatic)") else []
    if item.get("morphology"):
        gloss = item.get("interlinearization", "").replace("_", " ")
        notes.append(f"analysis: {item['morphology']}" + (f" ‘{gloss}’" if gloss else ""))
    if name == "gta" and item.get("phonetic"):
        notes.append(f"also written {item['phonetic']}")
    if name == "gta" and item.get("glosses", {}).get("or", "").strip():
        notes.append(f"Oriya name: {item['glosses']['or'].strip()}")
    for dialect in item.get("dialects", []):
        if dialect == "Hindi Loan":
            etymology, tags = "From Hindi", tags + ["loanword"]
        elif tag := DIALECTS.get((name, dialect)):
            tags.append(tag)
        if dialect.endswith("from Oriya"):
            etymology, tags = "From Oriya", tags + ["loanword"]
    if "<" in item["lexeme"]["default"]:
        etymology, tags = "From Oriya", tags + ["loanword"]
    return notes, etymology, tags


def grammar(item: dict, gloss: str) -> list[str]:
    """Tags from the part of speech, or from the domain labels where that field is empty."""
    tags = []
    for label in item.get("parts_of_speech", []):
        for part in re.split(r"\s*[;,]\s*|\d\.\s*", label):
            tags += POS.get(part.strip(), "").split()
    domains = [part.strip().casefold() for label in item.get("write_in_semantic_domains", [])
               for part in label.split(";")]
    extra = [DOMAINS[domain] for domain in domains if domain in DOMAINS]
    if "num" in extra and "noun" in tags:
        tags.remove("noun")
    tags += extra if not tags else [tag for tag in extra if tag in ("kinship", "reduplicated", "num")]
    if "proper-noun" in tags and gloss.startswith("you"):
        tags = ["pron"]
    if "neg" in tags or "neg" in item.get("parts_of_speech", []):
        tags += ["neg"] if re.match(r"(?:no|not|do not|don't)\b", gloss, re.IGNORECASE) else []
    return tags


def build(name: str) -> tuple[list[list[str]], list[dict]]:
    language = DICTIONARIES[name][0]
    source = f"living-{name}2026"
    with gzip.open(HERE / f"{name}-entries.jsonl.gz", "rt", encoding="utf-8") as stream:
        items = [json.loads(line) for line in stream]
    groups, audit = {}, []
    for item in items:
        lexeme, gloss = item["lexeme"]["default"], item.get("glosses", {}).get("en", "")
        report = {"id": item["id"], "raw": f"{squeeze(lexeme)} | {item.get('phonetic', '')} | {gloss}", "keys": []}
        audit.append(report)
        clean, gloss_tags, loan = tidy_gloss(gloss)
        clean = lower_case(name, clean)
        if name == "remo" and "1968" in (item.get("notes") or {}).get("default", ""):
            report["status"] = "copy of Bhattacharya 1968"
            continue
        forms = readings(name, re.sub(r"\s*<\s*Or\.?", "", lexeme))
        if not re.search(r"\w", clean) or clean.casefold() in NO_GLOSS or not forms:
            report["status"] = "no gloss"
            continue
        if is_clause(name, item, clean):
            report["status"] = "sentence"
            continue
        spoken = item.get("phonetic", "") if name in ("remo", "ho", "sora") else ""
        spoken = readings(name, spoken) if spoken else []
        if name == "gta" and not item.get("dialects") and "j" in lexeme:
            spoken = [form if form in SURVEY_GLIDE else form.replace("j", "dʒ") for form in forms]
        if len(spoken) != len(forms):
            spoken = [""] * len(forms) if name != "ho" or len(spoken) < 2 else spoken[:len(forms)]
        notes, etymology, tags = explain(name, item)
        tags = grammar(item, clean) + gloss_tags + tags
        identity = (forms[0], spoken[0] if spoken else "",
                    re.sub(r"\W+", " ", re.sub(r"^to ", "", clean.casefold())).strip())
        group = groups.setdefault(identity, {"forms": [], "gloss": clean, "notes": [], "etymology": "",
                                             "tags": [], "native": "", "reports": []})
        for form, sound in zip(forms, spoken):
            if form not in [known for known, _ in group["forms"]]:
                group["forms"].append((form, sound))
        group["notes"] += [note for note in notes if note not in group["notes"]]
        group["etymology"] = group["etymology"] or etymology or loan
        group["tags"] += tags
        group["native"] = group["native"] or item["lexeme"].get("sompeng", "")
        group["reports"].append(report)
    rows = []
    for group in groups.values():
        first = group["reports"][0]["id"]
        citation = ";".join(f"{source}[entry {report['id']}]" for report in group["reports"])
        for index, (form, sound) in enumerate(group["forms"]):
            key = f"{source}:{first}" + (f":v{index + 1}" if index else "")
            tags = group["tags"] + (["multiword-expression"] if " " in form else [])
            rows.append(row(language, form, group["gloss"], citation, key, phonemic=sound,
                            native=group["native"] if not index else "", notes="; ".join(group["notes"]),
                            etymology=group["etymology"], tags=tags,
                            variant_of=f"{source}:{first}" if index else ""))
            group["reports"][0]["keys"].append(key)
        for report in group["reports"]:
            report["status"] = "ingested" if report is group["reports"][0] else f"repeats {first}"
    return rows, audit


def main() -> None:
    install = arguments(__doc__).install
    for name, (_, seed, snapshot) in DICTIONARIES.items():
        rows, audit = build(name)
        for report in audit:
            if report["status"].startswith("repeats "):
                report["of"], report["status"] = report["status"].split()[1], "repeat"
        inputs = {"snapshot": f"https://snapshots.livingdictionaries.app/dictionaries/{name}.db.gz",
                  "snapshot_sha256_prefix": snapshot, f"{name}-entries.jsonl.gz": sha256(HERE / f"{name}-entries.jsonl.gz")}
        print(finish(STEM.format(name), HERE, name, rows, audit, seed=seed, inputs=inputs, install=install))


if __name__ == "__main__":
    main()
