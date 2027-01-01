#!/usr/bin/env python3
"""Install Bhaduri, *A Mundari-English Dictionary* (Calcutta University Press, 1931).

``records.csv`` is the dictionary as a table: one line to a printed entry, with its headwords ("Ḍānṭā | Ḍānḍā" where a
brace joins several) and its meaning as printed.  ``corrections.csv`` holds the errata of the book's last two pages and
some misprints that they leave out.  ``readings.csv`` has the few entries whose meaning a rule would read wrongly, and
parts with " || " those that give two words under one spelling.  ``words.csv`` names the headwords that a brace joins
with the first one although they are another word.  README.md says how the table was made and what the audit records.

    python3 data/other/forms/raw_data/bhaduri_mundari_1931/import_source.py --install
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import arguments, finish, nfc, row, sha256  # noqa: E402

STEM = "20261231-bhaduri-mundari"
SOURCE = "BMED"  # the siglum under which Rau 2019 cites it
PREFIX = "bhaduri1931mundari"
LANGUAGE = "mu"
SEED = 1931
VOWEL = "aāiīuūeēoé"
TILDE = "\u0303"

# The languages with which Bhaduri compares a word.  His B. is Birhor, not Bengali.
LANGUAGES = {
    "H": "Hindi", "Hindi": "Hindi", "Beng": "Bengali", "Bengali": "Bengali", "Sans": "Sanskrit", "Sansk": "Sanskrit",
    "Skt": "Sanskrit", "Sant": "Santali", "S": "Santali", "B": "Birhor", "Nagpuria": "Nagpuria",
}
WORD = r"[^\W\d_][\w'’ⁿ-]*"
CAPITAL = r"(?![a-zāīūṛṭḍṇ])" + WORD
NAME = rf"(?:{'|'.join(LANGUAGES)})\b\.?"
ITEM = (rf"(?:cf\. ?)?{NAME}(?: (?!from ){WORD}(?: {WORD}){{0,3}})?(?:, (?!{NAME}){CAPITAL})*(?: ?[—=] ?[^—=,;:()]+)?"
        rf"(?: from {NAME} {WORD})?")
LIST = rf"{ITEM}(?:(?:[,;:] ?| ?& ?| and ){ITEM})*"
COMPARISON = re.compile(rf"[\s.,:;]*(?:\(({LIST})[.,;: ]*\)|[:;.] ?((?:cf\. ?)?{ITEM})(?=\.?$))")
MUNDARI = re.compile(rf"[\s.,:;(]*\bcf\. ?({CAPITAL}(?: ?[—=] ?[^—=;:()]+)?)[.)]*$")  # another word of the dictionary
SYNONYM = re.compile(rf"[\s.,:;]*\bSyn\b\.?:? ?({WORD}(?: {WORD}){{0,3}}(?:(?:,| or|;) {CAPITAL}(?: {WORD}){{0,2}})*)(?=[.;:,(]|$)")
SEE = re.compile(rf"(?:^|[.,:;(!]) ?\(?(?:see(?: also)?|same as|vide|(?:an? )?variant of) ‘?({WORD}(?: {WORD}){{0,2}})’?[.)]*$", re.I)
FORM_OF = re.compile(
    r"(?:^|(?<=[;,.:] ))(?:an? )?(?P<kind>reciprocal|noun|poetical|abbreviated|shortened|contracted|strong|feminine) form of "
    r"(?:‘(?P<quoted>[^’]+)’|(?P<base>[^;,.(‘]+))(?P<rest>.*)$", re.I)
CORRUPTION = re.compile(
    r"[;,. ]*\b(?:an? )?corrupt(?:ed)? form of the (?P<of>\w+ )?words? ‘?(?P<word>[^.;‘’]*)’?(?P<rest>.*)$", re.I)
KIND = {"reciprocal": "reciprocal", "poetical": "poetic", "noun": "noun"}
EXAMPLE = re.compile(rf"[\s,;:(]*\be\.g\.,? ({CAPITAL}.*|[^—]*[āīūṛṭḍṇⁿ].*|.*—.*)$")  # in Mundari, not "debt, fever, etc."
LITERAL = re.compile(r"(?:^|[\s,:;(]+)lit\b[.,]*(?: ?—)? ?(?:([^;()]+?),? i\.e\.,? |([^;:.()]+)\)?)")
QUOTED = re.compile(r"(?<![\w'])(['\"])(?=\w)((?:(?!\1).|'(?=[\w']))+?)([.,]?)\1(?=[\s;:,.)—]|$)")
KINDS_OF = re.compile(r"\s*(?:Different varieties of \w+|Varieties of \w+(?: are)?): (.+)$")
OPENING = (  # what the first words of a meaning say about the word
    (re.compile(r"(?:an? )?(?:[\w -]+ )?suffix\b|suffixed\b|used as a suffix", re.I), "suffix"),
    (re.compile(r"(?:an? )?prefix\b", re.I), "prefix"), (re.compile(r"(?:an? )?affix", re.I), "affix"),
    (re.compile(r"(?:an? )?(?:\w+ )?particle\b", re.I), "part"),
    (re.compile(r"(?:an? )?(?:interjection|exclamation)\b", re.I), "interj"))
ABBREVIATION = re.compile(r"\b(?:etc|[AP]\. ?M|Benth|Linn|Glox|Rs|viz|cent|lbs|lit|i\.e|e\.g)\.$")
# Words that keep their capital at the beginning of a meaning.
NAMES = set("""
    Aldebaran Achyranthes Andamans April Argemone August Auriga Bassia Bengal Bengali Bengalis Birhor Bongā Brahmin Capella Chait
    Chota Christian Christmas Creator December Diospyros Durga English Ficus Friday God Guizotia Hasada Heaven Hindi Hindu
    Hindus India Indigofera January Jesus July June Kabuli Karam Khunti Lord March Martynia May Monday Munda Mundari
    Mundas Naguri November October Orion Panicum Passover Persian Phyllanthus Pleiades Polyalthia Ranchi Sanskrit Santali Saturday
    September Sing Sirius Sohrāi Sunday Swertia Tamar Taurus Thursday Tuesday Ursa Venus Vigna Vitex Wednesday
""".split())


def read(name: str) -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def correct(records: list[dict], corrections: list[dict]) -> None:
    by_number = {record["Record"]: record for record in records}
    for item in corrections:
        record = by_number[item["Record"]]
        if record[item["Field"]] != item["Printed"]:
            raise ValueError(f"not the text that was corrected: {item}")
        record[item["Field"]] = item["Corrected"]
        record.setdefault("_corrected", []).append(item["Reason"])


def nasal(form: str) -> str:
    """Bhaduri's italic n (ⁿ in the table) as a tilde.

    It makes the vowel before it nasal: ``dāⁿṛe`` is dā̃ṛe.  After a consonant, as in ``ārāⁿṛⁿā``, it goes with the
    vowel that follows: the ṛ between them is nasal too.
    """
    form = re.sub(rf"([{VOWEL}])('?)ⁿ", rf"\1{TILDE}\2", form)
    return nfc(re.sub(rf"ⁿ([^{VOWEL}]*[{VOWEL}])(?!{TILDE})", rf"\1{TILDE}", form).replace("ⁿ", ""))


def plain(form: str) -> str:
    """A word in small letters.  A printed ñ stands for the italic n, as in ``cheñṛe`` beside ``cheⁿṛe`` 'bird' and
    ``oñṛñā`` beside ``ārāⁿṛⁿā``, except before ch and j, between two vowels and in ``tuiñ`` 'to shoot'."""
    form = nfc(form).lower().replace("—", "-").strip(" .,;-")
    form = re.sub(rf"(?<=[{VOWEL}])ñ(?![{VOWEL}cj]|$)|(?<=[^{VOWEL}])ñ|(?<=o)ñ$", "ⁿ", form)
    return nasal(form).strip(" .,;-")


def headwords(cell: str) -> list[tuple[str, tuple[str, ...]]]:
    """The words of an entry in small letters, each with its gender tag ("Dhumā M. | Dhumi F.")."""
    found = {}
    for part in cell.split(" | "):
        gender = re.search(r" ([MF])\.$", part)
        part = part[: gender.start()] if gender else part
        for form in re.split(r"[(),]+| or ", part):  # Nimin (ne-imin); Boko, Boko boyā
            if form := plain(form):
                found.setdefault(form, (gender[1].lower(),) if gender else ())
    return list(found.items())


def loose(form: str) -> str:
    """A word without length, dots, checks, hyphens and spaces, to find the entry that a reference means."""
    import unicodedata
    letters = unicodedata.normalize("NFD", form.lower().replace("ⁿ", ""))
    return re.sub(r"[^a-z]", "", "".join(c for c in letters if not unicodedata.combining(c)))


def small(text: str) -> str:
    """The first letter small, unless it begins a name."""
    match = re.match(r"(\W*)([^\W\d_][\w'’]*)", text)
    if not match or match[2] in NAMES or len(match[2]) == 1 and match[2] not in "AO":
        return text
    return match[1] + match[2][0].lower() + text[match.end(1) + 1:]


def tidy(text: str) -> str:
    """A meaning without its closing point and what a removal has left over."""
    text = re.sub(r"\s+([,;:.)])", r"\1", re.sub(r"\s+", " ", text)).strip(" ,;:")
    text = re.sub(r"([,;:]) ?[,;:.]+(?= |$)", r"\1", re.sub(r"^[.,;: ]+", "", text)).strip(" ,;:")
    return text if ABBREVIATION.search(text) else text.rstrip(". ")


def closed(text: str) -> str:
    """A remark as a sentence of its own."""
    text = tidy(text).rstrip(".")
    return text if text[-1:] in "!?" else f"{text}."


def unquoted(text: str) -> str:
    """A literal meaning without its own quotation marks, and with others for a word that it quotes."""
    text = tidy(text)
    return text[1:-1] if re.fullmatch("‘[^‘’]*’", text) else re.sub("‘([^‘’]*)’", r"“\1”", text)


def compared(text: str) -> str:
    """"Sant. Ayur=to lead" in words: "Santali ayur ‘to lead’"."""
    names = set(LANGUAGES.values())
    pieces = re.split(r"\s*[—=]\s*([^,;:]+)", re.sub(r"\bcf\. ?", "", text.replace("&", "and")))
    for place, piece in enumerate(pieces):
        if place % 2:
            pieces[place] = f" ‘{piece.strip(' .')}’"
        else:
            piece = re.sub(rf"\b({'|'.join(LANGUAGES)})\b\.?", lambda match: LANGUAGES[match[1]], piece)
            pieces[place] = re.sub(r"[^\W\d_][\w'ⁿ-]*", lambda word: word[0] if word[0] in names else word[0].lower(), piece)
    return nasal("".join(pieces)).strip(" .")


def etymology(brackets: list[str]) -> str:
    """What the book says about words of other languages: "(H.; Sans. Artha)" is "Also in Hindi. Compare Sanskrit artha."."""
    names, also, words = set(LANGUAGES.values()), [], []
    for part in re.split(r"[;:] ?", "; ".join(brackets)):
        found = re.findall(r"[^\W\d_]+", part := compared(part))
        if set(found) <= names | {"and"}:
            also += [name for name in found if name in names and name not in also]
        else:
            words.append(part)
    same = f"Also in {' and '.join(filter(None, [', '.join(also[:-1]), also[-1]]))}." if also else ""
    return " ".join(filter(None, [same, f"Compare {'; '.join(words)}." if words else ""]))


def sentences(text: str) -> list[str]:
    """Cut after a full stop before a capital letter, but not after an abbreviation or an initial."""
    parts, start = [], 0
    for match in re.finditer(r"(?<=[\w)'\"])\.+ (?=[‘\"'(]?[^\W\d_a-zāīūṛṭḍṇ])", text):
        before = text[start: match.end()].strip()
        if ABBREVIATION.search(before) or re.search(r"\b[A-Z]\.$", before):
            continue
        parts.append(before)
        start = match.end()
    return [*parts, text[start:]]


def analyse(text: str) -> dict:
    """What an entry says: its meaning, the words it names, and what it calls the word itself."""
    entry = dict(gloss="", notes=[], compared=[], synonyms=[], see=[], tags=[], etymology="", base="", kind="")
    text = re.sub(r"\b(i|e)\. (e|g)\.", r"\1.\2.", text.replace("&c.", "etc."))
    text = QUOTED.sub(r"‘\2’\3", text)
    for match in COMPARISON.finditer(text):
        entry["compared"].append(match[1] or match[2])
    text = COMPARISON.sub("", text)
    if match := MUNDARI.search(text):
        entry["notes"].append(f"Compare {compared(match[1])}.")
        text = text[: match.start()]
    if match := CORRUPTION.search(text):
        word, language = small(match["word"].strip(" .,")), (match["of"] or "English").strip()
        entry["tags"].append("loanword")
        entry["etymology"] = f"Corruption of {'English' if language == 'English' else f'the {language} word'} “{word}”."
        text = tidy(text[: match.start()] + "; " + match["rest"]) or word
    if match := KINDS_OF.search(text):
        entry["notes"].append(f"Kinds: {closed(match[1])}")
        text = text[: match.start()]
    if match := SYNONYM.search(text):
        entry["synonyms"] = [plain(word) for word in re.split(r", |; | or ", match[1]) if plain(word)]
        text = text[: match.start()] + text[match.end():]
    text, *more = sentences(text)
    if match := EXAMPLE.search(text):
        entry["notes"].append(f"E.g. {closed(match[1])}")
        text = text[: match.start()]
    if match := LITERAL.search(text):
        rest = tidy(text[: match.start()] + "; " + text[match.end():])
        if rest:
            entry["notes"].append(f"Literally ‘{unquoted(match[1] or match[2])}’.")
            text = rest
    if match := SEE.search(text):
        entry["see"] = [plain(match[1])]
        text = text[: match.start()]
    if match := FORM_OF.search(text):
        entry.update(base=plain(match["quoted"] or match["base"]), kind=match["kind"].lower())
        text = tidy(text[: match.start()] + "; " + match["rest"])
    entry["tags"] += [tag for pattern, tag in OPENING if pattern.match(text.strip())]
    entry["gloss"] = nasal(small(tidy(text)))
    entry["notes"] = [nasal(note) for note in [*entry["notes"], *(closed(part) for part in more if tidy(part))]]
    return entry


def build(records: list[dict], readings: dict[str, dict],
          apart: dict[str, dict[str, str]]) -> tuple[list[list[str]], list[dict]]:
    """The rows and the audit.  ``apart`` has the words of words.csv: record -> word -> the word it is a variant of."""
    entries, by_number = [], {}
    exact, near = defaultdict(list), defaultdict(list)
    for record in records:
        reading = readings.get(record["Record"], {})
        words = headwords(record["Headwords"])
        if unknown := set(apart.get(record["Record"], {})) - {form for form, _ in words}:
            raise ValueError(f"not headwords of {record['Record']}: {unknown}")
        for place, text in enumerate((reading.get("Text") or record["Meaning"]).split(" || ")):
            entry = dict(record=record, part=f":{'abc'[place]}" if place else "", words=words,
                         targets=reading.get("Target", "").split(), **analyse(text))
            entries.append(entry)
            by_number.setdefault(record["Record"], entry)
            for form, _ in words:
                exact[form].append(entry)
                near[loose(form)].append(entry)

    def key_of(entry: dict) -> str:
        return f"{PREFIX}:{entry['record']['Record']}{entry['part']}"

    def find(word: str, asking: dict) -> list[dict]:
        """The entries that a reference means: those with this word, best the ones that list the asking word too."""
        if asking["targets"]:
            return [by_number[number] for number in asking["targets"]]
        own = {form for form, _ in asking["words"]}
        for table, key in ((exact, word), (near, loose(word))):
            found = [entry for entry in table.get(key, []) if entry is not asking]
            found = [entry for entry in found if own & {form for form, _ in entry["words"]}] or found
            found = [entry for entry in found if not entry["see"]] or found
            if found:
                return found
        return []

    def of_base(entry: dict) -> tuple[str, list[dict]]:
        """``reciprocal form of dengā`` and the entries of that word."""
        bases = find(entry["base"], entry)
        if entry["kind"] == "reciprocal":  # that of a verb, not of a noun that is spelt like it
            bases = [base for base in bases if re.match(r"to |.*; to ", base["gloss"])] or bases
        return f"{entry['kind']} form of {entry['base']}", bases

    def meaning(entry: dict) -> str:
        if entry["gloss"] or not entry["base"]:
            return entry["gloss"]
        statement, bases = of_base(entry)
        return f"{statement} {' or '.join(f'‘{base["gloss"]}’' for base in bases[:2] if base['gloss'])}".strip()

    rows, audit = [], []
    for entry in entries:
        record, key = entry["record"], key_of(entry)
        if entry["part"]:
            item = audit[-1]
        else:
            item = {"record": record["Record"], "page": int(record["Page"]), "status": "installed", "keys": [],
                    "raw": f"{record['Headwords']}: {record['Meaning']}"}
            if record.get("_corrected"):
                item["corrected"] = record["_corrected"]
            audit.append(item)
        gloss, notes, tags = meaning(entry), list(entry["notes"]), list(entry["tags"])
        variant_of, parents = "", []
        if entry["synonyms"]:
            notes.insert(0, f"Synonym: {', '.join(entry['synonyms'])}.")
        if entry["see"]:
            targets = find(entry["see"][0], entry)
            item["refers_to"] = [target["record"]["Record"] for target in targets]
            if gloss:
                notes.append(f"See {entry['see'][0]}.")
            else:
                gloss = "; ".join(dict.fromkeys(filter(None, map(meaning, targets))))
                variant_of = key_of(targets[0]) if len(targets) == 1 else ""
                known = {form for target in targets for form, _ in target["words"]}
                if not known >= {form for form, _ in entry["words"]}:  # else a repeat, which finish() joins to it
                    notes.append(f"The entry says only “{record['Meaning'].rstrip('.')}”.")
        if entry["base"]:
            statement, bases = of_base(entry)
            item["form_of"] = [base["record"]["Record"] for base in bases]
            if entry["gloss"]:
                notes.insert(0, f"{statement[0].upper()}{statement[1:]}.")
            tags += filter(None, [KIND.get(entry["kind"])])
            if len(bases) == 1 or entry["targets"]:
                parents = [key_of(base) for base in bases]
        if not gloss:
            item["status"] = "no meaning"
            continue
        source = " ".join(filter(None, [entry["etymology"], etymology(entry["compared"])]))
        first = by_number[record["Record"]]
        if entry["part"]:
            notes.append(f"In the book one entry with {entry['words'][0][0]} ‘{first['gloss']}’.")
        others = apart.get(record["Record"], {})
        keys = {form: f"{key}:v{place + 1}" if place else key for place, (form, _) in enumerate(entry["words"])}
        for place, (form, gender) in enumerate(entry["words"]):
            if form in others:
                main = keys.get(others[form], "")
            else:
                main = variant_of or (key if place else "")
            remark = [f"In the book one entry with {entry['words'][0][0]}."] if form in others and place and not main else []
            rows.append(row(LANGUAGE, form, gloss, f"{SOURCE}[p. {record['Page']}]", keys[form],
                            notes=" ".join([*notes, *remark]), etymology=source, variant_of=main,
                            parents=[] if place or variant_of else parents, tags=[*gender, *tags]))
            item["keys"].append(keys[form])
    return rows, audit


def main() -> None:
    options = arguments(__doc__)
    records = read("records.csv")
    correct(records, read("corrections.csv"))
    apart = defaultdict(dict)
    for item in read("words.csv"):
        apart[item["Record"]][item["Headword"]] = item["Variant_Of"]
    rows, audit = build(records, {item["Record"]: item for item in read("readings.csv")}, apart)
    names = ("records.csv", "corrections.csv", "readings.csv", "words.csv")
    summary = finish(STEM, HERE, "bhaduri", rows, audit, seed=SEED, install=options.install,
                     inputs={name: sha256(HERE / name) for name in names})
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
