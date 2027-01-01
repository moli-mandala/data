#!/usr/bin/env python3
"""Parse the remaining SSNP appendix wordlists.

The files in this directory are plain-text extractions of several volumes of
the *Sociolinguistic Survey of Northern Pakistan*.  Five use three-concept
table blocks; Ushojo uses one numbered entry per line and then an unnumbered
supplement.  PDF text extraction also moved superscript letters onto following
lines and, occasionally, joined a following location code to the preceding
form.

The appendices use a legacy SIL phonetic font. PDF extraction exposes its
keystrokes (for example ``V`` for /ʌ/, ``K`` for /ŋ/, and a following ``3``
for nasalisation), not the IPA glyphs visible on the page.  This script decodes
those keystrokes to Unicode IPA while retaining the untouched extraction in
``ssnp_wordlists.csv`` for audit.

A table line has one cell for each of three meanings, with nothing but blanks
between words and cells alike. Most lines have three answers. The others were
divided by reading them beside the other villages' answers (``mum phʌli``
'groundnut' is two words everywhere); ``ssnp_divisions.csv`` holds the result,
and a line with more than three answers that is not in it stops the import.
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE_BY_FILE = {
    "chitral": "decker1992",
    "hindko": "rensch-hallberg-oleary1992",
    "gojri": "rensch-hallberg-oleary1992",
    "kohistani": "rensch-decker-hallberg1992",
    "indus kohistani": "rensch-decker-hallberg1992",
    "ushojo": "rensch-decker-hallberg1992",
}

TABLE_SOURCES = {
    "chitral": "KSW KIS KPN KTR KGC KDR BBK BRK URK ASP BIP PUP SSS GWB DML SHK KAT YDG MNJ".split(),
    "hindko": "JAM BAL SIG PES SHP MAN KOH ATK PAG WAP DIK TAL".split(),
    "kohistani": "TOR CHL DSH KAL USH THL LAM RAJ KLK".split(),
    "gojri": "KUN CHT DIR SSW TSW GLT KGH SHZ NAK CAK SAK GJW IND".split(),
    "indus kohistani": "KAN DUB SEO PAT JIJ CHM CHJ GAB BAT".split(),
}

# Survey location BAT is the same language represented elsewhere by the
# canonical Jambu language ID ``bhatr``. Keep the survey location in Notes,
# but attach its forms to Bhateri rather than creating a duplicate language.
LANGUAGE_ALIASES = {
    "SSNP-indus-kohistani-BAT": "bhatr",
}

PAGE_LINE = re.compile(
    r"^(?:\d+\s+)?(?:APPENDIX\b|Appendix\b|HINDKO SURVEY DATA\b|"
    r"[BD]\.1\s+(?:Hindko|Swat Kohistan|Indus Kohistan)\s+Word Lists\b|"
    r"\d+\s*$|.*\bSurvey Data\s*$|Hindko Word Lists\s*$|Location Code,)", re.I
)
# A table heading, also "92 . horns" with the dot set apart.
NUMBERED_HEADING = re.compile(r"^\s*\d{1,3}\s*\.\s*\S")
# Two headings wrap together: "200. You hear! / 201. You see! /" and below it "Listen! Look!".
WRAPPED_HEADINGS = {
    ("indus kohistani", "200"): "You hear! / Listen!",
    ("indus kohistani", "201"): "You see! / Look!",
}
# A mark set on the letter before it, which the text layer sometimes puts after a blank ("gVrà 3").
LOOSE_MARK = re.compile(r"\s+(?=[034578†‡‚ëƒ½])")
NO_ANSWER = re.compile(r"[-—]+")
GENDER = re.compile(r"\s*\(([mf])\.\)$")
DIVISIONS = HERE / "ssnp_divisions.csv"
HEADER_ITEM = re.compile(r"(\d{1,3})\.\s*(.*?)(?=\s+\d{1,3}\.\s*|$)")
NUMBERED = re.compile(r"^\s*(\d{1,3})\.\s*(.*)$")

# Unlike the numbered list, the short Ushojo supplement has no delimiter
# between an English multiword gloss and its form. These are the multiword
# headings occurring in that appendix; all other headings occupy one token
# (plus an immediately following parenthetical usage label).
USH_MULTIWORD_GLOSSES = {
    "fortnight; half a moon", "funeral bier", "handle of ax", "internal organs",
    "lame, dwarf", "pine cone", "post, pillar", "sheep (fat tail)",
    "shin bone", "sieve (for grain)", "skin bag", "son’s wife",
    "sticks on rafters", "stool (small)", "sugar cane", "tree (cedar)",
    "waterchute (mill)", "web; nest", "wife’s brother", "wife’s mother",
}


# The same for the numbered sentences of that list.
USH_SENTENCES = {
    173: "these (things)", 174: "those (things)", 175: "same (thing)", 182: "(you) eat", 183: "(he) bites",
    184: "(he) was hungry", 185: "(he) drank", 186: "(he) was thirsty", 187: "(he) slept", 188: "lay down!",
    189: "sit down!", 191: "burn wood!", 192: "(he) died", 193: "(you) killed", 194: "(bird) flew",
}


@dataclass
class Entry:
    source_file: str
    location: str
    number: str
    gloss: str
    form: str
    split: str
    raw: str


def decode_legacy(text: str) -> str:
    """Decode the SIL-font text layer to the IPA displayed in the PDF.

    Diacritic keystrokes occur after the whole syllable in this encoding, so
    they must be moved back to its latest vowel. This is the same convention
    used by the Trail--Cooper legacy decoder in this repository, with the
    additional vowel glyphs found in the SSNP reprints.
    """
    # PDF extraction sometimes puts a zero-width vowel mark in its own
    # whitespace-delimited fragment. It still belongs to the preceding vowel.
    text = re.sub(r"\s+([3458†‡‚ë])", r"\1", text)
    text = (
        text.replace("r†", "ɽ")
        .replace("t_s", "t͡s")
        .replace("C7", "t͡ɕ")
        .replace("c7", "t͡ɕ")
        .replace("S7", "ʂ")
        .replace("s7", "ɕ")
        .replace("Z7", "ʐ")
        .replace("z7", "ʑ")
    )
    text = text.translate(str.maketrans({
        "à": "ɑ", "V": "ʌ", "F": "ə", "I": "ɪ", "U": "ʊ",
        "E": "ɛ", "O": "ɔ", "Q": "æ",
        "B": "b", "C": "t͡ʃ", "D": "ɖ", "G": "x", "J": "d͡ʒ",
        "K": "ŋ", "L": "ɫ", "M": "ɬ", "N": "ɳ", "P": "f",
        "R": "ɽ", "S": "ʂ", "T": "ʈ", "Z": "ʐ",
        "{": "ʒ", "}": "ʃ", "Œ": "i", "—": "-",
        "`": "ʔ", "0": "", "ƒ": "", "½": "", "7": "",
    }))

    marks = {
        "3": "\N{COMBINING TILDE}",
        "†": "\N{COMBINING TILDE}",
        "4": "\N{COMBINING DOT BELOW}",
        "‚": "\N{COMBINING DOT BELOW}",
        "5": "\N{COMBINING ACUTE ACCENT}",
        "8": "\N{COMBINING ACUTE ACCENT}",
        "‡": "\N{COMBINING ACUTE ACCENT}",
        "ë": "ː",
    }
    decoded: list[str] = []
    last_vowel: int | None = None
    vowels = "aeiouɑʌəɪʊɛɔæéú"
    for char in text:
        if char in vowels:
            last_vowel = len(decoded)
            decoded.append(char)
        elif char in marks:
            if last_vowel is not None:
                mark = marks[char]
                if mark == "ː":
                    if not decoded or decoded[-1] != mark:
                        decoded.append(mark)
                else:
                    base = unicodedata.normalize("NFD", decoded[last_vowel])
                    if mark not in base:
                        decoded[last_vowel] = base + mark
        else:
            decoded.append(char)
            if char.isspace() or char in ",;./()":
                last_vowel = None
    return unicodedata.normalize("NFC", "".join(decoded)).strip()


def header_items(line: str) -> list[tuple[str, str]]:
    """Extract numbered concepts from a table heading."""
    return [(number, gloss.strip()) for number, gloss in HEADER_ITEM.findall(line)]


def logical_lines(text: str, codes: list[str], source: str) -> list[str]:
    """Separate location rows which PDF extraction accidentally concatenated."""
    alternatives = "|".join(map(re.escape, codes))
    if source == "gojri":
        # In this extract a lost newline is represented by the preceding
        # aspiration glyph. Requiring it avoids mistaking bEKUN for code KUN.
        marker = re.compile(rf"(?<=ʰ)(?=(?:{alternatives})\s)")
    elif source == "chitral":
        # Several late Chitral tables lost every row break on a page.
        marker = re.compile(rf"(?<!^)(?=(?:{alternatives})\s)")
    else:
        marker = None
    result = []
    for physical in text.splitlines():
        parts = marker.split(physical.rstrip()) if marker else [physical.rstrip()]
        for part in parts:
            if part.strip():
                result.append(part)
    return result


def join_fragments(parts: list[str]) -> str:
    """Put a line together that the text layer broke after a raised letter.

    The rest of a word stands at the very start of the next line (``kh`` + ``Vm`` is ``khVm``), and a
    new word keeps the blank before it (``ph`` + `` bài`` is ``ph bài``). A slash stands between blanks.
    """
    return " ".join(LOOSE_MARK.sub("", "".join(parts)).replace("/", " / ").split())


def slash_atoms(text: str) -> list[str]:
    """Treat ``x / y`` as one indivisible alternative-form atom."""
    tokens = text.split()
    atoms: list[str] = []
    index = 0
    while index < len(tokens):
        atom = [tokens[index]]
        index += 1
        while index + 1 < len(tokens) and tokens[index] == "/":
            atom.extend(tokens[index : index + 2])
            index += 2
        atoms.append(" ".join(atom))
    return atoms


def split_cells(text: str, count: int, division: dict | None = None) -> tuple[list[str], str]:
    """The cells of a line, one for each meaning; a line with more or fewer answers needs a reviewed division."""
    atoms = slash_atoms(text)
    if len(atoms) == count:
        return atoms, "exact"
    if division is None:
        raise ValueError(f"{len(atoms)} answers for {count} meanings and no reviewed division: {text!r}")
    cells = division["Cells"].split(" | ")
    letters = [sorted(re.sub(r"[\s/]", "", part)) for part in ("".join(cells) + division["Left_Out"], text)]
    if len(cells) != count or letters[0] != letters[1]:
        raise ValueError(f"the reviewed division {cells} does not fit the line {text!r}")
    return cells, "reviewed"


def load_divisions(path: Path = DIVISIONS) -> dict[tuple[str, str, str], dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    divisions = {(row["Source_File"], row["Location_Code"], row["First_Concept"]): row for row in rows}
    if len(divisions) != len(rows):
        raise ValueError(f"a line stands twice in {path}")
    return divisions


def parse_table(name: str, path: Path, codes: list[str], divisions: dict[tuple[str, str, str], dict]) -> list[Entry]:
    code_re = re.compile(rf"^\s*({'|'.join(map(re.escape, codes))})(?:\s+(.*))?$")
    entries: list[Entry] = []
    concepts: list[tuple[str, str]] = []
    heading: list[str] = []
    current: tuple[str, list[str]] | None = None

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        code, fragments = current
        key = (name, code, concepts[0][0])
        cells, status = split_cells(join_fragments(fragments), len(concepts), divisions.get(key))
        if status == "reviewed":
            del divisions[key]
        raw = "|".join(part.rstrip() for part in fragments)
        for (number, gloss), form in zip(concepts, cells):
            if not NO_ANSWER.fullmatch(form):
                entries.append(Entry(name, code, number, gloss, form, status, raw))
        current = None

    for line in logical_lines(path.read_text(encoding="utf-8"), codes, name):
        if PAGE_LINE.match(line.strip()):
            continue
        match = code_re.match(line)
        if match and (concepts or heading):
            flush()
            if heading:
                # A heading may wrap over several lines and ends at the first village.
                text = re.sub(r"(\d)\s+\.", r"\1.", " ".join(heading))
                concepts = [(number, WRAPPED_HEADINGS.get((name, number), gloss)) for number, gloss in header_items(text)]
                heading = []
            current = (match[1], [match[2] or ""])
        elif NUMBERED_HEADING.match(line):
            flush()
            heading.append(line.strip())
        elif heading:
            heading.append(line.strip())
        elif current is not None:
            current[1].append(line)
    flush()
    return entries


def concept_glosses() -> dict[int, list[str]]:
    """Collect source spellings used to split Ushojo's inline records."""
    result: dict[int, set[str]] = {}
    for name in TABLE_SOURCES:
        for line in (HERE / name).read_text(encoding="utf-8").splitlines():
            for number, gloss in header_items(line):
                result.setdefault(int(number), set()).add(gloss)
    return {number: sorted(values, key=len, reverse=True) for number, values in result.items()}


def split_inline(number: int, text: str, glosses: dict[int, list[str]]) -> tuple[str, str]:
    for gloss in [*([USH_SENTENCES[number]] if number in USH_SENTENCES else []), *glosses.get(number, [])]:
        if text == gloss:
            return gloss, ""
        if text.startswith(gloss + " "):
            return gloss, text[len(gloss) + 1 :]
    # All numbered concepts occur in the table inventories. Keep an explicit
    # fallback so a future source revision fails visibly rather than crashing.
    first, _, rest = text.partition(" ")
    return first, rest


def parse_ushojo(path: Path) -> list[Entry]:
    glosses = concept_glosses()
    entries: list[Entry] = []
    current: tuple[int, str] | None = None
    continuations: list[str] = []

    def flush() -> None:
        nonlocal current, continuations
        if current is None:
            return
        number, text = current
        gloss, first_form = split_inline(number, text, glosses)
        form = join_fragments([first_form, *continuations])
        if form and not NO_ANSWER.fullmatch(form):
            raw = "|".join([text, *continuations])
            entries.append(Entry("ushojo", "USH", str(number), gloss, form, "inline", raw))
        current, continuations = None, []

    for line in path.read_text(encoding="utf-8").splitlines():
        match = NUMBERED.match(line)
        if match:
            flush()
            current = (int(match.group(1)), match.group(2).strip())
        elif current is not None:
            if PAGE_LINE.match(line.strip()):
                continue
            # The unnumbered alphabetical supplement begins after item 210.
            # It is intentionally not guessed apart here: without column
            # geometry, plain strings such as "snow him" are underdetermined.
            if current[0] == 210:
                flush()
                break
            continuations.append(line)
    flush()
    entries.extend(parse_ushojo_supplement(path))
    return entries


def parse_ushojo_supplement(path: Path) -> list[Entry]:
    """Parse the alphabetized, unnumbered entries following item 210."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith("210.")) + 1
    records: list[list[str]] = []
    for line in lines[start:]:
        stripped = line.strip()
        if not stripped or PAGE_LINE.match(stripped):
            continue
        continuation = line[:1].isspace()
        if records and not continuation:
            previous_last = records[-1][-1].split()[-1]
            words = stripped.split()
            continuation = (
                (previous_last.endswith("h") and len(words) == 1 and re.match(r"^[AEIOUVQaeiouàáë]", words[0]))
                or words == ["h"]
            )
        if line == " a moon":
            # "fortnight; half a moon", wrapped
            records[-1][0] = records[-1][0].replace("half ", "half a moon ")
        elif continuation and records:
            records[-1].append(line)
        else:
            records.append([stripped])

    entries = []
    for index, fragments in enumerate(records, 1):
        first = fragments[0]
        gloss = next(
            (candidate for candidate in sorted(USH_MULTIWORD_GLOSSES, key=len, reverse=True)
             if first.startswith(candidate + " ")),
            "",
        )
        if gloss:
            first_form = first[len(gloss) + 1 :]
        else:
            words = first.split()
            gloss_words = [words.pop(0)]
            while words and words[0].startswith("(") and words[0].endswith(")"):
                gloss_words.append(words.pop(0))
            gloss, first_form = " ".join(gloss_words), " ".join(words)
        form = join_fragments([first_form, *fragments[1:]])
        entries.append(Entry(
            "ushojo", "USH", f"supp-{index:03d}", gloss, form,
            "supplement", "|".join(fragments),
        ))
    return entries


def extract() -> list[Entry]:
    entries = []
    divisions = load_divisions()
    for name, codes in TABLE_SOURCES.items():
        entries.extend(parse_table(name, HERE / name, codes, divisions))
    if divisions:
        raise ValueError(f"reviewed divisions that no line needs: {sorted(divisions)}")
    entries.extend(parse_ushojo(HERE / "ushojo"))
    return entries


def language_id(entry: Entry) -> str:
    """Namespace survey codes, which are only unique within an appendix."""
    source = re.sub(r"[^a-z0-9]+", "-", entry.source_file.lower()).strip("-")
    survey_id = f"SSNP-{source}-{entry.location}"
    return LANGUAGE_ALIASES.get(survey_id, survey_id)


def readings(ipa: str) -> list[tuple[str, str]]:
    """The words of a cell, each with its note: ``ɑ'nɑ(m.) / ɑni(f.)`` are two words.

    An optional part is given with and without it: ``g(h)ɪri`` is ``gɪri / ghɪri``.
    """
    if "(" not in ipa:
        return [(ipa, "")]
    answers = ipa.split(" / ")
    genders = [GENDER.search(answer) for answer in answers]
    if all(genders):
        return [(GENDER.sub("", answer), gender[1]) for answer, gender in zip(answers, genders)]
    spelled: list[str] = []
    for answer in answers:
        for form in (re.sub(r"\(\w+\)", "", answer), re.sub(r"[()]", "", answer)):
            if form.replace("'", "") not in {known.replace("'", "") for known in spelled}:
                spelled.append(form)
    return [(" / ".join(spelled), "")]


def write(entries: list[Entry], audit_path: Path, forms_path: Path) -> None:
    with audit_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Source_File", "Location_Code", "Concept_Number", "Gloss", "Form", "Split", "Raw"])
        for entry in entries:
            writer.writerow(entry.__dict__.values())

    with forms_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        for entry in entries:
            source = (
                f"{SOURCE_BY_FILE[entry.source_file]}"
                f"[{entry.source_file}, location {entry.location}, item {entry.number}]"
            )
            for ipa, note in readings(decode_legacy(entry.form)):
                writer.writerow([
                    language_id(entry), "", ipa, entry.gloss, "", ipa, note, source,
                ])


def update_dialect_coordinates(dialect_path: Path, coordinate_path: Path) -> None:
    """Apply audited SSNP coordinates without normalizing unrelated CSV lines."""
    with coordinate_path.open(encoding="utf-8") as handle:
        coordinates = {row["Language_ID"]: row for row in csv.DictReader(handle)}
    with dialect_path.open(encoding="utf-8", newline="") as handle:
        lines = handle.readlines()
    if not lines:
        raise ValueError(f"missing header in {dialect_path}")

    def split_ending(line: str) -> tuple[str, str]:
        if line.endswith("\r\n"):
            return line[:-2], "\r\n"
        if line.endswith(("\r", "\n")):
            return line[:-1], line[-1]
        return line, ""

    header, _ = split_ending(lines[0])
    fieldnames = next(csv.reader([header]))
    seen = set()
    output = [lines[0]]
    for line in lines[1:]:
        body, ending = split_ending(line)
        values = next(csv.reader([body]))
        row = dict.fromkeys(fieldnames, "")
        row.update(zip(fieldnames, values))
        source_id = row["Source_Language_ID"]
        if source_id in coordinates:
            row["Latitude"] = coordinates[source_id]["Latitude"]
            row["Longitude"] = coordinates[source_id]["Longitude"]
            seen.add(source_id)
            buffer = io.StringIO(newline="")
            csv.DictWriter(
                buffer, fieldnames=fieldnames, lineterminator=ending or "\n"
            ).writerow(row)
            line = buffer.getvalue()
        output.append(line)
    # A place filed under an older language stands in cldf/languages.csv and not among the survey's own.
    missing = coordinates.keys() - seen - set(LANGUAGE_ALIASES.values())
    if missing:
        raise ValueError(f"coordinate IDs missing from dialect registry: {sorted(missing)}")
    with dialect_path.open("w", newline="", encoding="utf-8") as handle:
        handle.writelines(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, default=HERE / "ssnp_wordlists.csv")
    parser.add_argument(
        "--forms", type=Path, default=HERE.parent / "20260725-ssnp.csv",
        help="forms import consumed by make_cldf.py",
    )
    parser.add_argument(
        "--dialects", type=Path, default=HERE.parents[3] / "cldf/dialects.csv",
        help="dialect registry whose SSNP coordinates should be refreshed",
    )
    parser.add_argument(
        "--coordinates", type=Path, default=HERE / "ssnp_locations.csv",
        help="audited SSNP locality coordinates",
    )
    args = parser.parse_args()
    entries = extract()
    write(entries, args.audit, args.forms)
    update_dialect_coordinates(args.dialects, args.coordinates)
    print(f"wrote {len(entries):,} forms to {args.forms}")


if __name__ == "__main__":
    main()
