"""Import Emeneau & Burrow's *Dravidian Borrowings from Indo-Aryan* (1962).

``citations.csv`` is a reading of all Dravidian citations of the book against a scan.  It has one row
for each language of an article, in this notation:

    udi- (udip-, udic-) = to rise | (K also) kūsamu, (S) kumbra = potter // < Te.

``|`` separates words with meanings of their own, ``,`` words that share one, and ``//`` introduces
the book's remark on their origin.  A bracket before a word names its source or use and also holds
for the words after it, up to the next such bracket or ``|``.  A bracket after a word gives its stems
or grammar, or a note on the form.  ``?`` before a word is the book's doubt that it belongs here.
Words without a meaning, such as ``gollata, golladi (fem.)``, are forms of the word before them, and
the bracket after the last of them holds for all.  ``Note`` says where a row differs from the print.
The first word of a citation has its ``Source_Key``, which must stay as it is because permanent IDs
depend on it; the others have ``:2``, ``:3`` ... after it.

``dbia.txt`` is OCR text extracted from a two-column scan, and only the article texts come from it.
Most dictionary entries are linear; a small set of entry numbers were placed after their text
by the PDF extractor.  Exact, unique opening phrases repair those boundaries,
and ``parse_audit.csv`` records the result of every extraction.

Each DBIA article, or each lettered part of one, is a form-less loan set.
``data/dravidian-loan-sets.csv`` holds the donor of every set; the build links the words of a settled
set to that donor as loans (see ``dravidian_loans.py``).  Only the sets left open there get a loan
comparison here, if they name an Indo-Aryan entry.
"""

from __future__ import annotations

import csv
import html
import re
import sys
import unicodedata
from itertools import count
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dedr.parser_utils import GRAMMATICAL_MARKERS, resolve_idem  # noqa: E402
from dedr_variants import (  # noqa: E402
    expand_attached_sound_variants, expand_length_variants,
)
from tamil_morphology import extract_tamil_verb_morphology  # noqa: E402

LOAN_SETS = ROOT / "data/dravidian-loan-sets.csv"

BORROWER_LANGUAGES = {
    "Ta": "Tam",
    "Ma": "Mal",
    "Ko": "Kota",
    "To": "Toda",
    "Ka": "Kannada",
    "Kod": "Kodagu",
    "Koḍ": "Kodagu",
    "Tu": "Tulu",
    "Te": "Telugu",
    "Kol": "Kolami",
    "Nk": "Naikri",
    "Pa": "Parji",
    "Ga": "Gadaba",
    "Go": "Gondi",
    "Konda": "Konda",
    "Kui": "Kui",
    "Kuwi": "Kuwi",
    "Kur": "Kurux",
    "Malt": "Malto",
    "Br": "Brahui",
}

# DBIA uses the source labels of DED, for which DEDR's importer has these dialects
# (``data/dedr/abbrevs.py``).
DIALECTS = {
    ("Ga", "S"): "salur", ("Go", "A"): "adil", ("Go", "Koya"): "koya", ("Go", "L"): "maria",
    ("Go", "M"): "maria", ("Go", "Muria"): "muria", ("Go", "Muria, etc."): "muria",
    ("Go", "Pat."): "chanda", ("Go", "Ph"): "mandla", ("Go", "Ph."): "mandla",
    ("Go", "W"): "mandla", ("Go", "W, Ph."): "mandla", ("Kol", "Kin."): "kinwat",
}

DONOR_LABELS = (
    "Skt", "Pkt", "Pali", "Pa", "Ap", "Mar", "H", "Beng", "Guj",
    "OMar", "Or", "Panj", "Bihari",
)

_DONOR_RE = re.compile(
    r"(?<![\w])(" + "|".join(map(re.escape, sorted(DONOR_LABELS, key=len, reverse=True)))
    + r")[.,]?\s+"
)
_ENTRY_RE = re.compile(
    r"(?m)^(\d{1,3})\s*([a-z])?\s+"
    r"(?=(?:" + "|".join(map(re.escape, sorted(BORROWER_LANGUAGES, key=len, reverse=True)))
    + r")\b[.,]?)"
)
# Six articles have parts a and b, each with its own words and donor.
_PART_B_RE = re.compile(r"(?<=\. )b (?=(?:Ta|Ka)\. )")

# The notation of citations.csv (see above).  A separator inside a bracket separates nothing.
_COMMA_RE = re.compile(r", (?![^()]*\))")
_EQUALS_RE = re.compile(r" = (?![^()]*\))")
_BRACKET_RE = re.compile(r" \(((?:[^()]|\([^()]*\))*)\)")
_WORD_RE = re.compile(
    r"(?P<doubt>\? )?(?:\((?P<label>[^()]+)\) )?(?P<form>\S.*?)"
    r"(?P<brackets>(?: \((?:[^()]|\([^()]*\))*\))*)"
)

# The PDF's two-column text layer displaced these numbers to the end of a neighbouring column.
# The anchors are exact, unique entry openings confirmed against the printed ordering/indexes.
BOUNDARY_REPAIRS = {
    "Ta. arankam island formed": "18 Ta. arankam island formed",
    "Ta. allam, nallam ginger": "22 Ta. allam, nallam ginger",
    "Ta. asti property, wealth": "40 Ta. asti property, wealth",
    "Ta. ukkirāņam storehouse": "43 Ta. ukkirāņam storehouse",
    "Ta. ūmattai, ūmattam": "51 Ta. ūmattai, ūmattam",
    "Ta. kēļi fun, jest": "113 Ta. kēļi fun, jest",
    "Ta. komaram inspiration": "124 Ta. komaram inspiration",
    "Ta. (Irawati Karve": "135 Ta. (Irawati Karve",
    "Ta. tuti (-pp-, -tt-)": "212 Ta. tuti (-pp-, -tt-)",
    "30 Ta. mutta-kkācu": "300 Ta. mutta-kkācu",
    "337 Koi ay] ba'vn": "337 Ko. ayḷ ba·vn",
}

ENGLISH_STARTERS = {
    "a", "an", "and", "as", "at", "be", "being", "but", "by", "cf",
    "for", "from", "id", "in", "into", "is", "made", "name", "not",
    "of", "on", "or", "perhaps", "the", "to", "used", "with", "without",
    "one", "kind", "state", "act", "that", "which", "this", "same",
}

# Four donor heads are joined directly to the following English gloss in the
# PDF text layer.  These are mechanical repairs verified from the surrounding
# source transcription, not linguistic normalizations.
DONOR_HEAD_REPAIRS = {
    "samayaopportunity": "samaya",
    "arthaaim": "artha",
    "vihārawalking": "vihāra",
    "piņdārareligious": "piņdāra",
}


def folded(value: str) -> str:
    """Accent/punctuation-insensitive key, including recurring OCR glyphs."""
    value = value.casefold().translate(str.maketrans({
        "ſ": "s", "ş": "s", "ș": "s", "ç": "s", "ț": "t", "ņ": "n",
        "ļ": "l", "đ": "d", "ł": "l", "ŋ": "n",
    }))
    value = "".join(
        char for char in unicodedata.normalize("NFD", value)
        if unicodedata.category(char) != "Mn"
    )
    return re.sub(r"[^a-z]+", "", value)


def dictionary_region(raw: str) -> str:
    start = raw.index("\n1 Ta") + 1
    end = raw.index("## p. 63", start)
    region = raw[start:end]
    for source, replacement in BOUNDARY_REPAIRS.items():
        if region.count(source) != 1:
            raise ValueError(f"DBIA boundary repair anchor is not unique: {source!r}")
        region = region.replace(source, replacement, 1)
    return region


def extract_entries(raw: str):
    """Return monotonically numbered entries recoverable from the OCR stream."""
    region = dictionary_region(raw)
    matches = []
    last_key = (0, "")
    for match in _ENTRY_RE.finditer(region):
        number = int(match.group(1))
        letter = match.group(2) or ""
        # Index/citation numbers can begin a physical OCR line.  Actual entry
        # heads are monotonic, so this cheaply rejects those false positives.
        key = (number, letter)
        if last_key < key and number <= 337:
            matches.append(match)
            last_key = key

    entries = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(region)
        text = region[match.end():end]
        text = re.sub(r"^##.*$", " ", text, flags=re.MULTILINE)
        text = text.replace("\f", " ")
        text = re.sub(r"\[\s*\d+\s*\]", " ", text)
        text = re.sub(r"-\s*\n\s*(?=[a-z])", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        page_matches = list(re.finditer(r"## p\.\s*(\d+)", region[:match.start()]))
        page = page_matches[-1].group(1) if page_matches else "9"
        number, letter = int(match.group(1)), match.group(2) or ""
        if not letter:
            entries.append((number, letter, page, text))
            continue
        part_a, part_b = map(str.strip, _PART_B_RE.split(text))
        if donor_boundary(part_a) == len(part_a):
            # The donor printed after part b is that of both.
            part_a = f"{part_a} {part_b[donor_boundary(part_b):]}"
        entries += [(number, "a", page, part_a), (number, "b", page, part_b)]
    return entries


def donor_boundary(text: str) -> int:
    slash = re.search(r"/\s*(?:\?|<)?\s*(?=(?:" + "|".join(DONOR_LABELS) + r")\b)", text)
    if slash:
        return slash.start()
    donor = _DONOR_RE.search(text)
    return donor.start() if donor else len(text)


def first_form(clause: str) -> str:
    """Extract one safe citation form from a semicolon-delimited clause."""
    clause = clause.strip(" /.,")
    clause = re.sub(r"^\([^)]*\)\s*", "", clause)
    match = re.match(r"([?*]?[\w'’:.·āīūēōṛṝḷḹṃṁḥṅñṭḍṇśṣçşșțņļſăäöüãẽĩõũ-]+)", clause)
    if not match:
        return ""
    form = match.group(1).strip("?.,")
    form = DONOR_HEAD_REPAIRS.get(form, form)
    if folded(form) in ENGLISH_STARTERS or len(folded(form)) < 1:
        return ""
    return unicodedata.normalize("NFC", form)


def source_note(label: str) -> str:
    """Write a source label as DEDR does: ``K also`` is ``K. also``, and ``W, Ph.`` is ``W., Ph.``."""
    return re.sub(r"\b([A-Z]{1,2}|Ph)\b(?!\.)", r"\1.", label)


def read_word(text: str):
    """Take one word of a citation apart: ``(form, stems, tags, notes, label, doubtful)``."""
    match = _WORD_RE.fullmatch(text)
    if not match:
        raise ValueError(f"Not a DBIA word: {text!r}")
    stems, tags, notes = "", [], []
    for bracket in _BRACKET_RE.findall(match["brackets"]):
        grammar = re.fullmatch(r"(?:(obl|pl)\. )?(\S.*)", bracket)
        if bracket.rstrip(".") in GRAMMATICAL_MARKERS:  # (fem.), (caus.)
            tags.append(GRAMMATICAL_MARKERS[bracket.rstrip(".")])
        elif grammar[1] or bracket.endswith("-"):  # (obl. art(t)-), (pl. klāpka), (udip-, udic-)
            if grammar[1]:
                tags.append(GRAMMATICAL_MARKERS[grammar[1]])
            stems = ", ".join(
                variant for stem in grammar[2].split(", ")
                for variant in expand_attached_sound_variants(stem)
            )
        else:  # (g, not k), (in songs), (? a·yri)
            notes.append(source_note(bracket))
    return match["form"], stems, tags, notes, match["label"], bool(match["doubt"])


def citation_rows(citation, source: str):
    """Yield a source row for every word of a citation; an ``id.`` in its gloss is still as printed.

    Words, their stems and labels are laid out like those that come from DEDR.  Optional letters
    (``ag(g)i``) and vowels printed as both long and short give a row for each reading, the later
    ones being variants of the first.
    """
    label = citation["Language"]
    number, gloss = 0, ""
    for group in citation["Citation"].split(" | "):
        group, _, remark = group.partition(" // ")
        words, *meaning = _EQUALS_RE.split(group, maxsplit=1)
        gloss = meaning[0] if meaning else gloss
        words = [read_word(word) for word in _COMMA_RE.split(words)]
        source_label = ""
        for printed, stems, tags, notes, new_label, doubtful in words:
            if not meaning:
                tags = words[-1][2]
            source_label = new_label or source_label
            if source_label:
                notes.insert(0, source_note(source_label))
            if stems and label == "Ta":
                verb = extract_tamil_verb_morphology(f"{printed} ({stems})")
                stems, tags = "", [*tags, *verb.tags]
                notes.append(verb.note)
            if doubtful:
                notes.append("printed with a question mark")
            if doubtful or remark.startswith("?"):
                tags = [*tags, "uncertain"]
            readings = [
                reading for form in expand_attached_sound_variants(printed)
                for reading in expand_length_variants(form)
            ]
            if len(readings) > 1:
                notes.append(f"printed {printed}")
            first_key = ""
            for reading in readings:
                number += 1
                key = citation["Source_Key"] + (f":{number}" if number > 1 else "")
                yield [
                    DIALECTS.get((label, source_label), BORROWER_LANGUAGES[label]),
                    citation["DBIA_ID"], f"{reading} ({stems})" if stems else reading, gloss,
                    "", "", "; ".join(notes), source, "", remark, key, first_key, "", "",
                    " ".join(["loanword", *tags]),
                ]
                first_key = first_key or key


def in_old_places(rows):
    """Order an article's rows so that old addresses such as ``dbia1-2`` still lead to their word.

    These addresses count the rows of an article.  The number that ends a citation's key is the
    place its first word has always had, and the further words take the places that are left.
    """
    places = {row[10]: int(row[10].rsplit("-", 1)[1]) for row in rows if ":" not in row[10]}
    free = (place for place in count(min(places.values())) if place not in places.values())
    return sorted(rows, key=lambda row: places.get(row[10]) or next(free))


def donor_candidates(text: str):
    donor_text = text[donor_boundary(text):]
    candidates = []
    for marker in _DONOR_RE.finditer(donor_text):
        form = first_form(donor_text[marker.end():])
        if form and folded(form):
            candidates.append((marker.group(1), form))
    return candidates


def comparison_confidence(text: str) -> str:
    """Represent DBIA's own degree of commitment without strengthening it."""
    boundary = donor_boundary(text)
    # Qualifiers such as "Prob. Skt." normally occur immediately before the
    # donor label, so retain a short left context without scanning unrelated
    # question marks in the Dravidian citation spans.
    donor = text[max(0, boundary - 40):]
    if re.search(r"(?:^|[/[(;]\s*)\?", donor, re.IGNORECASE):
        return "low"
    if re.search(r"\b(?:perhaps|prob(?:ably)?\.?|possible|possibly)\b", donor, re.IGNORECASE):
        return "medium"
    return "high"


def write_outputs():
    raw = (HERE / "dbia.txt").read_text(encoding="utf-8")
    entries = extract_entries(raw)
    with LOAN_SETS.open(encoding="utf-8", newline="") as handle:
        loan_sets = {row["Set_ID"]: row for row in csv.DictReader(handle)}
    found_numbers = {number for number, _letter, _page, _text in entries}
    citations = {}
    with (HERE / "citations.csv").open(encoding="utf-8", newline="") as handle:
        for citation in csv.DictReader(handle):
            citations.setdefault(citation["DBIA_ID"], []).append(citation)
    unknown = citations.keys() - {f"dbia{number}{letter}" for number, letter, _page, _text in entries}
    if unknown:
        raise ValueError(f"DBIA citations of unknown articles: {sorted(unknown)}")

    params = []
    forms = []
    comparisons = []
    audit = []
    for number, letter, page, text in entries:
        entry_id = f"dbia{number}{letter}"
        source = f"dbia[p. {page}, no. {number}{letter}]" if page else f"dbia[no. {number}{letter}]"
        escaped = html.escape(text)
        etymology = f"<html><body><p>{escaped}</p></body></html>"
        # This is a grouping node for the attested Dravidian loan reflexes.  A
        # donor form in this field would incorrectly display an IA item as a
        # Proto-Dravidian reconstruction, so its headword is intentionally blank.
        params.append([entry_id, "", "PDr", etymology, ""])

        loan_set = loan_sets[entry_id]
        if loan_set["Decision"] == "open" and loan_set["Donor_ID"]:
            comparisons.append([
                f"dbia:{entry_id}:{loan_set['Donor_ID']}",
                entry_id,
                loan_set["Donor_ID"],
                "loan",
                "entry-from-compared",
                comparison_confidence(text),
                source,
                text,
            ])

        rows = [
            row for citation in citations.get(entry_id, ())
            for row in citation_rows(citation, source)
        ]
        resolve_idem(rows)
        forms.extend(in_old_places(rows))
        audit.append([
            entry_id, number, letter, page, "extracted", len(rows),
            " | ".join(form for _lang, form in donor_candidates(text)),
        ])

    for missing in sorted(set(range(1, 338)) - found_numbers):
        audit.append([
            f"dbia{missing}", missing, "", "",
            "OCR entry boundary not recoverable", 0, "",
        ])

    def write(name, header, rows):
        with (HERE / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            if header:
                writer.writerow(header)
            writer.writerows(rows)

    write("params.csv", None, params)
    write("forms.csv", None, forms)
    write("comparisons.csv", [
        "ID", "Entry_ID", "Compared_Entry_ID", "Relation", "Direction",
        "Confidence", "Source", "Evidence",
    ], comparisons)
    write(
        "parse_audit.csv",
        ["DBIA_ID", "Number", "Letter", "Page", "Decision", "Forms", "Candidates"],
        audit,
    )
    print(
        f"wrote {len(params)} loan sets, {len(forms)} words, "
        f"and {len(comparisons)} comparisons of open sets; "
        f"{337 - len(found_numbers)} boundaries need review"
    )


if __name__ == "__main__":
    write_outputs()
