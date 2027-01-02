"""
unify_cldf.py — fold the etyma (parameters.csv) and the attested reflexes (forms.csv) into ONE
table: cldf/forms.csv, one row per node in the etymon graph. Reflexes point at their etymon via a
self-referential `Origin_ID`; etyma have an empty `Origin_ID`. parameters.csv is then removed.

The etymon is NOT duplicated as its own reflex. For each etymon we find its self-reflex — the form
in the etymon's own language whose Form equals the head-word — and fold that reflex's parsed data
(gloss, tags, native/phonemic/original, source) up onto the etymon node, then drop it. The etymon's
free-text etymological header (the CDIAL entry HTML) is stored in a dedicated `Etymology` column,
leaving `Gloss` for the parsed short meaning.

Same-language, non-head-word forms (e.g. OIA variant spellings / reconstructions) are kept but
marked `Relation = variant`; genuine daughter-language reflexes are `Relation = reflex`; etyma have
an empty `Relation`.

Column mapping:
    etymon : Form=headword, Gloss=parsed meaning (from self-reflex), Etymology=CDIAL entry HTML,
             Tags/Native/Phonemic/Original/Source folded from the self-reflex, Description=Etyma,
             Origin_ID="", Relation=""
    reflex : Form=form, Gloss=meaning, Description=notes, Origin_ID=<etymon id>,
             Relation="reflex" | "variant"

Run after make_cldf.py and link_refs.py. ``assign_form_ids.py`` follows this pass, then alignment
runs against the final persistent-ID graph.
"""

import csv
import html
import os
import re
import sys
import unicodedata
from collections import defaultdict
import cognate_sets
import editorial_changes
import source_meta
from section_addresses import SectionAddresses
from source_files import legacy_prefix_files

from dialects import load_dialect_aliases, normalize_dialect
from edges_build import build_edges, write_edges
from burushaski_cognates import apply_catalog as apply_burushaski_catalog
from burushaski_cognates import derivations as burushaski_derivations
from burushaski_comparisons import append_comparisons as append_burushaski_comparisons
from burushaski_comparisons import project_claims as project_burushaski_comparisons
from burushaski_comparisons import write_audit as write_burushaski_comparison_audit
from reconstructions import chosen_heads, is_own, load_burushaski_catalog, select_own_headwords
from utils import language_code

_ADD_PTR = re.compile(r"\s*Add\.\s*\d+\.?")  # the now-defunct "Add. N" pointer after a merge
# separates a main entry's etymology snippet from a merged addendum's; the webapp splits on it and
# renders one accented block per snippet (so no snippet is dropped when addenda fold into a main).
ADD_DELIM = "<!--addendum-->"

DRAVIDIAN_CLADES = {
    "Old Dravidian", "S. Dravidian I", "S. Dravidian II", "C. Dravidian",
    "N. Dravidian", "Brahui",
}
INDO_ARYAN_CLADES = {
    "OIA", "MIA", "Early NIA", "Nuristani", "Pashai", "Chitrali", "Shinaic",
    "Kohistani", "Kunar", "Kashmiric", "Sindhic", "Lahndic", "Punjabic",
    "W. Pahari", "C. Pahari", "E. Pahari", "Eastern", "Bihari", "E. Hindi",
    "W. Hindi", "Rajasthanic", "Gujaratic", "Bhil", "Khandeshi",
    "Marathi-Konkani", "Halbic", "Insular", "Migratory",
}
IRANIAN_CLADES = {
    "Old Iranian", "Middle Iranian", "E. Iranian", "NW Iranian", "SW Iranian", "Pamir",
}

# Internal row layout (positional): the graph columns (Origin_ID/Relation/Variant_Of/
# Borrowed_From) exist only in memory — the serialized forms.csv drops them in favour of
# cldf/edges.csv (see edges_build.py), keeping Redirect plus a node Status column.
UNIFIED = [
    "ID", "Language_ID", "Form", "Gloss", "Native", "Phonemic", "Original", "Cognateset",
    "Description", "Tags", "Source", "Origin_ID", "Etymology", "Relation", "Redirect", "Variant_Of",
    "Borrowed_From",
]
UNIFIED_SERIALIZED = [
    "ID", "Language_ID", "Form", "Gloss", "Native", "Phonemic", "Original", "Cognateset",
    "Description", "Tags", "Source", "Etymology", "Redirect", "Status",
]


def load_borrowings(path="data/borrowings.csv"):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["Borrower_ID"]: r["Source_ID"] for r in csv.DictReader(f)}


def load_strand_oia_redirects(path="data/strand_oia_redirects.csv"):
    with open(path, encoding="utf-8") as f:
        return {
            row["Strand_ID"]: row["CDIAL_ID"]
            for row in csv.DictReader(f)
        }


def load_entry_references(path="data/dedr/entry-references.csv"):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8", newline="") as handle:
        return {row["Form_ID"]: row["Source"] for row in csv.DictReader(handle)}


def apply_borrowings(rows, borrowings):
    ids = {r[0] for r in rows}
    missing = sorted((borrower, source) for borrower, source in borrowings.items()
                     if borrower not in ids or source not in ids)
    if missing:
        raise ValueError(f"Unknown borrowing IDs: {missing}")
    applied = 0
    for row in rows:
        source = borrowings.get(row[0])
        if source:
            row[11] = source
            row[13] = "borrowed"
            row[16] = source
            applied += 1
    return applied


def apply_strand_oia_redirects(etyma_rows, reflex_rows, redirects):
    rows = etyma_rows + reflex_rows
    by_id = {row[0]: row for row in rows}
    missing = sorted(
        (strand, cdial)
        for strand, cdial in redirects.items()
        if strand not in by_id or cdial not in by_id
    )
    if missing:
        raise ValueError(f"Unknown Strand OIA redirect IDs: {missing}")

    for strand, cdial in redirects.items():
        if by_id[strand][1] != "Indo-Aryan" or by_id[cdial][1] != "Indo-Aryan":
            raise ValueError(f"Strand OIA redirect must join Indo-Aryan entries: {strand}, {cdial}")

    redirected = 0
    for row in rows:
        if row[0] in redirects:
            continue
        for column in (11, 14, 15, 16):
            target = redirects.get(row[column])
            if target:
                row[column] = target
                redirected += 1

    etyma_rows[:] = [row for row in etyma_rows if row[0] not in redirects]
    return len(redirects), redirected


def load_inferred_extensions(path="data/cdial/inferred-extensions.csv"):
    """Shape-inferred extended reflexes (see infer_extensions.py) → {legacy form id: "-kk-"}.
    The table keys rows by their line in data/cdial/cdial.csv, which make_cldf turns into the
    legacy id ``<cdial prefix>-<line>``. Missing file → nothing inferred."""
    out = {}
    if not os.path.exists(path):
        return out
    prefix = next(p for p, f in legacy_prefix_files().items() if f == "data/cdial/cdial.csv")
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("Morpheme"):
                out[f"{prefix}-{r['Row']}"] = f"-{r['Morpheme']}-"
    return out


SECTION_HEADWORDS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/cdial/section-headwords.csv")


def load_section_headwords(path=SECTION_HEADWORDS):
    """Headwords of sections where the suffix of the heading does not simply join the etymon → {(entry, suffix): row}.

    Without a ``Morpheme`` the heading names a change of sounds (``with anal. -tt-``: *āttapyatē beside ātapyatē),
    and ``Note`` says which. Otherwise ``Note`` adds to the etymology, such as the participle that took the suffix.
    """
    with open(path, newline="", encoding="utf-8") as fh:
        return {(row["Entry"], row["Suffix"]): row for row in csv.DictReader(fh)}


HEADINGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/cdial/headings.csv")


def heading_text(info: str) -> str:
    """The heading of a group of words in Turner's text without its markup."""
    return html.unescape(re.sub(r"<[^>]+>", "", info)).strip()


def load_headings(path=HEADINGS):
    """Where the words below a heading of Turner's belong, if the build cannot tell by itself → {entry: {heading: row}}.

    A heading is a number (an int here) or a text. A number has a row where the first line of the entry does not list
    its form in that order: many stand only in the Addenda or at the head of their words (``2. *likhyatē 'is written':
    H. likhnā``). A text has one where it names the form that the words come from (``replaced in MIA. by *nikka-``), or
    where it speaks of the whole entry although it follows a number (``Other aberrant forms``).

    ``Section`` is the address that the words go to. A row with a ``Form`` makes that entry, one without leads to an
    entry that exists. Without a ``Section`` the number tells meanings apart, or the text belongs to the whole entry,
    and the words stay with the headword. Where Turner only describes a form (``2. With -kk-``), ``Printed`` is empty
    and ``By`` names who wrote it out. The headings of an addendum stand with the entry that it adds to.
    """
    headings = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            heading = row["Heading"]
            headings.setdefault(row["Entry"], {})[int(heading) if heading.isdigit() else heading] = row
    return headings


def load_language_clades(path="cldf/languages.csv"):
    with open(path, encoding="utf-8") as f:
        return {row["ID"]: row["Clade"] for row in csv.DictReader(f)}


def mark_cross_family_borrowings(rows, language_clades):
    """Classify structurally impossible inheritance edges as loans.

    Dravidian forms only inherit from Proto-Dravidian; forms in all other families cannot inherit
    from an Indo-Aryan node. Iranian forms can inherit from Proto-Indo-Iranian, which the list of
    languages files under Old Indo-Aryan. Existing curated loans remain unchanged, while newly
    detected edges receive the same Relation/Borrowed_From representation as every other borrowing.
    """
    by_id = {row[0]: row for row in rows}
    newly_marked = 0
    for row in rows:
        origin_id = row[11]
        origin = by_id.get(origin_id)
        if not origin:
            continue
        child_clade = language_clades.get(row[1])
        origin_clade = language_clades.get(origin[1])
        dravidian_from_non_proto = (
            child_clade in DRAVIDIAN_CLADES and origin[1] != "PDr"
        )
        iranian_from_proto = origin[1] == "Indo-ir" and child_clade in IRANIAN_CLADES
        non_ia_from_ia = (
            origin_clade in INDO_ARYAN_CLADES and child_clade not in INDO_ARYAN_CLADES
            and not iranian_from_proto
        )
        if not (dravidian_from_non_proto or non_ia_from_ia):
            continue
        if row[13] != "borrowed":
            newly_marked += 1
        row[13] = "borrowed"
        row[16] = origin_id
    return newly_marked


def apply_borrowings_to_unified():
    """Standalone re-apply of data/borrowings.csv onto the built cldf/ (edge-model form).

    Post-cutover the unified file carries no graph columns, so the curated borrowings are
    patched directly into cldf/edges.csv: the borrower's rank-1 attestation edge is replaced
    by (borrower, source, borrowed, 1). Node Status is untouched (an etymon that gains a loan
    source stays an entry — matching the in-pipeline behaviour of apply_borrowings, which only
    rewrites the graph columns of etyma rows)."""
    import edges_build

    with open("cldf/edges.csv", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header != edges_build.EDGES_HEADER:
            raise ValueError("cldf/edges.csv is not in edge-table format")
        edges = list(reader)
    borrowings = load_borrowings()
    node_ids = set()
    with open("cldf/forms.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            node_ids.add(row["ID"])
    applied = 0
    by_child_rank1 = {}
    for e in edges:
        if e[3] == "1" and e[2] in ("reflex", "borrowed", "variant"):
            by_child_rank1[e[0]] = e
    for borrower, source in borrowings.items():
        if borrower not in node_ids or source not in node_ids:
            continue
        existing = by_child_rank1.get(borrower)
        if existing is not None:
            existing[1], existing[2] = source, "borrowed"
        else:
            edge = [borrower, source, "borrowed", "1", "", "", ""]
            edges.append(edge)
            by_child_rank1[borrower] = edge
        applied += 1
    edges.sort(key=lambda e: (e[0], e[2], int(e[3]), int(e[4]) if e[4] else 0, e[1]))
    with open("cldf/edges.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(edges_build.EDGES_HEADER)
        w.writerows(edges)
    print(f"re-applied {applied} curated borrowings to cldf/edges.csv", file=sys.stderr)


def strip_marker(pid: str) -> str:
    """Reflex Parameter_IDs may carry a borrowing / semi-tatsama marker (>, ~)."""
    return pid[1:] if pid and pid[0] in ">~" else pid


def link_sources(forms):
    """Who made the links that a row of a source file has, {form ID: its Link_Source}.

    A second form in the same cell hangs on the first because the source lists the two together. That link is the
    source's own, so the column says nothing about it unless the row also names the word that its forms hang on.
    """
    return {
        row["ID"]: row["Link_Source"] for row in forms
        if row.get("Link_Source") and not (
            row.get("Variant_Of") and row["Parameter_ID"]
            and not row.get("Variant_Of_Key") and not row.get("Borrowed_From_Key")
        )
    }


def lending_language(info):
    """The label before the arrow: H in "H →", Kaf in "Pre-IA. <i>*ċvitra</i>- &gt; Kaf. <i>c̣</i>- → Ind. …"."""
    labels = re.sub(r"<i>.*?</i>-?", " ", info.partition("→")[0]).split()
    return labels[-1].rstrip(".") if labels else ""


def loan_sources(forms, language_ids, dialect_aliases):
    """The form that each borrowed sub-reflex comes from, {form ID: source form ID}.

    A CDIAL note "(→ H. …, B. …)" lists forms borrowed FROM the reflex that carries it. parse.py
    splits them into rows with the Cognateset "<subnum>:<label of the lending language> →". The
    source is on the same etymon and section number, in the named language or dialect, and its note
    lists the form (as a rule only one note there has an arrow). Without such a note there is none.
    """
    def key(row, language):
        section = (row["Cognateset"] or "").partition(":")[0]
        return strip_marker(row["Parameter_ID"]), section, language

    lists = defaultdict(list)
    for row in forms:
        if "→" in (row["Description"] or ""):
            lists[key(row, row["Language_ID"])].append(row)
    sources = {}
    for row in forms:
        info = (row["Cognateset"] or "").partition(":")[2]
        if "→" not in info:
            continue
        language, dialect = normalize_dialect(
            language_code(lending_language(info)), "", dialect_aliases, language_ids
        )
        candidates = [
            other for other in lists.get(key(row, language), ())
            if other is not row and (not dialect or dialect in other["Tags"].split())
        ]
        naming_it = [o for o in candidates if f"<i>{row['Original']}</i>" in o["Description"]]
        if candidates:
            sources[row["ID"]] = (naming_it or candidates)[0]["ID"]
    return sources


_EXT_MORPH = re.compile(r"<i>([^<]+)</i>")
_BRACKETS = re.compile(r"\([^()]*\)|\[[^][]*\]")
# Turner's pleonastic extension morphemes. A section headed "with -X-" / "-X- or -Y-" / "-X- (cf. …)"
# is only read as an extension when X is one of these; anything else ("with -ima-", "with -u-,
# -uka-", "-uḍa- (< *kuḍa-", "with -cc-") is a suffix or sound variant, not an extended stem.
_PLEONASTIC = {
    "kk", "kka", "akka",
    "ḍ", "ḍa", "ṭ", "ṭa", "ṭṭ",
    "l", "ll", "la", "lla",
    "r", "ra",
    "tt",
}
# leading "with -X-" (optionally "with anal. -X-" / "with unexpl. -X-") or a bare "-X-" opening
_EXT_WITH = re.compile(r"(?i)^(?:with\s+(?:anal\.\s+|unexpl\.\s+)?)?-<i>([^<]+)</i>-")
# headers that open like an extension but describe a sound substitution — left to sound_variant()
_EXT_NOT = re.compile(r"(?i)\bin place of\b|\bfor\s+-<i>")


def _explicit_ext_header(info: str) -> bool:
    """``ext. …`` anywhere, or a header that is exactly a bare ``-<i>X</i>-``."""
    return bool(re.search(r"\bext\b", info, re.I) or re.fullmatch(r"-<i>[^<]+</i>-", info))


def ext_morpheme(info: str) -> str | None:
    """The extension suffix in a CDIAL section header — ``ext. -<i>kk</i>-``, a bare ``-<i>kk</i>-``,
    or ``with -<i>ḍa</i>-`` / ``-<i>l</i>- or -<i>ll</i>-`` / ``with anal. -<i>kk</i>-`` when the
    morpheme is a known pleonastic extension — returned as ``-kk-`` (tags stripped), else None. These
    sections mark reflexes descending from a morphologically extended stem of the headword. When a
    header offers alternatives ("-l- or -ll-", "-kk- and -l-") the first morpheme names the node."""
    info = _BRACKETS.sub("", info)  # "sukumāra- [Perh. ← MIA. … with ext. -la-]" is about the headword
    if _explicit_ext_header(info):
        ext = re.search(r"\bext\b", info, re.I)  # "in which -t- > -l-, or ext. -ll-" names -ll-
        m = ext and _EXT_MORPH.search(info, ext.end()) or _EXT_MORPH.search(info)
        return f"-{m.group(1)}-" if m else None
    m = _EXT_WITH.match(info)
    if m and m.group(1) in _PLEONASTIC and not _EXT_NOT.search(info):
        return f"-{m.group(1)}-"
    return None


def ext_promotion_pass(info: str) -> int:
    """Promotion order of a derived-form section within its entry. Synthetic ``<etymon>-<n>`` ids
    are numbered in promotion order and curated etymology sidecars cite them, so headers recognised
    since the ids were first minted (the ``with -X-`` phrasings) are promoted in a second pass,
    after every ``ext.`` / bare ``-X-`` / causative / ``Deriv. with -X-`` section of the entry."""
    return 0 if _explicit_ext_header(info) or not ext_morpheme(info) else 1


def is_derivation_section(info: str) -> bool:
    """Whether a CDIAL descendant-group heading labels the forms as derivatives."""
    plain = re.sub(r"<[^>]+>", "", info).strip()
    return re.match(r"(?i)^deriv", plain) is not None


def derivation_morpheme(info: str) -> str | None:
    """An explicit suffix from ``Deriv. ... with -<i>X</i>-`` headings.

    Generic ``Deriv.`` groups do not posit an intermediate form and are represented by a
    ``derived`` tag on their reflexes.  Only a printed ``with -X-`` supplies enough structure to
    retain a separate derived branch.
    """
    if not is_derivation_section(info):
        return None
    match = re.search(r"(?i)\bwith\s+-\s*<i>([^<]+)</i>\s*-", info)
    return f"-{match.group(1)}-" if match else None


def section_kind(info: str):
    """Classify a section header as a derived-form section that we promote to its own entry →
    (kind, suffix, tag). Generic derivative sections are deliberately excluded: without a printed
    morpheme they do not identify an intermediate lexeme. Returns (None, None, None) otherwise."""
    m = ext_morpheme(info)
    if m:
        return ("ext", m, "ext:" + m.strip("-"))
    plain = re.sub(r"<[^>]+>", "", info).strip()
    if re.match(r"(?i)^caus", plain):
        return ("caus", "-āpaya-", "caus")  # Pali carāpēti, Hindi carānā beside cárati
    m = derivation_morpheme(info)
    if m:
        return ("deriv-morph", m, "ext:" + m.strip("-"))
    return (None, None, None)


_FORM_NUMBER = re.compile(r"(?:Addenda\b.*?[.)\]:,]\s+)?(\d{1,2})(?=\.(?!\d)|\s*$)(?!\.\s*\(?X\b)")


def form_number(info: str, last: int) -> int:
    """The number of the headword's form under which Turner has the words below this heading.

    ``2``, ``2. *likhyatē 'is written'`` and ``Addenda: *jhukkati. 3. *jhōkkati`` name it. Words without a heading,
    below a plain ``Deriv.`` or at the beginning of the Addenda belong to the headword as a whole (0), and so do
    those that he counts by the word they were crossed with (``4. X gaṁthaï``). Any other heading stands inside
    a numbered paragraph and keeps its number (``last``).
    """
    plain = re.sub(r"<[^>]+>", "", info).strip()
    if number := _FORM_NUMBER.match(plain):
        return int(number[1])
    if not plain or is_derivation_section(info) or re.match(r"Addenda\b|\d", plain):
        return 0
    return last


_CROSS = re.compile(r"\bX\b[^<]*<smallcaps>([^<]+)</smallcaps>")


def contamination(info: str) -> str | None:
    """A CDIAL "X ⟨Y⟩" header marks reflexes crossed/blended with another etymon Y (contamination);
    return Y's head-word (NFC), else None."""
    m = _CROSS.search(info)
    return nfc(m.group(1).strip().rstrip("-").strip()) if m else None


_OIA_VOWELS = set("aāiīuūeēoōṛṝḷ")

# ``poss. < *amaulya-``, ``Conn. with S. chero doubtful``: Turner doubts that the group belongs here.
# \b excludes "Possessive"
_UNCERTAIN = re.compile(
    r"(?i)^(?:(?:or|here also|just) )?(?:poss|prob|perh|dub|maybe|uncertain)\b|doubtful|connexion|\bconn\.|relationship"
)
_REDUP = re.compile(r"(?i)^redup")
# a leading grammatical label on a section header ("Adj. forms", "f. *X", "tr. with e") → tag token.
# Causatives and explicit-morpheme derivative sections are promoted to their own entries. Generic
# derivative sections receive the canonical ``derived`` tag below.
_GRAM_TAG = {
    "adj": "adj", "adv": "adv", "tr": "tr", "intr": "intr", "pron": "pron", "postp": "postp",
    "num": "num", "fem": "f", "masc": "m", "neut": "n", "f": "f", "m": "m", "n": "n",
    "pres": "pres", "pret": "pret", "pp": "pp", "ppp": "ppp", "pass": "pass", "fut": "fut",
    "inf": "inf", "ger": "ger", "impv": "impv", "opt": "opt",
    "sg": "sg", "pl": "pl", "du": "du",
    "nom": "nom", "acc": "acc", "gen": "gen", "dat": "dat", "loc": "loc", "abl": "abl",
    "instr": "instr", "voc": "voc", "obl": "obl",
}


def section_flags(info: str) -> list[str]:
    """Structured flags a section header carries: etymological hedge (uncertain), reduplication,
    alternate form, and a leading grammatical label (Adj., pres., pp., obl., …). Additive tags."""
    p = re.sub(r"<[^>]+>", "", info).strip()
    out = []
    if is_derivation_section(info):
        out.append("derived")
    # a doubt in brackets is about something else; "H →?": probably borrowed from the Hindi word
    if _UNCERTAIN.search(_BRACKETS.sub("", p).strip()) or p.endswith("→?"):
        out.append("uncertain")
    if _REDUP.match(p):
        out.append("reduplicated")
    if re.match(r"(?i)^altern", p):
        out.append("alternate")
    m = re.match(r"(?i)^([a-z]+)\.", p)  # a grammatical abbreviation followed by a period
    if m and _GRAM_TAG.get(m.group(1).lower()):
        out.append(_GRAM_TAG[m.group(1).lower()])
    return out


def strip_accent(s: str) -> str:
    """Drop the Vedic pitch accent (combining acute / grave) from an OIA head-word. The mark of ś is none."""
    return unicodedata.normalize("NFC", re.sub("(?<![sS])[\u0301\u0300]", "", unicodedata.normalize("NFD", s)))


_VOWEL = f"[{''.join(sorted(_OIA_VOWELS))}\u0325\u0329]"  # the rings of r̥ and r̩ stand for the vowel


def verb_stem(word: str, endings: str) -> str | None:
    """A verb without its ending -ati, -atē (``endings`` lists the vowels before t); None for any other word.

    A verb in -ayati loses -aya- as well, unless it has no other vowel: piccayati gives picc-, ḍayatē gives ḍay-.
    """
    stem = re.sub(rf"[{endings}]t[iē]$", "", word)
    if stem == word:
        return None
    root = stem.removesuffix("ay")
    return root if re.search(_VOWEL, root) else stem


def stem_before_suffix(word: str) -> str:
    """An attested stem without a last consonant that Middle Indo-Aryan lost: Prakrit vahaḍa beside váhas."""
    if len(re.findall(_VOWEL, word)) > 1:
        word = re.sub(r"(?<=[vm]a)nt$|(?<=[aiu])[sdtrk]$", "", word)
    return word.removesuffix("n")


def derived_headword(base: str, suffix: str, language: str) -> str:
    """The headword of a word that is derived from an etymon with a suffix, always reconstructed (*).

    An Indo-Aryan verb takes the suffix before its ending and stays a complete verb: *dravaḍati beside
    dravati, *pacyalatē beside pacyátē. A causative is a verb in -āpayati, whatever it comes from: *jānāpayati
    beside jānā́ti, *utsukyāpayati beside *utsukya. Anything else is a stem and keeps a hyphen: *kaṭukk- beside
    kaṭu. Where this does not hold, data/cdial/section-headwords.csv gives the headword.
    """
    bare, morph = strip_accent(base).lstrip("*"), strip_accent(suffix).strip().strip("-")
    causative = morph == "āpaya"
    stem = verb_stem(bare, "aāēō" if causative else "a") if language == "Indo-Aryan" else None
    if causative:
        ending = "ti"
    elif stem is None:
        ending = "-"
    else:
        ending = bare[-2:] if morph.endswith("a") else "a" + bare[-2:]
    if stem is None:
        # a reconstructed root such as *bʰann keeps its last consonant
        root = bare if strip_accent(base).startswith("*") or language != "Indo-Aryan" else stem_before_suffix(bare)
    else:
        root = stem
    if root.endswith("ā"):
        root = root[:-1] + "a"
    vowel = morph[:1] in _OIA_VOWELS
    if vowel and stem is None and root.endswith("a"):
        root = root[:-1]  # a stem in -a loses it before a vowel: *uccakka- beside ucca
    link = "a" if morph and not vowel and not re.search(_VOWEL + "$", root) else ""
    return "*" + root + link + morph + ending


_WITH_SUB = re.compile(r"(?i)-?<i>([^<]+)</i>-?\s+in place of\s+-?<i>([^<]+)</i>-?")
_WITH_INIT = re.compile(r"(?i)^with\s+<i>([^<]+)</i>-")
# a "< <form>" reference (italic or smallcaps) — the source of an alternate/replacement etymology
_ETYM_REF = re.compile(r"(?:&lt;|<)\s*-?(?:<i>(\*?[^<]+?)</i>|<smallcaps>(\*?[^<]+?)</smallcaps>)")
# not the ending of "Replaced by MIA. caus. form in -<i>āvēi</i>" nor a reference in brackets
_REPLACED_BY = re.compile(
    r"(?i)^replaced\s+by\b[^<(]*?(?<!-)(?:<i>(\*?[^<]+?)</i>|<smallcaps>(\*?[^<]+?)</smallcaps>)"
)


def _ref_form(m) -> str | None:
    """The head-word captured by an _ETYM_REF / _REPLACED_BY match (either group), tidied."""
    if not m:
        return None
    w = (m.group(1) or m.group(2) or "").strip().rstrip("-").strip()
    return nfc(w) or None


def spelled_as_here(form: str) -> str:
    """A form of Turner's in the letters of the tables: bh → bʰ, ṅ → ŋ, r̥ → r̩."""
    return re.sub("(?<=[kgcjṭḍtdpb])h", "ʰ", nfc(form)).replace("ṅ", "ŋ").replace("r\u0325", "r\u0329")


def sound_variant(info: str, base_bare: str):
    """Generate a sound-variant proto-form from a section header applied to the (accent-stripped)
    base head-word: 'with A in place of B' → substitute B→A; initial 'With X-' → prepend a consonant,
    or replace the leading vowel with a vowel. Returns (word, short-label) or None."""
    m = _WITH_SUB.search(info)
    if m:
        new = strip_accent(m.group(1)).strip("-").strip()
        old = strip_accent(m.group(2)).strip("-").strip()
        if new and old and old in base_bare:
            return ("*" + base_bare.replace(old, new), f"with {new} for {old}")
        return None
    m = _WITH_INIT.match(info)
    if m:
        x = strip_accent(m.group(1)).strip("-").strip()
        if not x or not base_bare:
            return None
        has_vowel = any(c in _OIA_VOWELS for c in x)
        has_cons = any(c.isalpha() and c not in _OIA_VOWELS for c in x)
        base_vowel_initial = base_bare[0] in _OIA_VOWELS
        if has_vowel and not has_cons and base_vowel_initial:
            return ("*" + x + base_bare[1:], f"with {x}-")  # vowel: replace the leading vowel
        if has_cons and not has_vowel and base_vowel_initial:
            return ("*" + x + base_bare, f"with {x}-")  # single consonant onto a vowel-initial base
        return None  # CV syllable (a compound member) or would form a consonant cluster — skip
    return None


def nfc(s: str) -> str:
    """Head-words and forms can disagree on Unicode normalisation (precomposed vs combining); compare
    them NFC-folded so a self-reflex like OIA aṅgúli is recognised as the head-word."""
    return unicodedata.normalize("NFC", s)


def section_entry(target):
    """The CDIAL entry of a numbered head-form: "13574-2" → "13574", "7799q-2" → "7799q"; "" for anything else."""
    section = re.fullmatch(r"(\d+[a-z]?)-\d+", target)
    return section[1] if section else ""


# Main entries include occasional lettered supplements (d583A, d4896(a)). Keep this deliberately
# narrower than every PDr parameter: da1...da61 are addenda folded into main DEDR entries during
# unification, while DBIA's form-less comparison groupings are not DEDR entries at all.
DEDR_PARAMETER_ID = re.compile(r"d\d+(?:[A-Za-z]|\([a-z]\))?")
PDR_HEADWORD_AUDIT = "cldf/pdr-headword-audit.csv"
PDR_BOOKS = {"krishnamurti", "pfeiffer2018", "southworth2006proto", "southworth2005m", "kobayashi2022"}  # data/dedr/pdr.csv


def citation_keys(source: str) -> set[str]:
    """Return bibliography keys from a semicolon-delimited CLDF citation string."""
    return {
        chunk.strip().split("[", 1)[0]
        for chunk in (source or "").split(";")
        if chunk.strip()
    }


def is_dedr_entry(p):
    return p.get("Language_ID") == "PDr" and bool(DEDR_PARAMETER_ID.fullmatch(p["ID"]))


def spellings(row):
    """The spellings of a reconstruction, in its row and as its author prints it, without what stands around them."""
    return {nfc(row.get(column) or "").strip("*- ") for column in ("Form", "Original")} - {""}


def accepted_pdr_headword(p, group, choice):
    """The form that Aryaman accepted as the head of this DEDR entry (``data/reconstructions/dravidian.csv``).

    Returns the headword, its row, the tier and a note, or None.  The form is either Jambu's own reconstruction, which
    has a row with its own tag, or one of the published forms, which ``choice`` names.  That one keeps the spelling of
    its author in its own row; the headword may be spelled like Krishnamurti's forms.
    """
    proto = [row for row in group if row.get("Language_ID") == "PDr"]
    if own := next((row for row in proto if is_own(row)), None):
        head, row, tier = own["Form"], own, "jambu-own"
        note = "Jambu's own reconstruction, accepted by Aryaman Arora."
    elif choice:
        row = next((
            row for row in proto
            if nfc(choice["Printed"]).strip("*- ") in spellings(row) and choice["Source"] in citation_keys(row["Source"])
        ), None)
        if row is None:
            raise ValueError(f"{p['ID']}: no Proto-Dravidian form {choice['Printed']} of {choice['Source']}")
        head, tier = choice["Form"], "jambu-choice"
        note = "Published form that Aryaman Arora accepted in place of another published one."
    else:
        return None
    # The row of the old head may be spelled in Jambu's letters, with the letters of its author beside it.
    old = nfc(p.get("Name", "")).strip("*- ")
    if old and not any(old in spellings(other) for other in proto):
        raise ValueError(f"{p['ID']}: {p['Name']} has no row of its own and would be lost below {head}")
    return head, row, tier, note


def doubt_of(row):
    """The tag of a published form that its own source doubts ("*aṭ- (?)"): the entry it heads has it too."""
    return "uncertain" if "uncertain" in (row.get("Tags") or "").split() else ""


def select_pdr_headwords(params, forms_by_param, choices=None):
    """Apply the editorial headword hierarchy to DEDR Proto-Dravidian entries.

    A form that Aryaman Arora accepted for this entry comes first (``accepted_pdr_headword``).
    Existing parameter heads come from the curated Krishnamurti/Pfeiffer reconstruction file and
    win over all others. A blank head next takes the first source-ordered Merriam database row explicitly
    classified as Proto-Dravidian. If neither exists, the first surviving DEDR reflex supplies a
    visibly non-reconstructed display head, which ``branch_headwords.py`` later replaces with the
    reconstruction of a branch where one covers the words. Obsolete DEDR slots without any of those
    evidence layers remain blank and are reported as unresolved.

    The function mutates only the in-memory parameter names and returns a complete decision audit;
    independently keyed Merriam rows remain graph nodes and are never folded into the entry, and
    neither is a published form that ``choices`` names (the rows of ``chosen_heads``).
    """
    choices = choices or {}
    decisions = {}
    for p in params:
        parameter_id = p["ID"]
        if not is_dedr_entry(p):
            continue

        group = forms_by_param.get(parameter_id, ())
        if accepted := accepted_pdr_headword(p, group, choices.get(parameter_id)):
            p["Name"], row, tier, note = accepted
            decisions[parameter_id] = {
                "Parameter_ID": parameter_id,
                "Headword": p["Name"],
                "Strategy": tier,
                # The own form is folded into the entry, the published one remains a node.
                "Source_Form_ID": row["ID"] if tier == "jambu-choice" else "",
                "Source_Language_ID": row["Language_ID"],
                "Source": row["Source"],
                "Tags": row["Tags"] if tier == "jambu-own" else "",
                "Note": note,
            }
            continue
        strategy = "krishnamurti-pfeiffer"
        head = nfc(p.get("Name", ""))
        printed = [
            row for row in group
            if row.get("Language_ID") == "PDr" and citation_keys(row.get("Source", "")) & PDR_BOOKS
        ]
        # The row of the form can lack the hyphen at its end, and *kam(p)a- has one for each of its two readings.
        selected = next((row for row in printed if nfc(row["Form"]) == head), None) or next(
            (row for row in printed if head.strip("*- ") in spellings(row)), None)
        tags = ""
        note = "Existing curated Krishnamurti/Pfeiffer reconstruction retained."

        if not p.get("Name", "").strip():
            selected = next(
                (
                    row for row in group
                    if row.get("Language_ID") == "PDr"
                    and "merriam2026dravidiandb" in citation_keys(row.get("Source", ""))
                ),
                None,
            )
            if selected:
                strategy = "merriam-pdr"
                p["Name"] = selected["Form"]
                tags = doubt_of(selected)
                note = "First source-ordered Merriam database reconstruction classified as PDr."
            else:
                selected = next(
                    (
                        row for row in group
                        if "dedr" in citation_keys(row.get("Source", ""))
                        and row.get("Form", "").strip()
                    ),
                    None,
                )
                if selected:
                    strategy = "dedr-reflex"
                    p["Name"] = selected["Form"]
                    tags = "not-reconstructed"
                    note = (
                        "No PDr reconstruction is available; the display head is the first "
                        "surviving DEDR reflex and is not a reconstruction."
                    )
                else:
                    strategy = "unresolved"
                    note = "No curated PDr head, Merriam PDr row, or surviving DEDR reflex exists."

        decisions[parameter_id] = {
            "Parameter_ID": parameter_id,
            "Headword": p.get("Name", ""),
            "Strategy": strategy,
            # Curated PDr self-reflexes are folded into the etymon later in this function, so they
            # cannot serve as durable graph pointers. Merriam and DEDR fallbacks remain nodes.
            "Source_Form_ID": (
                selected.get("ID", "")
                if selected and strategy != "krishnamurti-pfeiffer"
                else ""
            ),
            "Source_Language_ID": selected.get("Language_ID", "") if selected else "",
            "Source": selected.get("Source", "") if selected else "",
            "Tags": tags,
            "Note": note,
        }
    return decisions


def write_pdr_headword_audit(decisions, path=PDR_HEADWORD_AUDIT):
    fields = [
        "Parameter_ID", "Headword", "Strategy", "Source_Form_ID",
        "Source_Language_ID", "Source", "Tags", "Note",
    ]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            decisions[key]
            for key in sorted(
                decisions,
                key=lambda value: (int(re.search(r"\d+", value).group()), value),
            )
        )


def main():
    with open("cldf/parameters.csv", encoding="utf-8") as f:
        params = list(csv.DictReader(f))
    params.extend(cognate_sets.entries())
    params.extend(editorial_changes.old_numbers(params))
    with open("cldf/forms.csv", encoding="utf-8") as f:
        forms = list(csv.DictReader(f))
    source_entry_by_id = {
        row["ID"]: row.get("Parameter_ID", "") for row in forms if row.get("Parameter_ID")
    }
    entry_references = load_entry_references()

    # Preserve rich importers' immutable source-local record keys outside the unified CLDF table.
    # assign_form_ids.py consumes this sidecar after graph construction; keeping it separate avoids
    # exposing ingestion bookkeeping as linguistic columns in the published wordlist.
    meta = source_meta.load()

    def stable_source_key(row):
        key = row.get("Entry_Key", "")
        if not key:
            return ""
        dialect_prefix = meta.flag(
            (row.get("Source") or "").split("[", 1)[0], "identity", "key_dialect_prefix"
        )
        if dialect_prefix:
            dialects = sorted(
                tag for tag in (row.get("Tags") or "").split()
                if tag.startswith(dialect_prefix)
            )
            if dialects:
                return key + ":attestation:" + "|".join(dialects)
        return key

    source_key_counts = defaultdict(int)
    for row in forms:
        if key := stable_source_key(row):
            source_key_counts[key] += 1
    source_keys = [
        (row["ID"], stable_source_key(row))
        for row in forms
        # A key identifies a form only when it is unique. Some compound analyses repeat one lexical
        # entry once per proposed etymon; those need a future edge-model migration, so retain their
        # existing registry identity instead of pretending the shared entry key is node-unique.
        if stable_source_key(row) and (
            meta.flag(
                (row.get("Source") or "").split("[", 1)[0], "identity", "keyed_duplicates_allowed"
            )
            or source_key_counts[stable_source_key(row)] == 1
        )
    ]

    # Rich manual sources can describe graph relations with stable source-local
    # keys before make_cldf assigns numeric IDs. Resolve those keys here.
    source_id_by_key = {}
    for r in forms:
        if r.get("Entry_Key"):
            source_id_by_key.setdefault(r["Entry_Key"], r["ID"])

    params_by_id = {p["ID"]: p for p in params}
    graph_node_ids = set(params_by_id) | {r["ID"] for r in forms}

    def resolve_graph_ref(value):
        if not value:
            return ""
        if value.startswith("id:"):
            target = value[3:]
            # CDIAL's numbered head-forms (13574-2) become nodes only in the loop below; a number
            # that no entry has is caught with the edges.
            known = target in graph_node_ids or section_entry(target) in params_by_id
            return merges.get(target, target) if known else ""
        return source_id_by_key.get(value, "")

    forms_by_param = defaultdict(list)
    for r in forms:
        forms_by_param[r["Parameter_ID"]].append(r)

    # Rows of cited words that gave way to an accepted reconstruction of Jambu's own.
    replaced_heads = select_own_headwords([p for p in params if not is_dedr_entry(p)], forms_by_param)

    pdr_headwords = select_pdr_headwords(params, forms_by_param, chosen_heads())
    write_pdr_headword_audit(pdr_headwords)

    # For each etymon, locate its self-reflex: the form in the etymon's own language whose Form is
    # the head-word. Its parsed data folds up onto the etymon and the reflex row is then dropped.
    self_reflex_ids = set(replaced_heads)
    folded = {}  # etymon ID -> the self-reflex form row
    for p in params:
        for r in forms_by_param.get(p["ID"], ()):
            # Merriam's rows are independently keyed reconstruction claims. Even when a PDr form
            # equals the legacy DEDR display head, keep that sourced node rather than folding it
            # into the dictionary entry and losing its upstream record identity.
            is_merriam_reconstruction = "merriam2026dravidiandb[" in r.get("Source", "")
            # So does a published form that was picked as the head: the entry would hide whose it is.
            is_chosen_head = pdr_headwords.get(p["ID"], {}).get("Strategy") == "jambu-choice"
            if (
                not is_merriam_reconstruction
                and not is_chosen_head
                and r["Language_ID"] == p["Language_ID"]
                and nfc(r["Form"]) == nfc(p["Name"])
            ):
                self_reflex_ids.add(r["ID"])
                folded.setdefault(p["ID"], r)

    # addenda→main merges (computed by head-word in link_refs.py)
    merges = {}
    if os.path.exists("cldf/merges.csv"):
        with open("cldf/merges.csv", encoding="utf-8") as f:
            merges = {r["Addendum_ID"]: r["Main_ID"] for r in csv.DictReader(f)}

    # ---- build etymon rows -------------------------------------------------
    G, NA, PH, OR, DE, TG, SR_, ET, RD = 3, 4, 5, 6, 8, 9, 10, 12, 14  # column indices
    etyma_rows, etyma_by_id = [], {}
    for p in params:
        header = p["Description"]
        # CDIAL entries carry the full dictionary entry as HTML (starting with a tag — <html><body>
        # or a bare <number>/<b> depending on the bs4 parser); other sources (Dravidian/Munda/
        # Nuristani) put the plain meaning there instead.
        is_html = header.lstrip().startswith("<")
        gloss = "" if is_html else header
        etymology = p.get("Etymology", "") or (header if is_html else "")
        native = phonemic = original = ""
        tags = p.get("Tags", "")
        source = p.get("Source", "") or entry_references.get(p["ID"], "")
        headword_decision = pdr_headwords.get(p["ID"])
        if headword_decision:
            tags = headword_decision["Tags"]
            headword_source = headword_decision["Source"]
            if headword_source:
                source = ";".join(dict.fromkeys(
                    chunk for chunk in (source, headword_source) if chunk
                ))
        sr = folded.get(p["ID"])
        if sr:  # fold the self-reflex's parsed data into empty etymon fields
            gloss = gloss or sr["Gloss"]
            tags = tags or sr.get("Tags", "")
            native = native or sr["Native"]
            phonemic = phonemic or sr["Phonemic"]
            original = original or sr["Original"]
            source = source or sr["Source"]
        row = [p["ID"], p["Language_ID"], p["Name"], gloss, native, phonemic, original,
               "", p.get("Etyma", ""), tags, source, "", etymology, "", "", "", ""]
        etyma_rows.append(row)
        etyma_by_id[p["ID"]] = row

    # ---- build reflex rows (self-reflexes dropped; addenda reflexes re-parented) ------
    # A CDIAL entry's header lists numbered derived forms (`2. *kṣata-². 3. *kṣaṇana-. …`); each is a
    # lexeme in its own right, so we promote it to an entry derived from the head (form 1 = the
    # etymon). Reflexes are grouped into those forms by the `info` half of their Cognateset
    # ("subnum:info" → info is the form number). Non-numeric info carries forward the most recent
    # form number; form 1 (or no numbered form) stays on the head.
    n_reflex = n_variant = n_section = n_borrowed = n_lone = n_ext = n_crossed = n_svar = 0
    n_deriv_flat = 0
    n_replaced = n_altern = 0
    n_ext_inferred = n_ext_inferred_nodes = 0
    inferred_ext = load_inferred_extensions()
    section_headwords = load_section_headwords()
    headings = load_headings()
    addresses = SectionAddresses.read()
    named = {heading for rows in headings.values() for heading in rows if isinstance(heading, str)}
    as_printed = {}  # (entry, heading of that table) -> the heading with its markup
    for row in forms:
        info = (row.get("Cognateset") or "").partition(":")[2]
        if info and heading_text(info) in named:
            pid = strip_marker(row["Parameter_ID"])
            as_printed.setdefault((merges.get(pid, pid), heading_text(info)), info)
    sections = {}  # entry -> {Turner's number or heading: address of the form}, which the Addenda to the entry use as well
    section_forms = {}  # entry -> {spelling of such a form: its address}
    described = {}  # address of a form in headings.csv -> 'sound-variant' or 'replaced', a tag that its words have too
    reflex_rows = []
    ext_entry_rows = []  # synthetic extension/caus/morphemic-derivative + shared morpheme entries
    morpheme_id = {}  # suffix -> shared morpheme entry id (one `-kk-`/`-áya-`/… entry, reused)
    section_edges = []  # (derived-form id -> parent id); an extension has TWO (base + morpheme)
    for r in forms:
        for parent_key in (r.get("Derivation_Parent_Keys") or "").split("|"):
            parent_id = resolve_graph_ref(parent_key)
            if parent_id and parent_id != r["ID"]:
                section_edges.append((r["ID"], parent_id))
    # contaminating-etymon head-word -> its id, for "X ⟨Y⟩" cross links
    oia_id_by_form = {
        nfc(p.get("Name", "")): p["ID"] for p in params if p.get("Language_ID") == "Indo-Aryan"
    }
    all_ids = {r["ID"] for r in forms}  # to keep promoted `<etymon>-<n>` ids collision-free

    language_clades = load_language_clades()
    loan_source = loan_sources(forms, language_clades, load_dialect_aliases())

    for pid_key, group in forms_by_param.items():
        pid = strip_marker(pid_key)
        parent = params_by_id.get(pid)
        cdial = parent is not None and parent["Language_ID"] == "Indo-Aryan" and pid not in merges

        # enumerate the numbered head-forms (same language as the etymon, not the self-reflex, not a
        # comma-alternate) in header order → form 2, 3, …. A promoted form is re-id'd `<etymon>-<n>`.
        promoted_id, ext_by_morph, variant_by_info = {}, {}, {}
        section_by_num = sections.setdefault(merges.get(pid, pid), {})
        spelled = section_forms.setdefault(merges.get(pid, pid), {})
        section_tag = {}  # suffix of a heading -> the tag of its entry and its words
        variant_tag = {}  # info -> the tag for its generated entry ('sound-variant' | 'replaced')
        if cdial:
            own_headings = headings.get(pid, {})
            reserved = {row["Section"] for row in own_headings.values() if row["Form"]}
            if pid_key == pid:  # the group of Turner's own words
                for row in own_headings.values():
                    if row["Form"]:
                        addresses.give(pid, row["Form"], row["Section"])

            def address_of(section):
                """The `<etymon>-<n>` of a form or a suffix (section_addresses.py)."""
                new_id = addresses.give(pid, section)
                if new_id in all_ids:
                    raise ValueError(f"{new_id} is a word as well as the section {section} of {pid}")
                all_ids.add(new_id)
                return new_id

            num = 2  # the number that Turner gives to the next form of the first line
            prev_or = False  # the previous head-form ended in "or" → the next is its alternate
            for r in group:
                if r["Language_ID"] != parent["Language_ID"] or r.get("Variant_Of"):
                    continue
                # italic head-forms (parse.py marks them "@variant") are alternate spellings of the
                # head, never numbered section forms — skip promotion; they fall through to the
                # same-language branch below and become variants of the etymon.
                if (r.get("Cognateset") or "").endswith("@variant"):
                    prev_or = False  # ``kṣī́batē or kṣīvati. 2. kṣībati``: the alternate was this one
                    continue
                # a head-form joined to the previous by "or" (e.g. "*dr̥kṣati or *drakṣati") is an
                # alternate of the SAME form-slot, not a new numbered form; skip it so CDIAL's own
                # form numbering — which the reflex sections index into via Cognateset info — is kept.
                alternate = prev_or
                prev_or = re.search(r"\bor$", (r.get("Description") or "").strip()) is not None
                if r["ID"] in self_reflex_ids or alternate:
                    continue
                promoted_id[r["ID"]] = section_by_num[num] = address_of(r["Form"])
                while f"{pid}-{num}" in reserved:  # headings.csv has the forms that the first line leaves out
                    num += 1
                num += 1
                spelled.setdefault(strip_accent(r["Form"]).strip("*-"), promoted_id[r["ID"]])

            # Promote derived-form sections with an explicit morpheme (extension "ext. -kk-",
            # causative "caus", or "Deriv. ... with -X-") to entries — one node per distinct suffix,
            # headword = base head-word + suffix. Generic "Deriv." groups stay on the base etymon.
            # The suffix morpheme is itself a shared entry (one "-kk-" reused everywhere), so each
            # derived entry has a COMPOUND etymology: base + morpheme (two derivation edges).
            _MLABEL = {
                "ext": "extension suffix", "caus": "causative suffix",
                "deriv-morph": "derivational suffix",
            }
            _MTAG = {
                "ext": "morpheme:extension", "caus": "morpheme:causative",
                "deriv-morph": "morpheme:derivative",
            }
            base_row = etyma_by_id.get(pid)
            base_form = base_row[2] if base_row else ""
            def promote(kind, suffix, tag, info, inferred=False):
                """Create the `<etymon>-<n>` derived entry for one suffix (idempotent per suffix)."""
                nonlocal n_ext, n_svar, n_ext_inferred_nodes
                if suffix in ext_by_morph:
                    return
                ext_by_morph[suffix] = new_id = address_of(suffix)
                given = section_headwords.get((pid, suffix))
                morpheme, note = (given["Morpheme"], given["Note"]) if given else (suffix, "")
                word = given["Headword"] if given else derived_headword(base_form, suffix, parent["Language_ID"])
                if not morpheme:
                    tag = "sound-variant"
                elif kind != "caus":
                    tag = "ext:" + morpheme.strip("-")
                section_tag[suffix] = tag
                # One shared morpheme node is reused for every occurrence of the suffix.
                mo_id = morpheme_id.get(morpheme)
                if morpheme and mo_id is None:
                    clean = re.sub(r"[\s().\-]+", "", morpheme) or f"m{len(morpheme_id)}"
                    mo_id = f"mo-{clean}"
                    while mo_id in all_ids:
                        mo_id += "x"
                    all_ids.add(mo_id)
                    morpheme_id[morpheme] = mo_id
                    ext_entry_rows.append([
                        mo_id, "Indo-Aryan", morpheme.strip(), _MLABEL[kind],
                        "", "", "", "", "", _MTAG[kind], "CDIAL", "", "", "", "", "", "",
                    ])
                morph_bare = strip_accent(morpheme).strip().strip("-")  # 'kk', 'ḍ', 'āpaya'
                # readable, linked etymology (data-entry links render like CDIAL cross-refs), e.g.
                # "kk-extension of ⟨kaṭu⟩" with both the morpheme and the base head clickable.
                base_link = f'<smallcaps><a data-entry="{pid}">{strip_accent(base_form)}</a></smallcaps>'
                mo_link = f'<a data-entry="{mo_id}">{morph_bare}</a>' if mo_id else ""
                etym = {
                    "ext": f"{mo_link}-extension of {base_link}",
                    "caus": f"{mo_link}-causative of {base_link}",
                    "deriv-morph": f"{mo_link}-derivative of {base_link}; CDIAL section: {info}",
                }[kind]
                if not morpheme:
                    etym = f"{note} of {base_link}"  # "with tt for t of ⟨ātāra⟩", as for the variants below
                elif note:
                    etym += f", {note}"
                entry_tags = f"derived {tag}" if kind == "deriv-morph" else tag
                if inferred:
                    entry_tags += " inferred"
                    etym += " (inferred from reflex shape; no CDIAL section)"
                    n_ext_inferred_nodes += 1
                ext_entry_rows.append([
                    new_id, parent["Language_ID"], word, base_row[3] if base_row else "",
                    "", "", "", "", "", entry_tags, "CDIAL", "", etym, "", "", "", "",
                ])
                section_edges.append((new_id, pid))     # derived from the base head
                if mo_id:
                    section_edges.append((new_id, mo_id))  # …and from the morpheme (ext/caus compound)
                    n_ext += 1
                else:
                    n_svar += 1

            # Promotion requests in id-stable order: explicit section headers, then "with -X-"
            # headers (shape-inferred extensions come last, after the sound-variant nodes below).
            requests = []
            for r in sorted(group, key=lambda r: ext_promotion_pass(
                (r.get("Cognateset") or "").split(":", 1)[1] if ":" in (r.get("Cognateset") or "") else ""
            )):  # stable sort: original order within each pass, "with -X-" headers last
                cg = r.get("Cognateset") or ""
                info = cg.split(":", 1)[1] if ":" in cg else ""
                kind, suffix, tag = section_kind(info)
                if kind and heading_text(info) not in own_headings:
                    requests.append((kind, suffix, tag, info, False))
            for kind, suffix, tag, info, inferred in requests:
                promote(kind, suffix, tag, info, inferred)

            # promote sound-variant sections ("with A in place of B", initial "With X-") — head-word
            # generated from the base — and "Replaced by ⟨Y⟩" sections (head-word = the named
            # replacement Y) to their own entries; the section's reflexes home to them below.
            blink = f'<smallcaps><a data-entry="{pid}">{strip_accent(base_form)}</a></smallcaps>'
            for r in group:
                cg = r.get("Cognateset") or ""
                info = cg.split(":", 1)[1] if ":" in cg else ""
                if info in variant_by_info or not info or heading_text(info) in own_headings:
                    continue
                v = sound_variant(info, strip_accent(base_form).lstrip("*"))
                rep = None if v else _ref_form(_REPLACED_BY.match(info))
                if not v and not rep:
                    continue
                variant_tag[info] = "sound-variant" if v else "replaced"
                if v:
                    word, label = v
                    tag, etym = "sound-variant", f"{label} of {blink}"
                else:
                    word = spelled_as_here(rep if rep.startswith("*") else "*" + rep)
                    tag, etym = "replaced", f"replaced {blink}"
                variant_by_info[info] = new_id = address_of(word)
                ext_entry_rows.append([
                    new_id, "Indo-Aryan", word, base_row[3] if base_row else "",
                    "", "", "", "", "", tag, "CDIAL", "", etym, "", "", "", "",
                ])
                section_edges.append((new_id, pid))
                if tag == "sound-variant":
                    n_svar += 1
                else:
                    n_replaced += 1

            # the headings that the first line of the entry does not settle; one group holds Turner's own words
            for heading, row in own_headings.items() if pid_key == pid else ():
                address, where = row["Section"], f"{os.path.basename(HEADINGS)}: {pid} {heading}"
                if address and (address in all_ids or address in params_by_id) == bool(row["Form"]):
                    raise ValueError(f"{where}: {address} {'stands for another form' if row['Form'] else 'does not exist'}")
                if isinstance(heading, str) and (pid, heading) not in as_printed:
                    raise ValueError(f"{where}: no words stand below this heading")
                section_by_num[heading] = address or pid
                if row["Form"]:
                    all_ids.add(address)
                    spelled.setdefault(strip_accent(row["Form"]).strip("*-"), address)
                    section_edges.append((address, pid))
                    n_section += 1
                    for tag in {"sound-variant", "replaced"} & set(row["Tags"].split()):
                        described[address] = tag
                    etymology = ""
                    if isinstance(heading, str):
                        etymology = f"CDIAL section: {as_printed[pid, heading]}"
                        if "replaced" in row["Tags"].split():
                            etymology = f"replaced {blink}; {etymology}"
                    reflex_rows.append([
                        address, parent["Language_ID"], row["Form"],
                        row["Gloss"] or (base_row[3] if base_row and isinstance(heading, str) else ""),
                        "", "", row["Printed"], "", row["Description"], row["Tags"],
                        "CDIAL" if row["Printed"] else f"CDIAL;{row['By']}", "", etymology, "", "", "", "",
                    ])

            # last, so every id above keeps its meaning: nodes for shape-inferred extensions
            for r in group:
                suffix = inferred_ext.get(r["ID"])
                if suffix:
                    promote("ext", suffix, "ext:" + suffix.strip("-"), "", True)

        # The headword of an addendum can be a form that stands inside the entry: 14327 upaviṣṭá under 2245 úpaviśati.
        added_to = None
        if pid in merges:
            here, there = (strip_accent(etyma_by_id[entry][2]).strip("*-") for entry in (pid, merges[pid]))
            added_to = spelled.get(here) if here != there else None
        last_num = 0  # form number of the heading above, 0 where it names none (1 is mostly the headword itself)
        for r in group:
            if r["ID"] in self_reflex_ids:
                continue
            # an addendum repeats the numbered form that it adds to (``*uccalyati. 2. uccālayati: Md. uhulan``)
            if pid in merges and r["Language_ID"] == "Indo-Aryan" and strip_accent(r["Form"]).strip("*-") in spelled:
                continue
            # Unetymologised manual-import form (blank Param_ID) → standalone "lone" node: kept in the
            # DB and searchable, empty Origin_ID, Relation="local" so it never enters the entries list.
            if not pid:
                source_variant = resolve_graph_ref(r.get("Variant_Of_Key", ""))
                source_donor = resolve_graph_ref(r.get("Borrowed_From_Key", ""))
                if source_donor:
                    local_origin, local_relation = source_donor, "borrowed"
                    local_variant, local_borrowed = "", source_donor
                    n_borrowed += 1
                elif source_variant:
                    local_origin, local_relation = source_variant, "variant"
                    local_variant, local_borrowed = source_variant, ""
                    n_variant += 1
                else:
                    local_origin, local_relation = "", "local"
                    legacy_variant = r.get("Variant_Of", "")
                    local_variant = legacy_variant if legacy_variant in graph_node_ids else ""
                    local_borrowed = ""
                    n_lone += 1
                reflex_rows.append([
                    r["ID"], r["Language_ID"], r["Form"], r["Gloss"], r["Native"], r["Phonemic"],
                    r["Original"], r["Cognateset"], r["Description"], r.get("Tags", ""), r["Source"],
                    local_origin, r.get("Etymology", ""), local_relation, "",
                    local_variant, local_borrowed,
                ])
                continue
            vof = (
                resolve_graph_ref(r.get("Variant_Of_Key", ""))
                or r.get("Variant_Of", "")
            )
            if vof not in graph_node_ids:
                vof = ""
            source_donor = resolve_graph_ref(r.get("Borrowed_From_Key", ""))
            origin = r["Parameter_ID"]
            marker = origin[:1] if origin[:1] in (">", "~") else ""
            borrowed_from = ""

            # a CDIAL numbered head-form → promote to an entry (id `<etymon>-<n>`) derived from the head
            if r["ID"] in promoted_id:
                new_id = promoted_id[r["ID"]]
                section_edges.append((new_id, pid))
                n_section += 1
                reflex_rows.append([
                    new_id, r["Language_ID"], r["Form"], r["Gloss"], r["Native"], r["Phonemic"],
                    r["Original"], "", r["Description"], r.get("Tags", ""), r["Source"],
                    "", r.get("Etymology", ""), "", "", "", "",
                ])
                continue

            cog = r["Cognateset"] or ""
            # a borrowed sub-reflex ("<subnum>:<lang> →") → child of the form it was borrowed from
            arrow_lang = lending_language(cog.partition(":")[2]) if "→" in cog else ""
            if source := loan_source.get(r["ID"]):
                # the head-word and its numbered forms have become entries
                borrowed_from = (
                    merges.get(pid, pid) if source in self_reflex_ids
                    else promoted_id.get(source, source)
                )

            # two kinds of variant: a comma-listed alternate of a main reflex (Variant_Of set by
            # make_cldf), or a same-language non-head-word form on a non-CDIAL etymon.
            if source_donor:
                relation = "borrowed"
                origin = source_donor
                borrowed_from = source_donor
                vof = ""
                n_borrowed += 1
            elif borrowed_from:
                # the reflex it was borrowed from becomes its parent (origin) — a proper node with
                # this form as a child — so ancestry recurses through it and it owns its borrowings.
                relation = "borrowed"
                vof = ""
                origin = borrowed_from
                n_borrowed += 1
            elif marker:
                origin = merges.get(pid, pid)
                relation = "borrowed"
                borrowed_from = origin
                vof = ""
                marker_tag = "semi-tatsama" if marker == "~" else "marked borrowing"
                tags = [tag for tag in (r.get("Tags", "") or "").split() if tag]
                if marker_tag not in tags:
                    tags.append(marker_tag)
                r["Tags"] = " ".join(tags)
                n_borrowed += 1
            elif arrow_lang:
                # a "X →" borrowing section whose exact source reflex wasn't matched — still a loan;
                # parent it on the etymon as a fallback and tag the language it was borrowed from.
                relation = "borrowed"
                origin = borrowed_from = merges.get(pid, pid)
                vof = ""
                tags = [tag for tag in (r.get("Tags", "") or "").split() if tag]
                if f"loan:{arrow_lang}" not in tags:
                    tags.append(f"loan:{arrow_lang}")
                r["Tags"] = " ".join(tags)
                n_borrowed += 1
            elif vof and vof not in self_reflex_ids:
                relation = "variant"
                n_variant += 1
            elif parent and r["Language_ID"] == parent["Language_ID"] and not cog.endswith("@variant"):
                relation = "variant"
                vof = ""
                n_variant += 1
            else:
                # italic head-forms (cog "@variant") fall through here: they attach as reflexes of
                # the head (their non-numeric info carries last_num=1, so they home to the etymon).
                relation = "reflex"
                vof = ""
                n_reflex += 1
                if cdial or pid in merges:  # re-home to its numbered head-form or derived node via the Cognateset info
                    info = cog.split(":", 1)[1].strip() if ":" in cog else ""
                    _k, sfx, _tag = section_kind(info)
                    raw_info = cog.split(":", 1)[1] if ":" in cog else ""
                    if (heading := heading_text(info)) in section_by_num:  # a text: the numbers are int
                        mk = origin[0] if origin and origin[0] in ">~" else ""
                        origin = mk + section_by_num[heading]
                        if section_by_num[heading] == merges.get(pid, pid):
                            last_num = 0  # it speaks of the whole entry, and so do the groups after it
                    elif sfx and sfx in ext_by_morph:
                        mk = origin[0] if origin and origin[0] in ">~" else ""
                        origin = mk + ext_by_morph[sfx]  # home to the promoted morpheme-bearing entry
                        rtags = [t for t in (r.get("Tags", "") or "").split() if t]
                        if section_tag[sfx] not in rtags:  # the extension morpheme as a searchable tag on the reflex
                            rtags.append(section_tag[sfx])
                        r["Tags"] = " ".join(rtags)
                    elif raw_info in variant_by_info:
                        mk = origin[0] if origin and origin[0] in ">~" else ""
                        origin = mk + variant_by_info[raw_info]  # generated sound-variant / replacement
                        vt = variant_tag.get(raw_info, "sound-variant")
                        rtags = [t for t in (r.get("Tags", "") or "").split() if t]
                        if vt not in rtags:
                            rtags.append(vt)
                        r["Tags"] = " ".join(rtags)
                    else:
                        last_num = form_number(info, last_num)
                        if last_num in section_by_num or last_num == 0 and added_to:
                            mk = origin[0] if origin and origin[0] in ">~" else ""
                            origin = mk + section_by_num.get(last_num, added_to)
                        elif last_num <= 1:
                            # shape-inferred extension of a base reflex (infer_extensions.py)
                            inf = inferred_ext.get(r["ID"])
                            if inf and inf in ext_by_morph:
                                mk = origin[0] if origin and origin[0] in ">~" else ""
                                origin = mk + ext_by_morph[inf]
                                rtags = [t for t in (r.get("Tags", "") or "").split() if t]
                                for t in (section_tag[inf], "inferred"):
                                    if t not in rtags:
                                        rtags.append(t)
                                r["Tags"] = " ".join(rtags)
                                n_ext_inferred += 1

            home = strip_marker(origin) if relation == "reflex" else ""
            if home in described and described[home] not in r["Tags"].split():
                r["Tags"] = f"{r['Tags']} {described[home]}".strip()

            # Preserve a generic derivative heading on every affected row, including rows whose
            # legacy Variant_Of encoding bypassed the ordinary reflex branch above.
            section_info = cog.split(":", 1)[1] if ":" in cog else ""
            if is_derivation_section(section_info) and not derivation_morpheme(section_info):
                detail = f"CDIAL section: {section_info}"
                etymology = r.get("Etymology", "") or ""
                if detail not in etymology:
                    r["Etymology"] = f"{etymology}; {detail}" if etymology else detail
                n_deriv_flat += 1

            # merged addendum → hang on the main entry
            if pid in merges and not borrowed_from and strip_marker(origin) == pid:
                mk = origin[0] if origin and origin[0] in ">~" else ""
                origin = mk + merges[pid]

            # "X ⟨Y⟩" contamination: these reflexes are crossed/blended with another etymon Y (a
            # secondary origin). Tag it (queryable) and, when Y resolves to an OIA etymon, add a
            # navigable "× ⟨Y⟩" note (the webapp turns data-entry into a link, as for Turner refs).
            cross = contamination(cog.split(":", 1)[1] if ":" in cog else "")
            if cross:
                tags = [t for t in (r.get("Tags", "") or "").split() if t]
                if "contaminated" not in tags:  # flag only; the crossing etymon is in the note below
                    tags.append("contaminated")
                r["Tags"] = " ".join(tags)
                cid = oia_id_by_form.get(cross)
                if cid:
                    note = f'× <smallcaps><a data-entry="{cid}">{cross}</a></smallcaps>'
                    desc = r.get("Description") or ""
                    if cid not in desc:
                        r["Description"] = (desc + " " if desc else "") + note
                n_crossed += 1

            # alternate etymology: "altern. < N" (another CDIAL sub-form of this entry) or
            # "altern./or/poss. < ⟨form⟩" (another etymon) — a second, competing derivation. The
            # primary origin stays in Origin_ID; the alternate is a real second parent in the
            # derivation graph, so getAncestryChain shows BOTH etyma (as it does for compounds).
            araw = cog.split(":", 1)[1] if ":" in cog else ""
            aplain = re.sub(r"<[^>]+>", "", araw)
            alt_id = None
            mN = re.match(r"(?i)^altern\.?\s*(?:&lt;|<)\s*(\d+)", aplain)
            if cdial and mN and int(mN.group(1)) in section_by_num:
                alt_id = section_by_num[int(mN.group(1))]  # CDIAL sub-form N of this entry
            elif re.match(r"(?i)^(altern|or|poss|perh)\b.*(?:&lt;|<)", aplain):
                alt_id = oia_id_by_form.get(_ref_form(_ETYM_REF.search(araw)))
            if alt_id and alt_id != strip_marker(origin):
                atags = [t for t in (r.get("Tags", "") or "").split() if t]
                if "alternate" not in atags:
                    atags.append("alternate")
                r["Tags"] = " ".join(atags)
                section_edges.append((r["ID"], alt_id))  # second parent in the derivation graph
                n_altern += 1

            # structured flags from the section header: etymological hedge (uncertain), reduplication,
            # and a grammatical POS label — added as searchable tags on the section's reflexes.
            flags = section_flags(cog.split(":", 1)[1] if ":" in cog else "")
            if flags:
                rtags = [t for t in (r.get("Tags", "") or "").split() if t]
                for fl in flags:
                    if fl not in rtags:
                        rtags.append(fl)
                r["Tags"] = " ".join(rtags)

            reflex_rows.append([
                r["ID"], r["Language_ID"], r["Form"], r["Gloss"], r["Native"], r["Phonemic"],
                r["Original"], r["Cognateset"], r["Description"], r.get("Tags", ""), r["Source"],
                origin, r.get("Etymology", ""), relation, "", vof, borrowed_from,
            ])

    # ---- links to a section that is gone follow its words ----------------------------
    gone = addresses.gone()
    for row in reflex_rows:
        for column in (11, 15, 16):  # the origin, the main form and the lender
            if (target := strip_marker(row[column])) in gone:
                row[column] = row[column].replace(target, gone[target])
    section_edges = [(child, gone.get(parent, parent)) for child, parent in section_edges]
    new_sections, lost_sections = addresses.write()

    # ---- fold each addendum's content up onto its main entry, then redirect it -------
    n_merged = 0
    for n, m in merges.items():
        nrow, mrow = etyma_by_id.get(n), etyma_by_id.get(m)
        if not nrow or not mrow:
            continue
        for i in (G, NA, PH, OR, TG):
            mrow[i] = mrow[i] or nrow[i]
        mrow[SR_] = ";".join(dict.fromkeys(x for x in f"{mrow[SR_]};{nrow[SR_]}".split(";") if x))
        # keep BOTH etymology snippets as separate blocks — the main entry's own header, then each
        # merged addendum's — joined by ADD_DELIM (the webapp renders one accented block each).
        # Previously the main's snippet was overwritten by the addendum's, silently dropping it for
        # the ~91 mains whose header lacked a "[Cf. …]" note.
        add_et = _ADD_PTR.sub("", nrow[ET] or "").strip()
        mrow[ET] = _ADD_PTR.sub("", mrow[ET] or "").strip()
        if add_et:
            mrow[ET] = mrow[ET] + ADD_DELIM + add_et if mrow[ET] else add_et
        nrow[RD] = m  # the addendum redirects to its main entry
        n_merged += 1

    n_curated_borrowings = apply_borrowings(etyma_rows, load_borrowings())
    # Nuristani words get their origins after durable IDs and curated links (nuristani_origins.py).
    burushaski_catalog = load_burushaski_catalog()
    burushaski_rows, burushaski_source_keys = apply_burushaski_catalog(
        etyma_rows + reflex_rows + ext_entry_rows,
        source_id_by_key,
        burushaski_catalog,
    )
    ext_entry_rows.extend(burushaski_rows)
    source_keys.extend(burushaski_source_keys)
    derived_entries, derived_words = burushaski_derivations(burushaski_catalog, source_id_by_key, section_edges)
    section_edges.extend(derived_entries)
    n_strand_oia_redirects, n_strand_oia_references = apply_strand_oia_redirects(
        etyma_rows, reflex_rows, load_strand_oia_redirects()
    )
    (
        burushaski_comparison_rows,
        burushaski_comparison_source_keys,
        burushaski_comparisons,
        burushaski_comparison_audit,
    ) = project_burushaski_comparisons(
        etyma_rows + reflex_rows + ext_entry_rows,
        language_clades,
        source_id_by_key,
        INDO_ARYAN_CLADES,
        source_entry_by_id,
        burushaski_catalog,
    )
    ext_entry_rows.extend(burushaski_comparison_rows)
    source_keys.extend(burushaski_comparison_source_keys)
    append_burushaski_comparisons(burushaski_comparisons)
    write_burushaski_comparison_audit(burushaski_comparison_audit)
    n_cross_family_borrowings = mark_cross_family_borrowings(
        etyma_rows + reflex_rows + ext_entry_rows, language_clades
    )

    # ---- derive the single typed edge table + serialize ------------------------------------
    # link_refs.py wrote cldf/derivation.csv; append the promoted numbered-form → head edges,
    # then classify everything into cldf/edges.csv (edges_build.py is the serialization
    # boundary of the edge model; classification + invariants live there). derivation.csv is a
    # build intermediate from this point on — consumed here and removed like parameters.csv.
    deriv_path = "cldf/derivation.csv"
    existing = []
    if os.path.exists(deriv_path):
        with open(deriv_path, encoding="utf-8") as f:
            existing = list(csv.reader(f))[1:]  # drop header
    seen = set(map(tuple, existing))
    added = [e for e in section_edges if e not in seen]
    combined_deriv = [tuple(e) for e in existing] + list(added)

    all_rows = etyma_rows + reflex_rows + ext_entry_rows
    edge_rows, edge_status, edge_stats = build_edges(
        all_rows, combined_deriv, formed=derived_words, link_sources=link_sources(forms)
    )
    write_edges(edge_rows)

    def serialize(row):
        # attested rows shed a stale Redirect (the v1/v2 DB builders already dropped it there)
        redirect = row[RD] if not row[13] else ""
        return row[:11] + [row[12], redirect, edge_status[row[0]]]

    with open("cldf/forms.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(UNIFIED_SERIALIZED)
        w.writerows(serialize(r) for r in all_rows)

    with open("cldf/form-source-keys.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Legacy_ID", "Source_Key"])
        w.writerows(source_keys)

    if "--legacy-cols" in sys.argv:
        # development cross-check: the pre-cutover 17-column format + the raw derivation list,
        # so tests/test_edges.py can diff every edge against the legacy encoding
        with open("cldf/forms-legacy.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(UNIFIED)
            w.writerows(all_rows)
        with open(deriv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Child_ID", "Parent_ID"])
            w.writerows(combined_deriv)
    else:
        try:
            os.remove(deriv_path)
        except FileNotFoundError:
            pass

    print(
        f"cldf/edges.csv: {len(edge_rows)} typed edges "
        f"({edge_stats.get('component_groups', 0)} compounds, "
        f"{edge_stats.get('alt_edges', 0)} alternate hypotheses, "
        f"{edge_stats.get('alt_reviewable', 0)} flagged for review)",
        file=sys.stderr,
    )

    # Another watcher may already have removed the split-stage table after the
    # unified file is atomically written; final cleanup is intentionally idempotent.
    try:
        os.remove("cldf/parameters.csv")
    except FileNotFoundError:
        pass
    print(
        f"unified cldf/forms.csv: {len(etyma_rows)} etyma "
        f"({len(folded)} folded self-reflexes, {n_merged} merged addenda) + {n_reflex} reflexes "
        f"+ {n_variant} variants + {n_section} promoted section-forms + {n_ext} morpheme-bearing "
        f"derived entries ({n_ext_inferred_nodes} shape-inferred, homing {n_ext_inferred} reflexes) "
        f"+ {n_deriv_flat} generic-derived reflexes + {n_svar} generated sound-variants "
        f"+ {n_replaced} replacement entries "
        f"({len(new_sections)} sections are new, {len(lost_sections)} lead to another entry now) "
        f"+ {n_altern} alternate-etymology links + {n_borrowed} borrowed "
        f"+ {n_crossed} contamination-tagged + {n_lone} lone nodes; "
        f"applied {n_curated_borrowings} curated cross-dictionary borrowings; "
        f"built {len(burushaski_rows)} Proto-Burushaski entries from "
        f"{sum(len(row['Evidence_Keys'].split('|')) for row in burushaski_catalog)} dialect attestations; "
        f"projected {len(burushaski_comparison_audit)} Burushaski attestations into "
        f"{len(burushaski_comparison_rows)} Proto-Burushaski/CDIAL sets with "
        f"{len(burushaski_comparisons)} source-attributed comparisons; "
        f"merged {n_strand_oia_redirects} duplicate Strand OIA heads and redirected "
        f"{n_strand_oia_references} references; "
        f"marked {n_cross_family_borrowings} inferred cross-family borrowings; "
        f"removed parameters.csv",
        file=sys.stderr,
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--borrowings-only"]:
        apply_borrowings_to_unified()
    else:
        main()
