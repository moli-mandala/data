"""Parse the DDSA CDIAL pages (cached in ``cdial.pickle``) into ``cdial.csv``.

    uv run python parse.py                 # full run; outputs are replaced atomically on success
    uv run python parse.py --entry 10132   # parse the named entries only and print their rows
"""

import argparse
import pickle
import os
import sys
import tempfile
import urllib.request
import re
import json
import copy
import csv
import unicodedata
from bs4 import BeautifulSoup
from collections import defaultdict
from enum import Enum
from itertools import accumulate, chain, groupby
from tqdm import tqdm

from abbrevs import abbrevs, spellings
import mentions
from corrections import corrected, corrections, of_headwords
from loan_lists import MARKS, _pairs, marked_list, restore, take_lists
from meanings import Ditto, closest, fits, from_group, inherited, is_verbal_gloss, labels, scopes, with_label
from references import entry_source_field, source_field
from shortened import written_out

TOTAL_PAGES = 836

_cli = argparse.ArgumentParser(description=__doc__.split("\n")[0])
_cli.add_argument("--entry", nargs="+", metavar="NUMBER", help="parse only these CDIAL entry numbers and print their rows as CSV")
ARGS = _cli.parse_args()
ONLY = set(ARGS.entry or [])

# this is such a big brain regex
lang_alternation = "|".join(sorted(list(abbrevs.keys()), key=lambda x: -len(x)))
langs = r'([OM]?(' + lang_alternation + r'))\.'
langs = unicodedata.normalize('NFC', langs)
# A language abbreviation directly followed by another capital initial ("H. W. Bailey") is an
# author citation, not a reflex. Consecutive *known* one-letter language codes ("S. L. P."),
# however, are a normal CDIAL shorthand and must remain available to the language stack.
next_language = r'[OM]?(?:' + lang_alternation + r')\.'
author_guard = r'(?! ?(?!(?:' + next_language + r'))[A-Z]\.)'
# ``← H.`` and ``&lt; MIA.`` name where a word comes from, not the language of the next words
label = r'(?<!\w)(?<!← )(?<!→ )(?<!&lt; )' + langs + author_guard
regex = re.compile(label + r'(([^\(\)\[\]]*?(\[.*?\]|\(.*?\)))*?[^\(\)\[\]]*?)(?=([^\(]?' + label + r'|</div>|$))')
# Borrower lists begin with an arrow by definition, so their dedicated recursive parse permits a
# language code after the marker while ordinary parsing treats arrow-following codes as donors.
label_borrowed = r'(?<!\w)' + langs + author_guard
regex_borrowed = re.compile(label_borrowed + r'(([^\(\)\[\]]*?(\[.*?\]|\(.*?\)))*?[^\(\)\[\]]*?)(?=([^\(]?' + label_borrowed + r'|</div>|$))')
oia = r'((Indo-Aryan))\.'
regex_head = re.compile(r'(?<!\w)' + oia + r'(([^\(\)\[\]]*?(\[.*?\]|\(.*?\)))*?[^\(\)\[\]]*?)(?=([^\(]?(?<!\w)' + oia + r'|</div>|$))')
# The quoted definition may itself contain parentheses (e.g. 'walnut (or pistacio nut ?)'); match
# any content up to the next definition-closing quote — one NOT followed by "s" (a possessive) —
# rather than forbidding parens, which used to mis-pair quotes onto the inter-gloss source citations.
formatter = re.compile(r'(<i>(.*?)</i>|\'(.*?)\'(?=[^s]|$))(([^\(\)\[\]]*?(\[.*?\]|\(.*?\)))*?[^\(\)\[\]]*?)(?=$|<i>(.*?)</i>|\'(.*?)\'|\.)')
# In the head, a form is bold (<b>headword / numbered section form) OR italic (<i>alternate spelling
# of the preceding bold form). Match either as a form (char class keeps the capture groups stable);
# the parse loop tags italic head-forms so they become variants and are never promoted to sections.
formatter_head = re.compile(r'(<[bi]>(.*?)</[bi]>|\'(.*?)\'(?=[^s]|$))(([^\(\)\[\]]*?(\[.*?\]|\(.*?\)))*?[^\(\)\[\]]*?)(?=$|<[bi]>(.*?)</[bi]>|\'(.*?)\'|\.)')

# CDIAL cites Dravidian forms as comparison/donor evidence.  They belong in the article-level
# cross-family comparison table built by data/cross_family.py, never in the ordinary reflex table.
# ``Go`` (Gondi) lacks the parenthetical family label in abbrevs.py but is Dravidian too.
DRAVIDIAN_COMPARISON_LANGS = {
    "Brah", "Drav", "Ga", "Go", "Kan", "Kol", "Kur", "Mal", "Nk", "Prj", "Tam", "Tel", "Tu",
}
WEST_PAHARI = {"J"} | {code for code, name in abbrevs.items() if "West Pah" in name}

_QUOTE_SENTINEL = "\ue000"
_INNER_DASH_SENTINEL = "\ue001"
_HEADING_COLON = "\ue003"  # ``2. *tuḍa-: Si. tola``: before the ``<br/>`` that stands for the colon of a heading


# An apostrophe is no quotation mark: ``'potter's wheel'``, ``'h.'s brother'``, ``'wasps' nest'``
_APOSTROPHE = re.compile(
    r"(?<=[^\W\d_])'(?=[^\W\d_])|(?<=\w\.)'(?=s\b)|(?<=[\d\u0300-\u036f])'(?=s\b)"
    r"|(?<=s)'(?= [a-z][^'<]*[^\s(']'(?![a-z]))"
)


# ``M. ohaḷ m. 'oozing, streamlet'; — oḷ, oḷī f. 'gutter'``: the words of a group without a label belong
# to the language before the dash
_UNLABELLED = re.compile(r"\s*(?:<i>(?!\*)[^<]*</i>-?,?\s*(?:[mfn]\.\s*)?)+(?:\([^()]*\)\s*)?'")

_STARRED_FORM = re.compile(r"<i>\*[^<]*</i>-?(?:\s*'[^']*'(?=[^s]|$))?")


def _protect_note_markup(text):
    """Hide note-only italics and quotes from the form/gloss tokenizer."""
    return (text.replace("<i>", "<note-i>")
                .replace("</i>", "</note-i>")
                .replace("'", _QUOTE_SENTINEL))


def _restore_note_markup(text):
    return mentions.shown(text)


def protect_explanatory_markup(span):
    """Distinguish cited forms/glosses in prose from the reflexes being parsed."""
    # Explicit prose cues introduce a cited comparison/base form rather than another reflex.
    cue = re.search(
        r"(?:\bdoubtful\b|\bbut\s+<i>|\bposs\.?\s+have\b|\bhave\s+prob\b|\b(?:pret|past tense|pres)\.?\s+(?:tense\s+)?of\b)",
        span,
        re.IGNORECASE,
    )
    if cue:
        span = span[:cue.start()] + _protect_note_markup(span[cue.start():])

    # After a gloss, an etymological relation begins explanatory prose. Demote later markup while
    # retaining the prose in Notes (e.g. "ḍippaï 'rots' < *dīpyatē ... cf. dāpayati 'causes ...'").
    for marker in ("&lt;", "&gt;", "←"):
        start = span.find(marker)
        # Relations inside a parenthetical note are already protected above; do not let one hide
        # the real forms which follow the closing parenthesis.
        inside_parentheses = start >= 0 and span[:start].count("(") > span[:start].count(")")
        if start >= 0 and not inside_parentheses and "'" in span[:start]:
            span = span[:start] + _protect_note_markup(span[start:])
            break
    return span


def protect_parenthetical_group_separators(text):
    """Prevent a ``? —`` (etc.) inside a note from splitting the reflex paragraph."""
    brackets = _pairs(text)
    return re.sub(
        "(?<=[;.,:?] )—",
        lambda dash: _INNER_DASH_SENTINEL if any(a < dash.start() < b for a, b in brackets) else "—",
        text,
    )


_MORPHOLOGICAL_BOUNDARY = re.compile(
    r"(?:pass|caus|intr|trans|refl|denom|pres|pret|aor|fut|perf|pp|part|ger|inf|imper|subj|opt)",
    re.IGNORECASE,
)


# A grammatical label printed before a form (``pl. dōnye̯``, ``imper. bēza``, ``obl. hamā``,
# ``3 sg. pres. dātē``) describes that form, but the tokenizer stores it with the preceding
# form's trailing text. It is detached when it closes a comma/semicolon-separated run.
_FORWARD_LABEL = re.compile(
    r"^(?P<own>.*?[,;])\s*(?P<label>(?:(?:[123]\s*)?(?:pl|sg|du|imper|imp|pp|ptc|pres|pret|aor|fut|perf"
    r"|inf|abs|ger|obl|dir|nom|acc|gen|dat|abl|inst|instr|loc|voc|caus|pass|intr|trans|refl|denom"
    r"|subj|opt|adj|adv|sb|vb|f|m|n|dial|emph|phonet|poet)\.?\s*)+)$",
    re.DOTALL,
)


def detach_forward_label(trailing):
    """Split ``', pl.'`` into the previous form's own note and a label for the next form."""
    match = _FORWARD_LABEL.match(trailing or "")
    if not match:
        return trailing, ""
    return match.group("own"), match.group("label").strip(" .")


# the text that a spelling of the headword is taken from: ``áśvā- f. RV.``, ``aśvaka- m. lex.``
_ATTESTED = re.compile(r"\b(?:lex|gramm|[A-ZĀŚṢR̥][^\W\d_])")

# a heading with a meaning of its own: ``kr̥tá-¹ 'done' RV., °aka- 'made, artificial' MBh.:``
_HEADING_GLOSS = re.compile(r"(?:<i>[^<]*</i>[-¹²³⁴⁵]*,?\s*)+(?:[mfn]\.\s*)?'([^']+)'(?!s)")

# ``gráhaṇa- n. 'seizing' ŚBr. 2. 'putting on (clothes)' MBh.``: a number can stand before a meaning alone
_BARE_NUMBER = re.compile(r"(?<![\w.])[2-9]\.\s+(?=(?:[mfn]\.\s*)*')")

# ``2``, ``2. *mōṭṭa-²`` and ``Addenda: śalmalí-. 1``: the number of the headword's form in a heading
_FORM_NUMBER = re.compile(r"\W*(?:Addenda\b.*?(?<!\S))?(\d{1,2})(?![\w-])")

# ``*kakkhāṭa- lex. 3. *kaṅkaṭa-²``: the number of the next form, and one of a homonym that stands inside the bold type
_NEXT_NUMBER = re.compile(r"(?:^|[\s:;,]+|(?<=[.)]))\d{1,2}\.?$")
_HOMONYM = re.compile(r"-?([¹²³⁴⁵⁶⁷⁸⁹])[\s.,;:-]*$")

# ``Bi. ṭū̃ṛ 'beard of wheat'. 8. *ṭuṇṭa-¹: A. ṭũṭli`` and ``Addenda: gupháti. 2. gumpháti: Pk.``: the heading
# of the words that follow stands at the end of another paragraph. It may name a second form
# (``3. *laṭyatē or *lāṭyatē``, ``3. *dvaiyardha- X 4. *duvardha-``).
_ENDS_IN_HEADING = re.compile(
    r"(?<![\w.])(\d{1,2})\.?\s+(?:[^\W\d]+\.\s+)?†?\s*<b>[^<]*</b>"
    rf"(?:\s+(?:or|X \d+\.)\s+†?\s*<b>[^<]*</b>)?{_HEADING_COLON}$"
)

_INDEPENDENT_GROUP = re.compile(
    r"^(?:caus|pass|intr|trans|denom|deriv|cf|x\b|→|.*→)", re.IGNORECASE
)


def section_meaning(info, lemmas, first_group=False, paragraph=None):
    """The lemma meaning a group of reflexes inherits, or "" for semantically independent groups.

    ``lemmas`` holds the forms (language, form, label, meaning) of each numbered headword. Those of the
    headword that the group continues are returned too, and whether it is a side group, whose words can
    have a meaning of their own. ``paragraph`` is what this function returned for the first group of the
    same paragraph: ``ext. with -lla-:`` behind ``kr̥tá-¹ 'done':`` still means 'done'.
    """
    label = re.sub(r"<[^>]+>", "", info or "").strip(" .:")
    if _INDEPENDENT_GROUP.match(label):
        return "", (), False
    everything = [form for lemma in lemmas for form in lemma]
    head_definition = next((meaning for *_, meaning in everything if meaning), "")
    numbered = re.match(r"(\d+)\b", label)
    if numbered:
        index = int(numbered.group(1)) - 1
        lemma = lemmas[index] if index < len(lemmas) else ()
        return next((meaning for *_, meaning in lemma if meaning), head_definition), lemma or everything, False
    unnamed = bool(re.fullmatch(r"(?:MIA\.\s*\S+)?", label))
    if own := not first_group and not unnamed and _HEADING_GLOSS.match(info):
        return own[1], (), False
    if paragraph:
        return *paragraph[:2], not unnamed
    if first_group or unnamed:
        return head_definition, lemmas[0] if lemmas else (), False
    # Extension, alternation and phonological sub-groups (``ext. -kk-:``, ``With early
    # nasalization:``, ``hypersanskritism with kr-:``) are ordinary reflexes
    return head_definition, everything, True


# what can stand between two labels that share a word: ``WPah. (Joshi)``, ``WPah. l. rudh.``
_SHARED_LABEL = re.compile(r"(?:\([^()]*\)|and|or|&amp;|l|mid|[\s.,])*")

_GENDER_NOTE = re.compile(r"^(?:m|f|n|mn|fn|mf|m\.n|m\.f|f\.n)\.?$")


def is_verbal_lemma(form):
    """OIA verbal lemmas are cited as finite 3 sg. (``mināti``, ``ōvahati``, ``bandháyati``)."""
    plain = unicodedata.normalize("NFD", form or "")
    plain = "".join(ch for ch in plain if not unicodedata.combining(ch)).rstrip("-")
    return bool(re.search(r"(?:a|e|o|ya)te?$|ti$", plain)) and not plain.endswith(("ti-", "ati-"))


# ``kampa- in paṭhavikampa-``: the word stands only in the compound or phrase that follows
_CITED_FROM = re.compile(r"(?:^|[\s;,(])in$")

_VOWEL = re.compile(r"[aeiouəɔεʌɪʊɛœᵃᵉⁱᵒᵘʸᵊ]")
# marks that carry syllabicity in the source transcriptions (r̥, l̥, s̊; the raised ü of Kashmiri tᷴjᷴ)
_SYLLABIC_MARKS = {
    "\u0325", "\u0304", "\u0306", "\u030a", "\u0303", "\u0301", "\u0302", "\u0308", "\u1df4",
}

# Languages whose sources write the vowel ʊ, which the digital text types ``v``: Dumaki svt 'seven'
# is sʊt on page 760, and Kotgarhi khv́ṇḍh has an accent on it.
_SHORT_U_LANGUAGES = {
    "Ash", "Kho", "Tir", "Phal", "Sh", "jij", "Ḍ", "khet", "bhal", "rudh", "l.rudh", "kṭg", "kc", "WPah.poet",
}


def with_short_u(form):
    """``form`` with ʊ for each v that is a vowel: under an accent, or with no vowel beside it."""
    letters = unicodedata.normalize("NFD", form)
    bases = [at for at, letter in enumerate(letters) if not unicodedata.combining(letter)] + [len(letters)]
    vowel = {at: bool(_VOWEL.match(letters, at)) for at in bases[:-1]}
    spelled = []
    for before, at, after in zip([None, *bases], bases, bases[1:]):
        accented = after > at + 1
        alone = not vowel.get(before) and not vowel.get(after) and not re.match(r"vr(?!\u0323)", letters)
        spelled.append("ʊ" + letters[at + 1:after] if letters[at] == "v" and (accented or alone) else letters[at:after])
    return unicodedata.normalize("NFC", "".join(spelled))


def is_sound_fragment(form):
    """A bare consonant run such as ``-kk-``, ``ṇḍ`` or ``ch``: a sound-change label, not a word."""
    core = form.strip("-°*. ")
    if not core or "-" in core or not re.search(r"[a-zA-Z]", core):
        return False
    decomposed = unicodedata.normalize("NFD", core.lower())
    if any(ch in _SYLLABIC_MARKS for ch in decomposed):
        return False
    base = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    if len(base) >= 3 and "y" in base:
        return False  # ``ryč``, ``βyk``: y is vocalic; a bare ``y``/``yy`` is still a fragment
    return len(base) <= 4 and not _VOWEL.search(base)


def is_morphological_boundary_note(note):
    """Whether bare text between two forms changes their grammatical derivation."""
    plain = re.sub(r"<[^>]+>", "", note or "").strip(" ,;:.")
    return bool(_MORPHOLOGICAL_BOUNDARY.fullmatch(plain))


def is_valency_note(note):
    """``caus.``, ``pass.``, ``intr.``, ``trans.`` or ``denom.``: the form means something else than its base."""
    return bool(re.fullmatch(r"(?:pass|caus|intr|trans|refl|denom)\.?", note.split(";", 1)[0].strip(), re.IGNORECASE))


def propagate_single_printed_definition(words, forms, reserved):
    """Scope following definitions backward over comma-listed forms in their run.

    CDIAL commonly prints ``<i>x</i>, <i>y</i> 'definition'``. The final quote scopes over both
    forms, not just the immediately preceding italic token. With multiple definitions, each quote
    scopes backward only to the previous quote (``x, y 'A', z 'B'`` gives x/y A and z B).

    ``forms`` are the words as (language, form written out, label). In ``ā̃ulā, āmlā m., āmlī f. 'small
    do.'`` the quote belongs to the feminine only: the positions of the words before such a form that are
    left without a meaning are returned. In ``kampa- in paṭhavikampa- 'earthquake'`` it belongs to the
    compound only. ``reserved`` meanings belong to the words at their positions.
    """
    bounds = [0]
    set_apart = set()
    for index, word in enumerate(words):
        if word[1] in ditto.compared:
            first = index
            while first > bounds[-1] and not words[first - 1][1] and forms[first - 1][2] == forms[index][2]:
                first -= 1
            if first > bounds[-1] and not any(other[1] for other in words[bounds[-1]:first]):
                set_apart.update(range(bounds[-1], first))
                bounds.append(first)
        # ``pass.`` in ``ōvahati, pass. ōvuyhati 'is carried down'`` is detached onto
        # ōvuyhati (word[4]), so it opens a new segment at that word. A run's own trailing
        # label (``helā, hilā intr. 'to lean'``) is not a boundary.
        if index > bounds[-1] and is_morphological_boundary_note(word[4]):
            bounds.append(index)
        if forms[index][0] != "Indo-Aryan" and not word[1] and _CITED_FROM.search(word[2]):
            bounds.append(index + 1)

    for start, end in zip(bounds, [*bounds[1:], len(words)]):
        printed = [(index, words[index][1]) for index in range(start, end) if words[index][1]]
        for index in range(start, end):
            possible = [source for source in printed if index in reserved.get(source[1], (index,))]
            following = [source for source in possible if source[0] > index]
            if not following and len({meaning for _, meaning in possible}) == 1:
                following = possible[-1:]
            if following and not words[index][1]:
                source, meaning = following[0]
                lang, form, label = forms[index]
                # before the quote only a label can exclude a word: ``gṓrū, gōrwī 'cow'``
                if fits((lang, form if index > source else "", label), (*forms[source], meaning)):
                    words[index][1] = meaning
    return {index for index in set_apart if not words[index][1]}


def apply_scopes(words, number, lang):
    """Give the meanings that meaning-scopes.csv lists to the words that have them, and to no others.

    Returns {position of a word: its meaning} for the meanings that no other language shares, which are
    taken out of ``words``, and {meaning: the positions of its words} for the rest.
    """
    special, reserved = {}, {}
    for scope in meaning_scopes.get((number.strip(), lang), ()):
        printed = [word[1] for word in words if word[1].startswith(scope.meaning) and scope.covers(word[0])]
        if not printed:
            continue
        scopes_used.add((number.strip(), lang, scope))
        meaning = printed[0]
        covered = {index for index, word in enumerate(words) if word[1] in ("", meaning) and scope.covers(word[0])}
        for index in covered:
            words[index][1] = meaning if scope.passed_on else ""
        if scope.passed_on:
            reserved[meaning] = covered
        else:
            special.update(dict.fromkeys(covered, meaning))
    return special, reserved


def terminal_separator(span):
    """Return the top-level punctuation joining this language span to the next one."""
    plain = re.sub(r"<[^>]+>", "", _restore_note_markup(span)).rstrip()
    return plain[-1] if plain and plain[-1] in ",;." else ""


def blocks_shared_definition(span, forms):
    """Whether leading morphology marks this form as a new semantic/derivational run."""
    prefix = re.sub(r"<[^>]+>", "", span[:forms[0].start()]) if forms else ""
    return bool(re.search(r"\b(?:caus|intr|trans|pass|refl)\.?\b", prefix, re.IGNORECASE))


def blocks_head_definition_propagation(span):
    """Numbered or explicitly derived OIA heads are separate dictionary senses."""
    plain = re.sub(r"<[^>]+>", "", _restore_note_markup(span))
    return bool(
        re.search(r"\b\d+\.\s", plain)
        or re.search(r"\b(?:caus|intr|trans|pass|refl|denom)\.?\b", plain, re.IGNORECASE)
    )

rows = []
params = []
corrupt_forms = []
done = set()

# response caching logic
soups = []
cached = False
if os.path.exists('cdial.pickle'):
    with open('cdial.pickle', 'rb') as fin:
        soups = pickle.load(fin)
    cached = True

def parse(
    subentry,
    subentry_num,
    subnum,
    number,
    info,
    carried="",
    allow_arrow_language=False,
    lemmas=(),
    head_verbal=False,
    reference="",
    earlier="",
    paragraph=None,
    named=(),
):
    langs = []
    temp_rows, row_labels = [], []
    neighbours = []  # the words with a meaning that a comma joins to the next language
    earlier_neighbours = []  # those that stand before a language with its own meaning
    head_definition_overridden = False
    valency_blocked_rows = set()  # rows in a ``caus./pass./intr./trans.`` run
    unshared_rows = set()  # rows with a meaning that meaning-scopes.csv keeps to one language
    carried_note = ""  # a reconstruction heading (``MIA. *ādariśa-:``) awaiting the form it introduces
    # rows of preceding unglossed spans that ended in a comma: ``S. āṇaṇu, L. āṇaṇ, P. ānnā
    # 'to bring'`` glosses the whole comma-run, across language labels. One list for every printed word.
    pending_run = []

    # find lemmas in current subgroup
    subentry = _APOSTROPHE.sub(_QUOTE_SENTINEL, subentry)
    matches = []
    if subentry_num == 0:
        matches = list(regex_head.finditer(mentions.hide_brackets(subentry)))
    else:
        subentry = mentions.hide(subentry, earlier)
        matcher = regex_borrowed if allow_arrow_language else regex
        matches = list(matcher.finditer(subentry))

    if len(matches) != 0:
        subnum += 1
        info = re.sub(r'\s*' + MARKS.pattern, '', subentry[:matches[0].span()[0]]).strip()
        info = _restore_note_markup(info).strip(':.;')
        # CDIAL addenda split a numbered sub-heading (`4. *kṣāṇayati:`) off with a <br>, leaving the
        # reflex paragraph label-less — fall back to the form number carried from that sub-heading.
        if not info and carried:
            info = carried
        carried = ""
    else:
        # a bare numbered sub-heading with no reflexes → remember its number for the next paragraph
        plain = re.sub(r"<[^>]+>", "", subentry).strip()
        mm = re.match(r"(\d+)\s*[.:]", plain)
        if mm:
            carried = mm.group(1)

    for i in range(len(matches)):

        # grab lang and rest of span
        lang = matches[i].group(1)
        span = matches[i].group(3)

        # In the head paragraph the head-forms (headword, numbered forms, italic alternate spellings)
        # all precede the etymological note ("[…]") and the loan note (" — …"). Italic forms inside
        # those (reconstructed donors, examples, cross-references) are NOT OIA variants, so cut the
        # span there before extracting head-forms.
        if subentry_num == 0 and lang == 'Indo-Aryan':
            span = re.split(r'\[|—', span, 1)[0]

        # formatting
        span = span.replace('ˊ', '́')
        span = span.replace(' -- ', '–')
        span = span.replace('--', '–')
        span = protect_explanatory_markup(span)
        # A starred (reconstructed) form in a reflex paragraph belongs to Turner's etymological
        # prose — ``K. wanun 'to become wet' < MIA. *uvaṇṇa-``, ``MIA. *ukkhuḍa-: Pk. ukkhuḍaï`` —
        # not to the reflex list. Keep it, with its own gloss, as note text so it stays attached
        # to the form it explains; the head paragraph's starred lemmata are the etyma themselves.
        if subentry_num != 0:
            span = _STARRED_FORM.sub(lambda m: _protect_note_markup(m.group(0)), span)
        
        # forms are the actual words (italicised)
        forms = []
        if lang == 'Indo-Aryan':
            forms = list(formatter_head.finditer(span))
        else:
            forms = list(formatter.finditer(span))
        
        if lang == 'mald':
            lang = 'Md'
        # A lowercase code is a dialect qualifier for the immediately preceding parent language,
        # not an additional language sharing the form (Gy. eur. gr., L.awāṇ., Paš.pach., WPah.kṭg.).
        # Dialects that stand side by side share it (Aś. shah. man., WPah. bhad. bhal.).
        if lang[0].islower() and langs and (
            langs[-1][0].isupper() or langs[-1] == "eur" and "European" in abbrevs[lang]
        ):
            langs.pop()

        # langs is a stack of langs, if there are no forms
        # we just add to the stack and continue (means later
        # lang has relevant data)
        if lang not in mentions.FAMILIES:
            langs.append(lang)
        if len(forms) == 0:
            plain = _restore_note_markup(re.sub(r"<[^>]+>", "", span)).strip(" ;,.")
            if "*" in plain:
                # the label belongs to the reconstruction, not to the forms that follow it
                carried_note = f"{lang}. {plain.strip(':')}" if lang != "Indo-Aryan" else plain
            # ``S. L. P. x``: languages that share a word stand side by side. Anything else after a
            # label is an explanation (``Dard. forms …``, ``J. Bloch BSL 51``) and shares nothing.
            if "*" in plain or not _SHARED_LABEL.fullmatch(plain):
                langs = []
            continue

        # extract definitions
        # TODO: get morphological labels, notes
        cur = None
        defs = []
        words = []
        attested = set()  # positions of the headword's spellings that are quoted from a text of their own

        forward_label = ""

        def append_to_words(cur, defs):
            if cur:
                for each in cur[0].split(','):
                    definition = '; '.join([d[0] for d in defs]) if defs != [] else ''
                    def_notes = [d[1].strip(' -,;.') for d in defs]
                    notes = '; '.join([n for n in def_notes if n]) if defs != [] else ''
                    own = cur[1].strip(' -,;.')
                    notes = own + ('; ' if (own and notes) else '') + notes
                    words.append([each.strip(), definition, notes, cur[2], cur[3]])

        for previous, form in zip([None, *forms], forms):
            if form.group(0).startswith('<i>') or form.group(0).startswith('<b>'):
                # a label closing the text before (``, pl.``, ``m., pl.``) belongs to this form
                if previous:
                    last = defs[-1] if defs else cur
                    last[1], forward_label = detach_forward_label(last[1])
                    between = _restore_note_markup(span[previous.start(4):form.start()])
                    forward_label = forward_label or detach_forward_label(between)[1]
                first = len(words)
                append_to_words(cur, defs)
                if previous and _ATTESTED.search(re.sub(r"<[^>]+>|\([^()]*\)", "", between)):
                    attested.update(range(first, len(words)))
                defs = []
                ditto.next_word()
                # an italic form in the head paragraph is an alternate spelling of the preceding bold
                # form → a variant, never a numbered section header (see cognateset marker below)
                is_variant = form.group(0).startswith('<i>') and lang == 'Indo-Aryan'
                trailing = _restore_note_markup(form.group(4)).strip(' -')
                if carried_note:
                    trailing = carried_note + ('; ' if trailing.strip(' -,;.') else '') + trailing
                    carried_note = ""
                if forward_label:
                    trailing = f"{forward_label}; {trailing.lstrip(' ,')}"
                cur = [_restore_note_markup(form.group(2)), trailing, is_variant, forward_label]
            else:
                defs.append([
                    ditto.write_out(_restore_note_markup(form.group(3)).strip()),
                    _restore_note_markup(form.group(4)).strip(' -'),
                ])
        append_to_words(cur, defs)

        # A definition printed once scopes over all comma-listed forms in this language span.
        # If the preceding language span ended in a comma, it also scopes forward across language
        # labels until a stronger boundary. Morphological labels start a new run and block carryover.
        spelled = list(accumulate((word[0] for word in words), lambda before, form: written_out(form, before)))
        word_labels = labels(lang, [(form, *word[1:3]) for form, word in zip(spelled, words)])
        # ``caus. uchiṭyāunu, ucheṭnu``: a label before a word holds until the next one
        derived, held = [], False
        for word, label in zip(words, word_labels):
            held = is_valency_note(word[4]) or held and not label
            derived.append(held or is_valency_note(word[2]))
        word_forms = [(lang, *form) for form in zip(spelled, word_labels)]
        special, reserved = apply_scopes(words, number, lang)
        printed_definitions = list(dict.fromkeys(word[1] for word in words if word[1]))
        # ``L. āṇaṇ, P. ānnā 'to bring'``: a lone glossed form closing a short comma-run.
        closes_run = len(words) == 1 and bool(words[0][1])
        if printed_definitions:
            head_definition_overridden = True
        numbered_heads = lang == "Indo-Aryan" and blocks_head_definition_propagation(span)
        if lang == "Indo-Aryan" and not numbered_heads:
            # ``áśva- m. 'horse' RV., áśvā- f. RV., aśvaká- 'small horse'``: what has a text of its own is complete
            for index in sorted(attested):
                if not words[index][1]:
                    before = [(*form, word[1]) for form, word in zip(word_forms[:index], words) if word[1]]
                    words[index][1] = closest(word_forms[index], before, ditto.compared) or ""
        set_apart = set() if numbered_heads else propagate_single_printed_definition(words, word_forms, reserved)
        shared_definition_blocked = blocks_shared_definition(span, forms)
        if printed_definitions and not shared_definition_blocked:
            earlier_neighbours += neighbours
            neighbours = []
        if shared_definition_blocked:
            word_forms = [(*form, label or "caus") for *form, label in word_forms]
        # after a language with several meanings only likeness tells which one a word has, so one
        # that is printed behind it goes first
        uncertain = not printed_definitions and len({meaning for *_, meaning in neighbours}) > 1
        if lang != "Indo-Aryan" and (not shared_definition_blocked or printed_definitions):
            # ``N. sāṅlo 'chain', °li 'small do.', A. xikali``: a form that stands alone is no small one
            glossed = [other for other in neighbours if len(words) > 1 or other[3] not in ditto.compared] or neighbours
            for index, (word, form) in enumerate(zip(words, word_forms)):
                if word[1]:
                    glossed = [*glossed, (*form, word[1])]
                elif index not in set_apart and not derived[index] and (
                    not printed_definitions
                    or not is_morphological_boundary_note(word[4]) and not _CITED_FROM.search(word[2])
                ):
                    possible = [other for other in glossed if index in reserved.get(other[3], (index,))]
                    word[1] = closest(form, possible, ditto.compared)
                    if word[1] is None:  # ``beṭā m. 'boy', lakh. biṭiyā 'daughter', H. beṭā m.``
                        word[1] = closest(form, earlier_neighbours, ditto.compared) or ""
                if word[1] or index in set_apart:
                    neighbours.append((*form, word[1]))
        for index, meaning in special.items():
            words[index][1] = meaning
        if lang == "Indo-Aryan":
            for index, word in enumerate(words):
                if index + 1 < len(words) or word[2].isdigit():
                    word[2] = _NEXT_NUMBER.sub("", word[2])
                if homonym := _HOMONYM.search(word[0]):
                    word[0] = word[0][:homonym.start()]
                    word[2] = "; ".join(filter(None, (homonym[1], word[2])))
        # ``WPah.kṭg. páṅkhṛɔ m., poet. paṅkho``: words of West Pahari poetry have a label of their own
        poem = None
        if lang in WEST_PAHARI:
            poem = next((index for index, word in enumerate(words) if "poet" in word[4]), None)
        traits = list(zip(derived, word_labels))
        parts = [(l, words[:poem], traits[:poem]) for l in langs]
        if poem is not None:
            parts.append(("WPah.poet", words[poem:], traits[poem:]))
        # for each language on the stack, add this entry
        span_start = len(temp_rows)
        for l, listed, listed_traits in parts:
            # Preserve the parser's stack and definition state above, but do not emit cited
            # Dravidian comparison forms as ordinary Indo-Aryan reflexes.
            if l in DRAVIDIAN_COMPARISON_LANGS:
                continue
            for (word, defn, notes, is_variant, _), (blocked, label) in zip(listed, listed_traits):
                # drop empty forms (e.g. from a trailing comma inside <b>aṅkōla-,</b>) so they neither
                # emit a blank row nor stand in as the reference for a following "°suffix" expansion
                if not word.strip('.,;-: '):
                    continue

                if l == "WPah.poet":
                    notes = re.sub(r"^poet(?:; |$)", "", notes)
                word = word.replace('˜', '̃')
                if '°' in word:
                    word = written_out(word, temp_rows[-1][2] if temp_rows else reference or rows[-1][2])

                # normalisation
                word = word.replace('λ', 'ɬ')
                word = word.replace('Λ', 'ʌ')
                word = word.strip('.,;-: ')
                word = word.replace('<? >', '')
                word = word.lower()
                word = word.replace(f'<smallcaps>i</smallcaps>', 'ɪ')
                if l in _SHORT_U_LANGUAGES:
                    word = with_short_u(word)
                if l == 'Indo-Aryan':  # ``utkaṇ- ṭhita``: a headword divided at the end of a line
                    word = re.sub(r'(?<=\w)- (?=\w)', '', word)

                # Two DDSA transcriptions contain embedded C1 control characters from a broken
                # HTML-entity decode.  The affected spellings cannot be reconstructed safely from
                # the cached text, while a separate readable form remains in each article.  Keep
                # the source evidence in an audit instead of teaching the sound profile that C1
                # controls and the trailing mojibake are legitimate CDIAL graphemes.
                if any(unicodedata.category(character) == "Cc" for character in word):
                    corrupt_forms.append([
                        number,
                        l,
                        word,
                        defn,
                        notes,
                        source_field(" ".join(filter(None, (defn, notes)))),
                        "excluded",
                        "cached DDSA HTML contains undecodable C1-control mojibake",
                    ])
                    continue
                # ``with MIA. -kk-:`` and ``(S. -ṇḍ- ← Centre)`` italicise sound-change labels
                # exactly like forms, as the headword's line does (``2. With -kk-.``). They are
                # audited, not installed as reflexes.
                if (l != "Indo-Aryan" or is_variant) and is_sound_fragment(word):
                    corrupt_forms.append([
                        number,
                        l,
                        word,
                        defn,
                        notes,
                        source_field(" ".join(filter(None, (defn, notes)))),
                        "excluded",
                        "sound-change fragment or abbreviation, not a word",
                    ])
                    continue

                # handle macron/breve combo, which we store as two forms (long vowel, short vowel)
                oldest = unicodedata.normalize('NFD', word)
                oldest = oldest.replace('̄˘', '̄̆')
                oldest = oldest.replace('̆̄', '̄̆')
                oldest = oldest.replace('̄̆', '̄̆')
                if '̄̆' in oldest:
                    listed.append([oldest.replace('̄̆', '̄'), defn, notes, is_variant, ''])
                    listed_traits.append((blocked, label))
                    oldest = oldest.replace('̄̆', '')
                    word = oldest
                if '{' in oldest:
                    listed.append([re.sub(r'{.*?}', '', oldest), defn, notes, is_variant, ''])
                    listed_traits.append((blocked, label))
                    oldest = oldest.replace('{', '').replace('}', '')
                    word = oldest
                word = unicodedata.normalize('NFC', word)
                        
                cog = f'{subnum}:@variant' if is_variant else (f'{number}.{subnum}' if info is None else f'{subnum}:{info}')
                citations = " ".join(filter(None, (defn, notes)))
                if blocked or shared_definition_blocked:
                    valency_blocked_rows.add(len(temp_rows))
                if defn in special.values():
                    unshared_rows.add(len(temp_rows))
                temp_rows.append([l, number, word, defn, '', '', notes, source_field(citations), cog])
                row_labels.append(label)

        separator = terminal_separator(span)
        if closes_run and len(pending_run) <= 3:
            for index in chain.from_iterable(pending_run):
                temp_rows[index][3] = words[0][1]
        if printed_definitions or separator != ",":
            pending_run = []
        else:
            waiting = defaultdict(list)
            for index in range(span_start, len(temp_rows)):
                if uncertain or not temp_rows[index][3] and not is_valency_note(temp_rows[index][6]):
                    waiting[temp_rows[index][2]].append(index)
            pending_run += waiting.values()
        if separator != "," or shared_definition_blocked and len(printed_definitions) != 1:
            neighbours, earlier_neighbours = [], []

        langs = []

    # Turner prints no meaning for a reflex that keeps its headword's (or its numbered
    # section's lemma's) meaning: ``ṣáṣ 'six': … P. che, chī, … B. chay, Or. cha``. Fill what the
    # in-run rules above left blank from that lemma. Causative/valency runs, derivative,
    # contamination (``X``) and borrowing (``→``) groups are semantically independent.
    section_definition, lemma, side_group = section_meaning(info, lemmas, subnum == 2, paragraph)
    if matches and section_definition and not side_group:
        paragraph = section_definition, lemma
    glossed = [
        (index, with_label(row[0], row[2], row[3], row[6], row_labels[index])) for index, row in enumerate(temp_rows)
        if row[3] and side_group and index not in unshared_rows
    ]
    if named and not re.match(r"\W*\d", re.sub(r"<[^>]+>", "", info or "")):
        # a later remark on a word of the entry: ``Addenda: L. parnevā rather < *pariṇētra-``
        meanings = {(row[0], row[2]): row[3] for row in named if row[3]}
        for index, row in enumerate(temp_rows):
            if index not in valency_blocked_rows:
                row[3] = row[3] or meanings.get((row[0], row[2]), "")
    if (section_definition or glossed) and subentry_num != 0 and not allow_arrow_language:
        for index, row in enumerate(temp_rows):
            if row[3] or index in valency_blocked_rows:
                continue
            first_note = row[6].split(";", 1)[0].strip()
            if is_valency_note(first_note):
                continue  # caus./pass./intr./trans./denom. forms
            word = with_label(row[0], row[2], "", row[6], row_labels[index])[:3]
            row[3] = from_group(word, index, glossed, section_definition, ditto.compared)
            if row[3] or _GENDER_NOTE.match(first_note) and head_verbal and is_verbal_gloss(section_definition):
                continue  # a noun (``miṇaṇa- n.``) under a verbal lemma has its own meaning
            # the star of ``'*hooked'`` says that the headword itself is not attested with this meaning
            row[3] = inherited(word, section_definition, lemma).replace("*", "")

    return temp_rows, subnum, info, carried, paragraph

def loan_rows(text, paragraph_rows, lists, number, subnum, default):
    """Read the loan lists marked in a text, each one once, as words borrowed from their lender.

    ``default`` lends the words of a list that belongs to no word of the text: the headword or,
    for a list inside another list, the word that lent the outer one.
    """
    found = []
    for mark in MARKS.findall(text):
        loans = marked_list(mark, lists)
        lenders = [row for row in paragraph_rows if mark in row[6]]
        # ``A. B. H. ghaṛā (→ N. …)``: of several languages that share the lending word, Hindi; of
        # Pali and Prakrit, which lend to Sinhalese, Pali; or else the one named last
        shared = {row[0]: row for row in lenders}
        lender = shared.get("H") or shared.get("Pa") or (lenders[-1] if lenders else default)
        if loans.language:
            lender = [loans.language, number, "", default[3]]
        words = take_lists(loans.words, lists)
        with ditto.within(lender[3]):
            borrowed, *_ = parse(
                f"{lender[0]} → {words}", 1, subnum - 1, number, None,
                allow_arrow_language=True, reference=lender[2],
            )
        for row in borrowed:
            # ``H. akhāṛā 'wrestling ground' (→ K. akahār, N. akhāṛā)``: a borrower printed
            # without its own gloss keeps the lender's meaning.
            row[3] = row[3] or lender[3]
            doubtful = loans.doubtful or re.search(r"^\?|\?$|\(\?\)$", row[6])
            row[8] = f"{subnum}:{lender[0]} →" + ("?" if doubtful else "")
        found += borrowed + loan_rows(words, borrowed, lists, number, subnum, lender)
    return found


# The digitised text writes ``˅`` for the upper of two marks that Turner stacks on one letter. All 35
# places were read on the page images: over ā and ī it is his breve (``nā̆``, long or short), over õ
# his circumflex (``cỗṭᵘ``). The words below lost another mark as well; they are given as printed.
MISREAD_WORDS = {
    '560': ('amā˅', 'amā̆́'),
    '12492': ('hī˅in', 'hin'),
    '14270': ('ôtᵘ', 'ỗtᵘ'),
    '14711': ('firε῀y˅ǰ', 'firɛ̄γ̌ǰ'),
}


_SPELLED_LABEL = re.compile(rf"(?<![\w’'>-])({'|'.join(sorted(spellings, key=len, reverse=True))})(?:\.|(?=\s+<i>))")
# English "as" and "Or", "X" (crossed with) and names that never label a word of an entry
_UNSTOPPED_LABEL = re.compile(
    rf"(?<![\w.’'>*-])((?:(?:{lang_alternation})\.)?(?!(?:as|IE|OPers|Or|X)\b)[OM]?(?:{lang_alternation}))(,?)"
    r"(?=\s+(?:\([^()]{0,30}\)\s*)?<i>)"
)


# ``'h.'s younger b.'s wife'``, ``'f.-in-l.'s house'``
_KINSMEN = {"h": "husband", "w": "wife", "b": "brother", "f.-in-l": "father-in-law"}
_KINSMAN = re.compile(r"(?<![\w.])(?:([hwb])\.?(?='s )|(?<=younger )(b)\.|(?<=elder )(b)\.|(?<='s )(b)\.|(f\.-in-l)\.)")


def plain_labels(entry):
    """Write the labels of an entry as in abbrevs.py: ``Savi <i>`` and ``Sv, <i>`` become ``Sv. <i>``."""
    entry = _KINSMAN.sub(lambda match: _KINSMEN[match[match.lastindex]], entry)
    entry = _SPELLED_LABEL.sub(lambda match: spellings[match[1]] + ".", entry)
    entry = re.sub(r"(?<!\w)D\. (?=<i>)", "Ḍ. ", entry)
    return _UNSTOPPED_LABEL.sub(r"\1.\2", entry)


def restore_stacked_marks(entry):
    number = re.match(r'\s*(\w+)\s*</number>', entry)
    if number and number.group(1) in MISREAD_WORDS:
        entry = entry.replace(*MISREAD_WORDS[number.group(1)])
    entry = entry.replace('õ˅', 'ỗ').replace('I̊', 'l̥').replace('ĺ˚', 'ĺ̥')
    # ``K. ak°tᵘ``: between two letters the sign is a raised o
    entry = re.sub('<superscript>°</superscript>|(?<=[\\w\u0300-\u036f])°(?=\\w)', 'ᵒ', entry)
    return re.sub('(?<=[āī])˅', '\u0306', entry)


# Two entries have the number of another entry in the digital text, and the one that they have in the book is
# missing there: {(digital text, headword): book}.
MISNUMBERED = {("5065", "*ḍēhmu"): "5565", ("12642", "śṓṣa"): "12643"}
_NUMBER_AND_HEADWORD = re.compile(r'(\s*)(\w+)(\s*</number>\s*<b>)([^<]*)')


def renumbered(entry):
    head = _NUMBER_AND_HEADWORD.match(entry)
    number = MISNUMBERED.get((head[2], head[4])) if head else None
    return head[1] + number + entry[head.end(2):] if number else entry


readings = corrections()
meaning_scopes, scopes_used = scopes(), set()
# the numbers that the wanted entries have in the digital text
PRINTED = ONLY | {digital for (digital, _), number in MISNUMBERED.items() if number in ONLY}

# go through each entire digitised page
for page in tqdm(range(1, TOTAL_PAGES + 1), disable=bool(ONLY)):

    # a single-entry run only touches the pages that carry that entry
    if ONLY and cached and not any(
        re.search(r"<number>\s*" + re.escape(wanted) + r"\s*</number>", soups[page - 1]) for wanted in PRINTED
    ):
        continue

    # get content
    link = "https://dsal.uchicago.edu/cgi-bin/app/soas_query.py?page=" + str(page)
    resp = None
    if not cached: resp = urllib.request.urlopen(link)

    # html parse, split into entries
    soup = None
    if cached: soup = BeautifulSoup(soups[page - 1], 'html.parser')
    else:
        soup = BeautifulSoup(resp, 'html.parser')
        soups.append(str(soup))
    soup = str(soup).split('<number>')

    # for each entry on the page, parse
    for entry in soup:

        # rectify artifacts of the transcription process that hurt parsing
        # e.g. punctuation marks that break italics
        entry = str(entry).replace('\n', ' ')
        # Each chunk ends at </hw>; page-layout tags after it are not dictionary-entry notes.
        if '</hw>' in entry:
            entry = entry.split('</hw>', 1)[0]
        entry = re.sub(r'</i>\(<i>([\w\u0300-\u036f]*?)</i>\)<i>', r'{\1}', entry)
        entry = re.sub(r'</i>\(<i>([\w\u0300-\u036f]*?)</i>\)', r'{\1}</i>', entry)
        entry = re.sub(r'\(<i>([\w\u0300-\u036f]*?)</i>\)<i>', r'<i>{\1}', entry)
        # ``OSi. [ji]väl``: letters that an editor restored belong to the word
        entry = re.sub(r'\[<i>(\w+)</i>\]<i>', r'<i>\1', entry)
        entry = entry.replace('</i><i>', '')
        entry = entry.replace("</i>'<i>", "'")
        # ``<i>kh</i>n/a<i>ṛī</i>``, ``<i>siln/as</i>``: the digital text lost a letter. The book has ε̄́ at the
        # eleven entries whose page can be seen, and ε̄̃́ at three more, which stand in text-corrections.csv.
        entry = re.sub(r'(?<=</i>)n/a|n/a(?=<i>)', '<i>ε̄́</i>', entry).replace('</i><i>', '')
        entry = re.sub(r'(<i>[^<]*)n/a', r'\1ε̄́', entry)
        entry = entry.replace('*<b>', '<b>*')
        entry = entry.replace(':</b>', '</b><br/>')
        entry = entry.replace('*<i>', '<i>*')
        entry = entry.replace('<i>\'</i>', '\'')

        entry = renumbered(restore_stacked_marks(unicodedata.normalize('NFC', entry)))
        # Pin the parser: the default picks lxml when installed, which wraps the fragment in
        # <html><body>…</body></html> and leaks that wrapper into every entry's stored etymology.
        # html.parser keeps it a bare fragment (matching the historical output).
        entry = BeautifulSoup('<number>' + entry, 'html.parser')

        # add entry only if it has a bold member (the headword[s])
        if entry.find('b'):
            bold_forms = entry.find_all('b')
            number = entry.find('number').text
            if 'A Comparative Dictionary of Indo-Aryan Languages' in number:
                continue
            if ONLY and number.strip() not in ONLY:
                continue

            # reflexes are grouped into paragraphs or marked by Ext. when they share
            # a common origin that is a derived form from the headword (e.g. -kk- extensions)
            ditto = Ditto()
            loan_lists = []
            own_readings = readings.get(number.strip(), ())
            # The text that is stored stays as printed, but for a misspelt headword: link_refs.py
            # finds the entry that Turner refers to by the headword in its text.
            printed_head = re.split('<br/>', corrected(str(entry), of_headwords(own_readings)), maxsplit=1)[0]
            text = plain_labels(corrected(str(entry), own_readings))
            text = take_lists(text, loan_lists)
            # a new line of the book begins with no-break spaces, the words after the colon of a heading do not
            text = re.sub(r'(?<=</b>)(?=<br/>(?!\xa0))', _HEADING_COLON, text)
            head_split = list(re.split(r'(<br/>)', text))
            data = head_split
            if len(head_split) > 1:
                tail = protect_parenthetical_group_separators('<br/>'.join(head_split[1:]))
                data = [head_split[0]] + [
                    chunk.replace(_INNER_DASH_SENTINEL, '—')
                    for chunk in re.split(r'(<br/>|Ext.|[;\.,:\?] — )', tail)
                ]

            # store headwords
            # for lemma in bold_forms:
            #     rows.append(['Indo-Aryan', number, lemma.text, '', '', '', '', 'CDIAL', ''])
            if number not in done:
                headword = BeautifulSoup(head_split[0], 'html.parser').find('b') or bold_forms[0]
                params.append([
                    number,
                    headword.text,
                    '',
                    printed_head,
                    entry_source_field(printed_head),
                ])
            done.add(number)

            # a subentry is a block of descendants; these are separated by newlines in CDIAL
            subnum = 0
            entry_start = len(rows)
            info = None
            carried = ""  # a numbered sub-heading's form number, held for the next paragraph
            lemmas = []
            paragraph = None  # the meaning and the lemma of a paragraph's first group
            language = ""  # the one that the paragraph named last
            form_number = ""  # of the headword's form that the paragraph is about
            head_verbal = is_verbal_lemma(bold_forms[0].text)
            data[0] = 'Indo-Aryan. ' + data[0]
            headings = [_ENDS_IN_HEADING.search(subentry) for subentry in data]
            data = [subentry.replace(_HEADING_COLON, '') for subentry in data]
            for subentry_num, subentry in enumerate(data):
                if subentry == '<br/>':
                    paragraph, language, form_number = None, "", ""
                elif language and _UNLABELLED.match(subentry):
                    subentry = f"{language}. {subentry}"

                # parse this subentry
                rows_sub, subnum, info, carried, paragraph = parse(
                    subentry,
                    subentry_num,
                    subnum,
                    number,
                    info,
                    carried,
                    lemmas=lemmas,
                    head_verbal=head_verbal,
                    earlier=" ".join(data[:subentry_num]),
                    paragraph=paragraph,
                    named=rows[entry_start:],
                )
                rows.extend(rows_sub)
                if headings[subentry_num]:
                    carried = headings[subentry_num][1]
                if subentry_num and rows_sub:
                    language = rows_sub[-1][0]
                    if own_number := _FORM_NUMBER.match(re.sub(r"<[^>]+>", "", info)):
                        form_number = own_number[1]
                    elif not info:
                        for row in rows_sub:
                            row[8] = re.sub(r":$", f":{form_number}", row[8])
                if subentry_num == 0:
                    if not rows_sub:
                        raise ValueError(f"CDIAL {number.strip()}: the headword cannot be read")
                    # one group of forms per numbered head lemma; the lemma's italic variants
                    # (``*āruhati, ā́ruhat 'ascends'``) belong to it
                    numbered = re.search(r"\b2\.\s", re.sub(r"<[^>]+>", "", subentry))
                    repeated = _BARE_NUMBER.sub(rf"\g<0><b>{bold_forms[0].text}</b> ", subentry)
                    for row in rows_sub if repeated == subentry else parse(repeated, 0, 0, number, None)[0]:
                        if not lemmas or numbered and not row[8].endswith("@variant"):
                            lemmas.append([])
                        lemmas[-1].append(with_label(row[0], row[2], row[3], row[6]))
                    headword = [
                        *next(iter(rows_sub), ["Indo-Aryan", number, bold_forms[0].text])[:3],
                        next((meaning for lemma in lemmas for *_, meaning in lemma if meaning), ""),
                    ]

                loans = loan_rows(subentry, rows_sub, loan_lists, number, subnum, headword)
                rows.extend(loans)
                for row in rows_sub + loans:
                    if MARKS.search(row[6]):
                        row[6] = restore(row[6], loan_lists)
                        row[7] = source_field(" ".join(filter(None, (row[3], row[6]))))

    if not cached: del resp


RELATIVE_GLOSS = re.compile(
    r"^(?:the|its|a) (?:tree|plant|shrub|grass|herb|creeper|fruit|berry|nut|seed|wood|flower|bird|fish"
    r"|animal|root|leaf|leaves|oil|bark)(?: (?:and|or) (?:its|the) \w+)?$"
)


def anchor_relative_glosses(entry_rows):
    """``'the tree'`` / ``'its fruit'`` refer to the headword's referent; name it in parentheses.

    Under akṣōṭa- 'walnut' Turner writes ``Phal. ac̣hū́ṛī 'the tree'`` and ``Sh. ac̣hói f.
    'the tree'``. Out of the entry that is unreadable, so the head's first sense is appended:
    ``the tree (walnut)``. Heads whose own gloss is relative (``'made of its wood'``) are skipped.
    """
    def first_sense(gloss):
        sense = re.split(r"[;,(]", re.sub(r"<[^>]+>", "", gloss), 1)[0].strip()
        if not sense or len(sense.split()) > 5 or RELATIVE_GLOSS.match(sense) or sense.startswith(("made of", "its ")):
            return ""
        return sense

    head = first_sense(next((row[3] for row in entry_rows if row[0] == "Indo-Aryan" and row[3]), ""))
    previous = head  # ``its X`` refers to the form just before; ``the X`` to the headword's referent
    for row in entry_rows:
        gloss = row[3].strip()
        if row[0] != "Indo-Aryan" and RELATIVE_GLOSS.match(gloss):
            referent = previous if gloss.startswith("its ") else head
            if referent and referent not in gloss:
                row[3] = f"{gloss} ({referent})"
        elif first_sense(gloss):
            previous = first_sense(gloss)


for _, entry_rows in groupby(rows, key=lambda row: row[1]):
    entry_rows = list(entry_rows)
    anchor_relative_glosses(entry_rows)

if ONLY:
    csv.writer(sys.stdout, lineterminator='\n').writerows(rows)
    sys.exit(0)

stale = [f"{table}: entry {entry}" for entry in readings.keys() - done for table, *_ in readings[entry]]
stale += [
    f"meaning-scopes.csv: {entry} {language} {scope.meaning!r}"
    for (entry, language), listed in meaning_scopes.items() for scope in listed
    if (entry, language, scope) not in scopes_used
]
if stale:
    sys.exit("lines that apply to nothing:\n" + "\n".join(sorted(stale)))


def write_atomic(path, header, body):
    """Write to a sibling temp file and rename, so a crash never leaves a stale output in place."""
    fd, temporary = tempfile.mkstemp(prefix=path + '.', dir=os.path.dirname(os.path.abspath(path)))
    try:
        with os.fdopen(fd, 'w') as fout:
            writer = csv.writer(fout, lineterminator='\n')
            if header:
                writer.writerow(header)
            writer.writerows(body)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


write_atomic('cdial.csv', None, rows)
write_atomic('params.csv', None, params)
write_atomic('corrupt_forms.csv', [
    'Entry_ID', 'Language_ID', 'Raw_Form', 'Gloss', 'Notes', 'Source', 'Status', 'Reason'
], corrupt_forms)

if not cached:
    with open('cdial.pickle', 'wb') as fout:
        pickle.dump(soups, fout)
