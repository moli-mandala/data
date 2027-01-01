"""Find the words that Turner only names in an explanation, such as ``with ṭ after kuṭṭáti``.

They stand in italics like the words of the paragraph, and a language label can stand before them
(``N. ucchinnu < Pk. ucchiṇṇa-``), but the paragraph does not list them. ``hide`` turns them, with their
label and meaning, into plain text, so that they stay in the note of the word they explain. It does the
same to a label inside a meaning: ``'seed of A. precatorius'`` has no Assamese word.

``text-corrections.csv`` puts brackets around the explanations that no rule can tell from a list.
"""

import re
import unicodedata

from abbrevs import abbrevs
from loan_lists import _blank_brackets, _pairs

# These name a family, not a language: a word after one of them illustrates a remark.
FAMILIES = {"IE", "Ir", "IA", "OIA", "MIA", "NIA", "Dard", "Kaf"}

# Sanskrit and languages outside Indo-Aryan: ``cf. Pers. angišt`` compares a word and lists none
COMPARED = {code for code, name in abbrevs.items() if "Iranian" in name} | set(
    "Sk BHSk Ar Aram Arm Bur Eng Fr Gk Goth Hit Lat Lith Mu New OEng OHG OPruss OSlav Port Russ Sant Swed Tib Toch"
    " Turk Werch".split()
)

HEADWORD = "Indo-Aryan."  # the label that parse.py gives to the headword and its other forms

STOP = "\ue002"  # the full stop of a label that does not begin a language's words
QUOTE = "\ue000"

_LABEL = re.compile(r"(?<!\w)[OM]?(?:" + "|".join(sorted(map(re.escape, abbrevs), key=len, reverse=True)) + r")\.")
# ``'fly-whisk' ← G., WPah. ċɔ̃r``: the comma ends what is said about the word before
_DONORS = re.compile(rf"←[^,;<]*?{_LABEL.pattern}(?:[\s_]*(?:or |and )?{_LABEL.pattern})*[\s_]*(?=,)")
_TOKEN = re.compile(r"<i>(?P<form>.*?)</i>|(?<![^\W_])'(?P<meaning>[^'<>]*(?:'s[^'<>]*)*)'(?!s)")

# after one of these a word is only named
_CUE = re.compile(
    r"(?:^|[\s(,;:.\[_])(?:[<←](?:\s(?:3 )?[a-z]+\.)*|X|\+|with(?:out)?|unexpl\.|explaining|from|fr\.|after|for|by|of|to|as|as in|type|cf\.|like|not|if"
    r"|than|between|before|beside|initial|final|s\.v\.|has|have|despite|why|compares)\s*[-–*\"]*\s*$"
)
# but the words of a language can follow ``Replaced by Pa. …``, ``cf. Pk. …`` and ``Connexion is not clear with Sh. …``
_NO_LABEL_CUE = re.compile(
    r"(?:\breplaced by|\bcompares|(?<!semant\. )\bcf\.|\b(?:conn(?:exion|\.)|relationship)[^;]*)\s*$", re.IGNORECASE)
_COMPARING = re.compile(r"\b(?:cf\.(?: also)?|compares|in)\s*$", re.IGNORECASE)
# what joins a further word to one that is named: ``after type sitta- ~ siccaï``
_JOINT = re.compile(r"[-–\s]*(?:~|and|or|:|as|represents)[-–\s*]*$")
_LABEL_JOINT = re.compile(r"[-–\s]*(?:~|and|or)\s*$")
# a word of another entry: ``S. g̠aṭho s.v. grasta-``
_ELSEWHERE = re.compile(r"-?\s*(?:[a-z]+\.\s*)?(?:'[^']*'\s*)?s\.v\.")
# a single letter that is a word: ``Tor. ū 'water'``, ``Gy. eur. ov, ō``, ``pp. ai, ā``
_LISTED = re.compile(r"(?:-(?=,))?[\s,;_]*(?:[a-z0-9]{1,6}\.[\s_]*)*$")


def _plain(text):
    return re.sub(r"<[^>]+>", "", text).replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


def letters(form):
    """How many letters a form has; marks and raised letters do not count."""
    return sum(character.isalpha() and unicodedata.category(character) != "Lm"
               for character in unicodedata.normalize("NFD", form))


def _hidden(text):
    text = _LABEL.sub(lambda label: label.group()[:-1] + STOP, text)
    return text.replace("<i>", "<note-i>").replace("</i>", "</note-i>").replace("'", QUOTE)


def shown(text):
    return text.replace("<note-i>", "<i>").replace("</note-i>", "</i>").replace(QUOTE, "'").replace(STOP, ".")


def _label_run(text):
    """Where the last labels before a word begin and end: ``N. Or.`` in ``'x' < N. Or.``, or None."""
    labels = list(_LABEL.finditer(text))
    if not labels:
        return None
    first = labels[-1]
    for label in reversed(labels[:-1]):
        if not re.fullmatch(r"[\s,_]*(?:(?:and|or)\s+)?", text[label.end():first.start()]):
            break
        first = label
    return first.start(), labels[-1].end()


def _languages(text):
    run = _label_run(text)
    return set(_LABEL.findall(text, *run)) if run else set()


def _stands_before(form, text):
    """Whether the headword or the language at the end of the text has the form: ``= dhuṇ`` after ``P. dhuṇ; Ku. dhuṇ``."""
    language = _languages(text)
    earlier = [_languages(text[:found.start()]) for found in re.finditer(r"(?<!\w)" + re.escape(form) + r"(?!\w)", text)]
    return any(labels <= {HEADWORD} or labels & language for labels in earlier)


def hide_brackets(text):
    """A remark in brackets lists no words of the paragraph."""
    left = len(text)
    pairs = _pairs(text)
    for opening, closing in sorted(pairs, reverse=True):
        if closing < left and not any(outer < opening and closing < end for outer, end in pairs):
            text = text[:opening] + _hidden(text[opening:closing + 1]) + text[closing + 1:]
            left = opening
    return text


def hide(text, earlier=""):
    """The paragraph with the words that it only names as plain text; ``earlier`` is the entry before it."""
    text = hide_brackets(text)
    blank = _blank_brackets(text)
    pieces, position = [], 0  # position: where the last word or meaning ends
    named = starred = rest = False  # the last word is only named; it is reconstructed; its language's others are named too
    for token in _TOKEN.finditer(blank):
        start, end = token.span()
        between = _DONORS.sub(lambda donors: " " * len(donors[0]), blank[position:start])
        run = _label_run(between)
        form = token["form"]
        if form is None:
            hidden = named and not run  # a meaning goes with the word before it
        else:
            before = _plain(between[run[1]:] if run else between)
            if run or re.search("[;:—]", before):
                rest = False
            if run:
                lead = _plain(between[:run[0]])
                languages = [label.rstrip(".") for label in _LABEL.findall(between, *run)]
                rest = bool(
                    FAMILIES.intersection(languages)
                    or languages[-1] in COMPARED and (_COMPARING.search(lead) or named and re.fullmatch(r"-?,\s*", lead))
                    or _CUE.search(lead) and not _NO_LABEL_CUE.search(lead)
                    or _ELSEWHERE.match(_plain(blank[end:]))
                    or named and not starred and _LABEL_JOINT.fullmatch(lead)
                )
                if rest:
                    start = position + run[0]
            equal = before.rstrip().endswith("=") and _stands_before(form, _plain(f"{earlier} {text[:start]}"))
            sound = letters(form) <= 1 and "°" not in form and not _LISTED.fullmatch(before)
            result = before.rstrip().endswith(">") and letters(form) <= 3
            starred = form.startswith("*")
            named = hidden = bool(
                starred or rest or equal or sound or result or _CUE.search(before) or _ELSEWHERE.match(_plain(blank[end:]))
                or named and not run and _JOINT.fullmatch(before)
            )
        words = text[start:end]
        if hidden:
            words = _hidden(words)
        elif form is None:
            words = _LABEL.sub(lambda label: label.group()[:-1] + STOP, words)
        pieces += [text[position:start], words]
        position = end
    return "".join(pieces) + text[position:]
