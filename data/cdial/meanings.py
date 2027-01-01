"""Which words a printed meaning belongs to, where Turner leaves it to the reader.

He prints a meaning once for a run of words (``S. āṇaṇu, L. āṇaṇ, P. ānnā 'to bring'``), so a word
without one takes it from its neighbours. Two things have to be told apart from that:

* After ``OAw. citerā m. 'painter', citeraï 'paints'`` a comma leads to words of both kinds. Each takes
  the meaning of the form that is most like it (``closest``).
* A meaning can belong to one form only: ``WPah. ghoṛu n. 'foal'`` among the words for 'horse'. Only
  reading tells; ``meaning-scopes.csv`` lists these places and the words that have the meaning.
"""

import csv
import re
import sys
import unicodedata
from contextlib import contextmanager
from difflib import SequenceMatcher
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dedr"))
from parser_utils import DITTO, write_out_idem  # noqa: E402

SCOPES = Path(__file__).with_name("meaning-scopes.csv")
ALL = "*"  # in the column Words: every word of the language, but none of another one

# the grammatical label that opens a word's note
_LABEL = re.compile(r"^(m|f|n|sb|adj|adv|postp|prep|pron|num|vb|pp|pret|pres|absol|fut|inf|imper|ger|caus|pass)"
                    r"\.?(?=$|[\s;,.(])")
_GENDERS = {"m", "f", "n"}
_NOUN = _GENDERS | {"sb"}
_DERIVED = {"caus", "pass"}
_VERBAL = {"vb", "pp", "pret", "pres", "absol", "fut", "inf", "imper", "ger"}
# In these languages Turner gives the gender of a noun; a word without one is an adjective or a verb.
_GENDERED = frozenset(
    "Pa Pk OG G OMarw Marw OM M S kcch L mult P OP ludh H Brj OAw K WPah WPah.poet kṭg kc bhal J".split()
)

# how the verbs of a language end in the form that Turner cites
_VERB_ENDINGS = {
    "Pa": "ti", "Pk Aw OAw OG OMarw": "aï|ēi|ei|āi|ōi", "OB": "aï|ai", "S": "ṇu", "kcch": "ṇū|ṇu|nū", "L": "ṇ|n",
    "awāṇ": "[ua]ṇ|ṇ", "P": "ṇā|nā", "H": "nā", "Ku": "[ṇn]o", "N": "nu", "A": "[iī]ba", "B": "āna|āno",
    "Or": "ibā", "Mth Bi lakh": "ab|(?<=ā)b|ib|eb", "Bhoj": "[aāi]l", "Brj": "no|nau", "Marw": "ṇo|bo", "G": "vũ",
    "M": "[ṇn]ẽ", "Ko": "ũk|ūka", "K": "un", "Si": "navā|nu", "Md": "nī", "Sh": "[oó]ĭki̯|oiki", "Kho": "ik",
    "WPah bhad bhal pāḍ paṅ cam cur khaś kul jaun J kc kṭg Garh": "[ṇn](?:[uoāõũ]|ū̃|ō̃)",
}
_VERB = {
    language: re.compile(f"(?:{unicodedata.normalize('NFC', endings)})$")
    for languages, endings in _VERB_ENDINGS.items() for language in languages.split()
}


# The last word of ``'young bull'``, ``'his wife'`` or ``'she-goat'`` is a male or a female being.
_BEINGS = {
    "f": r"(?:grand|step)?daughter|girl|\w*woman|(?:co-)?wife|(?:half-|step)?sister|(?:grand|step)?mother|aunt|cow|mare|hen"
         r"|ewe|heifer|bride|widow|queen|(?:hand)?maid|maidservant|sow|bitch|niece|nun|\w*goddess|doe|tigress|lioness|peahen"
         r"|courtesan|prostitute|harlot|witch|she-\w+",
    "m": r"(?:grand|step)?son|boy|(?!human$)\w*man|husband|bull|ox|stallion|(?:half-|step)?brother|(?:grand|step)?father|cock"
         r"|uncle|king|bridegroom|buck|ram|boar|monk|nephew|widower|steer|bullock|drake|gander|he-\w+",
}


def _names(meaning, sex):
    return bool(re.search(rf"(?<![\w-])(?:{_BEINGS[sex]})(?![\w'-])", meaning))


def _sex(meaning):
    """``f`` or ``m`` if a meaning names a female or a male being, else "" (as for ``'brother or sister'``)."""
    meaning = re.sub("<[^>]+>", "", meaning)
    sense = re.split(r"[,;(]| (?:of|who|whose|that|which|in|with|for|to|on|as|from|by) ", meaning)[0]
    last = sense.strip().removesuffix("-in-law").rsplit(" ")[-1]
    for sex, other, adjective in (("f", "m", "female "), ("m", "f", "male ")):
        if re.fullmatch(_BEINGS[sex], last) or re.match(rf"(?:.* )?{adjective}(?!breast|organ|genital)", sense):
            return "" if _names(meaning, other) else sex
    return ""


def is_verbal_gloss(gloss):
    """Turner glosses verbs as ``'to measure'`` or 3 sg. ``'measures'``, ``'carries down'``."""
    head = re.split(r"[;,(]", gloss, maxsplit=1)[0].strip()
    if head.startswith("to "):
        return True
    words = head.split()
    if not words or len(words) > 3:
        return False
    verb = words[0]
    return (
        bool(re.fullmatch(r"[a-z]+", verb))
        and verb.endswith("s") and not verb.endswith(("us", "ss"))
        and verb not in {"is", "was", "this", "his", "its", "thus", "yes", "as", "us"}
    )


def _letters(form):
    decomposed = unicodedata.normalize("NFKD", re.sub("<[^>]+>", "", form.lower()).replace("ɪ", "i"))
    return "".join(character for character in decomposed if character.isalpha())


def _verb_stem(language, form):
    """A verb without its ending, or "" if the form is none."""
    form = unicodedata.normalize("NFC", form.strip("-.,;: "))
    ending = _VERB[language].search(form) if language in _VERB else None
    return form[:ending.start()] if ending else ""


def _label(notes):
    match = _LABEL.match(re.sub(r"<[^>]+>", "", notes).strip(" .;,"))
    return match[1] if match else ""


def with_label(language, form, meaning, notes, shared=""):
    return language, form, _label(notes) or shared, meaning


def labels(language, words):
    """The label of each word (form, meaning, notes) of a language; ``āmḷũ, ā̃bḷũ n.`` are both neuter."""
    found, following = [], ("", "")
    for form, meaning, notes in reversed(words):
        label = _label(notes)
        if not label and not meaning and not _verb_stem(language, form):
            label = following[1]
            if label and _feminine((language, form, ""), (language, following[0])) not in (None, label == "f"):
                label = ""  # ``chokrā, °rī f.``
        found.insert(0, label)
        following = form, label if label in _GENDERS or label == "adj" else ""
    return found


_NOMINAL = re.compile(r"(?:an?|the|its|his|her) ")


def _kind(language, form, label, meaning=""):
    """``f`` for a feminine noun, ``verb``, ``adj``, another label as printed, or "" if nothing tells."""
    if label in _NOUN | _DERIVED:
        return label
    if label in _VERBAL or meaning.startswith("to ") or _verb_stem(language, form) and not _NOMINAL.match(meaning):
        return "verb"
    if label or language in _GENDERED:
        return label or "adj"
    return "no verb" if language in _VERB and language != "B" else ""  # Bengali verbs can end in -ā like nouns


def _alike(form, other):
    """Whether two forms differ in their ending at most, as ``beṭā`` and ``beṭī``."""
    return SequenceMatcher(None, _letters(form)[:-1], _letters(other)[:-1], autojunk=False).ratio() >= 0.7


def _feminine(word, other):
    """Whether a word is feminine by its label or, beside a form like ``beṭā``, by its ending; None if neither tells."""
    if word[2] in ("m", "f"):
        return word[2] == "f"
    if word[0] == "Indo-Aryan" or not _alike(word[1], other[1]):
        return None
    if word[0] in ("Pa", "Pk"):  # printed as stems: ``eḷaka- m., eḷakā-, eḷikī- f.``
        endings, feminine = "".join(unicodedata.normalize("NFC", each[1]).rstrip("-")[-1:] for each in (word, other)), "āī"
    else:
        endings, feminine = _letters(word[1])[-1:] + _letters(other[1])[-1:], "i"
    if not re.fullmatch(f"[{feminine}][aoɔu]|[aoɔu][{feminine}]", endings):
        return None
    return endings[0] in feminine


def fits(word, other):
    """Whether a word (language, form, label) can have the meaning of ``other`` (the same with its meaning).

    A masculine does not mean 'mare', nor a noun 'to drink' or, as ``Pk. laggaṇa- n.`` after laggaï, 'touches'.
    """
    meaning = other[3]
    if word[2] and word[2] == other[2]:
        return True  # ``dāra- m. 'wife'``
    if word[2] in _NOUN and (
        all(sense.strip().startswith("to ") for sense in meaning.split(";"))
        or _kind(*other) == "verb" and is_verbal_gloss(meaning)
    ):
        return False
    sex, feminine = _sex(meaning), _feminine(word, other)
    if not word[2] and re.search(r"\B(?<!wo)man\b", meaning):
        return True  # an occupation such as ``nāuṛi 'boatman'``
    return not sex or feminine in (None, sex == "f")


def _likeness(word, other):
    """How well a word (language, form, label) goes with one that has a meaning, or None if it does not.

    Their kind counts first, then their endings and letters.
    """
    kind, other_kind = _kind(*word), _kind(*other)
    kinds = {kind, other_kind}
    if kinds == {"m", "f"} or kinds & _NOUN and "verb" in kinds:
        return None  # a hen is no cock, and no noun means 'to crow'
    if kinds & _DERIVED and len(kinds) > 1:
        return 0
    if kinds == {"verb"}:
        a, b = (_letters(_verb_stem(*each[:2]) or each[1]) for each in (word, other))
        return 2 + 2 * SequenceMatcher(None, a, b, autojunk=False).ratio()
    score = 0
    if "verb" in kinds and "" not in kinds:
        score = -1
    elif kind == other_kind:
        score = 1 if kind in _GENDERS else 0.5 if kind == "adj" else 0
    elif kinds & _GENDERS and kinds & {"m", "f", "n", "adj"} == kinds:
        score = -0.5
    a, b = _letters(word[1]), _letters(other[1])
    if a and b:
        score += 0.6 * ((a[-1] == "i") == (b[-1] == "i")) + 0.2 * ((a[-1] in "aeiou") == (b[-1] in "aeiou"))
    return score + 2 * SequenceMatcher(None, a, b, autojunk=False).ratio()


def closest(word, others, compared=()):
    """The meaning of the word that is most like this one, or of a later one that is nearly as like.

    ``word`` is (language, form, label); ``others`` have a meaning too and stand in the order of the text.
    A meaning in ``compared``, such as 'small jar' after 'jar', needs a better likeness. None if no meaning
    fits.
    """
    others = [other for other in others if fits(word, other)]
    if len({meaning for *_, meaning in others}) <= 1:
        return others[-1][3] if others else None
    best, best_score, distance, later = None, 0, 0, None
    for *other, meaning in reversed(others):
        if later not in (None, meaning):
            distance += 1
        later = meaning
        likeness = _likeness(word, (*other, meaning))
        if likeness is None:
            continue
        score = likeness - 0.2 * distance - 0.3 * (meaning in compared)
        if best is None or score > best_score:
            best, best_score = meaning, score
    return best


def from_group(word, position, glossed, meaning, compared=()):
    """The meaning that a word of a side group takes from the group, or "" if it keeps the headword's.

    ``glossed`` holds (position, word) for the words of the group that have a meaning. A group with one
    meaning of its own has it throughout (``maṭkā`` 'earthen jar' under 'clay'). Where it has several, the
    words without one keep the headword's ``meaning``, unless that is of another kind: a verb under
    'itching' means 'to itch' like the verb next to it.
    """
    kind = _kind(*word)
    if len({other[3] for _, other in glossed}) > 1 and meaning and (
        not kind or is_verbal_gloss(meaning) == (kind == "verb")
    ):
        return ""
    by_distance = sorted(glossed, key=lambda item: -abs(item[0] - position))
    return closest(word, [other for _, other in by_distance], compared) or ""


def inherited(word, meaning, lemma):
    """What a word without a meaning has kept from its headword.

    That is ``meaning``, the first one of ``lemma``, the forms of the headword. But ``P. kukkaṛī f.`` does
    not mean 'cock' like kukkuṭá- but 'hen' like kukkuṭī-.
    """
    first = next((form for form in lemma if form[3] == meaning), ("", "", "", meaning))
    feminine = _feminine(word, first)
    if feminine and not _names(meaning, "f"):
        female = next((form for form in lemma if form[2] == "f"), ("", "", "", ""))
        if _sex(female[3]) == "f":
            return female[3]
    if fits(word, first) or not word[2] and not feminine:  # an old final -ī can be lost
        return meaning
    return ""


class Ditto:
    """Writes out ``id.`` (the meaning before) and ``do.`` (its noun) in the order of the text."""

    def __init__(self):
        self.last = self.base = ""
        self.of_word = []
        self.compared = set()  # meanings such as ``small do.``, which set a form apart from the one before it

    def next_word(self):
        self.of_word = []

    def write_out(self, printed):
        printed = " ".join(printed.split()).rstrip(" ,;")
        meaning, _, base = write_out_idem(printed, self.last, self.base)
        if meaning.strip():
            self.of_word.append(meaning)
            self.last = "; ".join(self.of_word)
        if DITTO.search(printed):
            self.compared.add(meaning)
        elif base != self.base:
            self.base = self.last
        return meaning

    @contextmanager
    def within(self, meaning):
        """A passage that stands behind a word with this meaning, such as the loans from it."""
        before = self.last, self.base
        self.last = self.base = meaning
        yield
        self.last, self.base = before


class Scope(NamedTuple):
    """One line of meaning-scopes.csv: the words of a language that have a meaning."""

    meaning: str  # how it begins
    words: str | frozenset  # as printed, or ALL
    passed_on: bool  # whether the languages after this one can have it too

    def covers(self, form):
        return self.words == ALL or re.sub("<[^>]+>", "", form).strip(" -.,;") in self.words


def scopes():
    """{(entry, language): its scopes} from the table."""
    table = {}
    with SCOPES.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            words = row["Words"] if row["Words"] == ALL else frozenset(word.strip() for word in row["Words"].split(","))
            scope = Scope(row["Meaning"], words, row["Passed_On"] == "yes")
            table.setdefault((row["Entry_ID"], row["Language_ID"]), []).append(scope)
    return table
