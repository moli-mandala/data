"""Compare spellings, complete shortened ones, and find the words that Platts's references name."""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from functools import lru_cache

import spelling
from scripts import distance


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def loose(form: str) -> str:
    """A cleaned roman form without what Platts writes one way here and another way there."""
    return re.sub(r"[\s\-ʼʻ]", "", form)


FOLD = [("ḥ", "h"), ("t̤", "t"), ("s̤", "s"), ("ṣ", "s"), ("ẓ", "z"), ("z̤", "z"), ("ẕ", "z"), ("ě", "e"), ("ǒ", "o"),
        ("ḵẖ", "kh"), ("ẉ", ""), ("r̤i", "ri"), ("ṅ", "n"), ("ṇ", "n"), ("ñ", "n"), ("ṉ", "n"), ("ś", "sh"), ("v", "w")]
FOLD = [(nfc(a), b) for a, b in FOLD]


@lru_cache(maxsize=None)
def fold(form: str) -> str:
    """``loose`` without the marks that only tell letters of the Arabic or Indian scripts apart."""
    form = loose(form)
    for a, b in FOLD:
        form = form.replace(a, b)
    return form


SPELLED = [(nfc(a), b) for a, b in [("ě", "e"), ("ǒ", "o"), ("ẉ", ""), ("v", "w"), ("ṇ", "n")]]


def same_letters(one: str, other: str) -> bool:
    """Whether two forms differ only in how Platts writes one sound: bhāwī and bhāvī, kāṅdh and kāndh, not faṣd and fasād."""
    def key(form):
        form = loose(form)
        for a, b in SPELLED:
            form = form.replace(a, b)
        return re.sub(r"[ṅñṉ](?=[^\Waāiīuūeo])", "n", form)
    return key(one) == key(other)


def bare(form: str) -> str:
    """``fold`` without any mark or doubled letter: for a reference in which DSAL or Platts lost one."""
    text = unicodedata.normalize("NFD", fold(form))
    return re.sub(r"(.)\1+", r"\1", "".join(ch for ch in text if not unicodedata.combining(ch)))


def contained(form: str, head: str) -> float:
    """How much of a headword stands at the beginning of a compound, or of one of its words: 0 to 1."""
    head, best = fold(head), 0.0
    for place, part in enumerate((form, *re.split(r"[\s-]+", form)[1:])):
        same = 0 if place == 0 else -0.01
        for a, b in zip(fold(part), head):
            if a != b:
                break
            same += 1
        best = max(best, same / len(head) if head else 0)
    return best


PLACES = {**dict.fromkeys("kqxgɣ", "k"), **dict.fromkeys("cjzź", "c"), **dict.fromkeys("ṭḍtd", "t"),
          **dict.fromkeys("pbf", "p"), **dict.fromkeys("sś", "s"), **dict.fromkeys("nmṇñŋ", "n"), "r": "r", "l": "r"}
# sounds that turn up as different consonants in spellings of one word: kīrā and kīṛā, bekh and bhesh …
CHANGES = [("kṣ", ("k", "c")), ("kś", ("k", "c")), ("mb", ("p", "n")), ("tri", ("tr", "t")), ("jñ", ("cn", "k")), ("ty", ("t", "c")),
           ("dy", ("t", "c")), ("ṣ", ("s", "k")), ("ṛ", ("r", "t")), ("v", ("p", "")), ("y", ("", "c"))]


@lru_cache(maxsize=None)
def skeletons(house: str) -> tuple[str, ...]:
    """The consonants of a converted form by place of articulation, in each way they may turn up.

    Vowels, h, aspiration and a nasal before another consonant are left out.
    """
    text = unicodedata.normalize("NFD", house.casefold())
    text = re.sub("[ʰhḣʿʼ -]", "", nfc(re.sub("[\u0303\u0304\u0306]", "", text)))
    texts = [text]
    for sound, others in CHANGES:
        if sound in text:
            texts = [x.replace(sound, other) for x in texts for other in others]
    out = []
    for x in texts:
        x = "".join(PLACES.get(ch, "") for ch in x)
        x = re.sub(r"n+(?=[kctps])", "", x)
        out.append(re.sub(r"(.)\1+", r"\1", x))
    return tuple(dict.fromkeys(out))


def steps(one: str, other: str) -> int:
    """Letters to take out or put in to get from one skeleton to the other."""
    row = list(range(len(other) + 1))
    for i, a in enumerate(one, 1):
        last, row[0] = row[0], i
        for j, b in enumerate(other, 1):
            last, row[j] = row[j], last if a == b else 1 + min(row[j], row[j - 1])
    return row[-1]


def alike(one: str, other: str) -> bool:
    """Whether two converted forms can be spellings of one word, rather than two words of one meaning."""
    for a in skeletons(one):
        for b in skeletons(other):
            if a == b or a and b and steps(a, b) / (len(a) + len(b)) <= 0.2:
                return True
    return False


# ---------------------------------------------------------------------------- shortened alternates

def likeness(one: str, other: str) -> float:
    one, other = fold(one), fold(other)
    return 1 - distance(one, other) / max(len(one), len(other), 1)


def guise(form: str) -> str:
    """A form without what often differs between two forms of one word that ``alike`` keeps apart."""
    form = re.sub("j-?ñ|jn|jŋ|gg?y", "gy", nfc(form))                       # jña, said gya
    form = re.sub(r"gya$|(?<=a)g$", "gy", form)                             # sarvag
    form = re.sub(r"-?([vm])(?:ānt?|ant[āī]?|at[āī]?|aṇṭ)$", r"\1at", form)    # -vān, -vat, -vant
    form = form.replace("ḣ", "s").replace(nfc("sĩh"), "siŋgʰ")
    form = re.sub(r"(?<=[^aāiīuūeo]{2}a)h$", "s", form)                     # antaḥ, antas
    form = re.sub("^[ṣś]a[ḍṭṇ]$", "ṣaḍ", form)                              # ṣaḍ-, ṣaṭ-, ṣaṇ- 'six'
    form = unicodedata.normalize("NFD", form)
    return nfc(re.sub("([aiueo][\u0304\u0306]?)\u0303$", r"\1n", form))    # jahā̃, jahān


# verbs that take each other's place after a noun: ārām karnā, ārām lenā
VERBS = frozenset(map(nfc, """karnā honā jānā ānā lānā lenā denā ḍālnā paṛnā rahnā rakʰnā kʰānā calnā mārnā lagānā lagnā baiṭʰnā
    uṛānā pānā uṭʰnā uṭʰānā bʰarnā kahnā""".split()))


def same_part(one: str, other: str) -> bool:
    """Whether two parts of compounds are forms of one word: kārak and kārī, not karnā and lenā."""
    def bare_vowels(form):
        return "".join(c for c in unicodedata.normalize("NFD", loose(form)) if c not in "\u0303\u0304\u0306")
    if bare_vowels(one) == bare_vowels(other):
        return True
    if one in VERBS and other in VERBS:
        return False
    like, verbs = likeness(one, other), one.endswith("nā") and other.endswith("nā")
    for a in skeletons(one):
        for b in skeletons(other):
            if a and (a == b and like >= 0.5 or b and a[0] == b[0] and like >= (0.75 if verbs else 0.6)):
                return True
    return False


def kin(one: str, other: str, vulgar: bool = False, headword: bool = False) -> bool:
    """Whether two forms are the same word; ``vulgar``: the source calls the second a vulgar or corrupt form.

    Compounds with the same number of parts are compared part by part, so that a long first part that they share
    does not make two different words look alike.  In a headword a part is often a short prefix (pra- and par-),
    so there the whole forms count as well.
    """
    def same(a, b):
        return same_part(a, b) or same_part(guise(a), guise(b)) or vulgar and likeness(a, b) >= 0.6
    first, second = re.split(r"[- ]", one), re.split(r"[- ]", other)
    if len(first) == len(second) > 1:
        if all(a == b or same(a, b) for a, b in zip(first, second)):
            return True
        if headword and not {first[-1], second[-1]} <= VERBS and alike(one, other) and likeness(one, other) >= 0.6:
            return True
    elif len(first) == len(second) == 1:
        if alike(one, other) or same(one, other):
            return True
    elif set(first) <= set(second) or set(second) <= set(first) or alike(one, other) and likeness(one, other) >= 0.55 or same(one, other):
        return True
    a, b = loose(guise(one)), loose(guise(other))
    return a == b or min(len(a), len(b)) > 4 and abs(len(a) - len(b)) == 1 and distance(a, b) == 1


def onset(form: str) -> str:
    """The consonant that a form begins with, "" for a vowel."""
    match = re.match(r"kh|gh|[ćc]h|jh|[ṭtḍdpb]h|sh|[^aeiou]", fold(unicodedata.normalize("NFC", form)))
    return match.group() if match and not re.match("[āīūṛ]", form) else ""


def complete(first: str, other: str) -> str:
    """The whole of an alternate that repeats only the end: "āg-lagnā or lag-jānā" → āg-lag-jānā.

    ``first`` is the compound printed in full.  With a hyphen before it ("-zana") the alternate is an end in any case.
    """
    if other.startswith("-"):
        other = other[1:]
        starts = [m.end() for m in re.finditer(r"[ \-]", first)]
        return first[:max(starts, key=lambda at: likeness(first[at:], other))] + other if starts else other
    a, b = first.split(" "), other.split(" ")
    begins = fold(re.split(r"[ \-]", first)[0])
    if len(begins) > 1 and fold(other).startswith(begins[:max(2, len(begins) - 1)]):
        return other
    if len(a) > 1 and len(a) == len(b) and a[-1].endswith("nā") and b[-1].endswith("nā"):
        if a[-1] != b[-1]:                                  # "pāṅw ukhaṛnā or ukhaṛ jānā", "ḥisāb-par ćaṛhānā or darj karnā"
            return " ".join(a[:-1] + b) if likeness(a[0], b[0]) < .5 else other
        one, two = " ".join(a[:-1]), " ".join(b[:-1])       # "āg-bagūla honā or babūlā honā", "hāth-bāṅdhe rahnā or khaṛe rahnā"
        last = one[max(one.rfind(" "), one.rfind("-")) + 1:]
        if len(re.split("[ -]", two)) < len(re.split("[ -]", one)):
            return f"{one[:-len(last)] if onset(last) == onset(two) else one + ' '}{two} {a[-1]}"
        return other
    if len(b) < len(a):
        return " ".join(a[:-len(b)] + b)
    if len(a) > 1 or len(b) > 1 or begins in fold(other):   # "pār-wār or wār-pār", "ʻiwaẓ-meṅ or ba-ʻiwaẓ"
        return other
    a, b = first.split("-"), other.split("-")
    if len(a) > 1 and (a[-1].endswith("nā") and b[0] == a[-1][:-2] or other == f"{a[-1]}-ke"):          # "ḵẖāṣ-kar or kar-ke"
        return "-".join(a[:-1] + b)
    end = "-".join(a[-len(b):])
    if len(b) < len(a) and (likeness(end, other) >= likeness(first, other) or onset(first) != onset(other) and likeness(first, other) < .4):
        return "-".join(a[:-len(b)] + b)                    # "akshay-vaṭ or br̤iksh", but not "gr̤iha-stha, vulg. girhast"
    return other


# ------------------------------------------------------------------------------------------- index

class Index:
    """Headwords and compounds by their spellings.

    ``add`` takes any object; ``find`` gives the objects that have a spelling, the exact form first.
    """

    def __init__(self):
        self.tables = [defaultdict(list) for _ in range(3)]
        self.bare = defaultdict(list)
        self.scripts = defaultdict(list)

    def add(self, item, form: str, scripts=()) -> None:
        for table, key in zip((*self.tables, self.bare), (form, loose(form), fold(form), bare(form))):
            if item not in table[key]:
                table[key].append(item)
        for text in scripts:
            key = script_key(text)
            if key and item not in self.scripts[key]:
                self.scripts[key].append(item)

    def find(self, form: str, scripts=(), without=()) -> list:
        form = spelling.roman(form) if form else ""
        for table, key in zip(self.tables, (form, loose(form), fold(form))):
            found = [item for item in table.get(key, ()) if item not in without] if key else []
            if found:
                closer = [i for i in found if any(i in self.scripts.get(script_key(t), ()) for t in scripts if t)]
                return closer or found
        if not form:
            for text in scripts:
                found = [i for i in self.scripts.get(script_key(text), ()) if i not in without] if text else []
                if found:
                    return found
        return []


    def exactly(self, form: str) -> list:
        """Items with this spelling, hyphens and hamza aside."""
        return self.tables[1].get(loose(form), [])

    def nearest(self, form: str, without=()) -> list:
        """Items whose spelling differs from ``form`` in marks and doubled letters only."""
        key = bare(spelling.roman(form)) if form else ""
        return [item for item in self.bare.get(key, ()) if item not in without] if len(key) > 3 else []


LETTER = str.maketrans({"ٿ": "ٹ", "ڐ": "ڈ", "ڙ": "ڑ", "ك": "ک", "ى": "ی", "ي": "ی", "ہ": "ه", "ھ": "ه", "ـ": ""})


def script_key(text: str) -> str:
    return re.sub(r"[\s\-‐.,;:ًٌٍَُِّْ]", "", nfc(text).translate(LETTER))
