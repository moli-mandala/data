"""‹˚X›: McGregor's abbreviation for a word that shares its beginning with the headword or with the word printed before it.

After ‹चित्र-लेखक›, ‹˚लेखन› is चित्र-लेखन: X takes the place of a last member that it resembles.  After ‹त्रिशूल›, ‹˚धारी› is
त्रिशूलधारी: a member unlike the last one is added.  Vowels do the same: ‹चित्रांकन, ˚आंकित› is चित्रांकित, ‹शिल्प, ˚ई› शिल्पी.
"""
from __future__ import annotations

import re
import unicodedata as U

N = lambda s: U.normalize("NFC", s)
D = lambda s: U.normalize("NFD", s)
SIGN = dict(zip("अआइईउऊऋएऐओऔ", ("", "ा", "ि", "ी", "ु", "ू", "ृ", "े", "ै", "ो", "ौ")))
SIGNS = "ािीुूृेैोौ"
AKSHARA = re.compile("[क-ह]\u093c?(?:\u094d[क-ह]\u093c?)*\u094d?[ा-ौृ]?[ंँः]*|[अ-औ][ंँः]*")
# endings that belong to the whole word before them
ENDING = re.compile("(?:ता|त्व|पन|पना|गी|क|त्मक|र्थक|ना|नी)$")
# last members that belong together although only their first consonant agrees
FAMILY = tuple(re.compile(f"(?:{x})$") for x in (
    "कर|कार|कारी|कारक|कारिणी|कारिता|कृत|कृति|कृत्य|करण|कर्ता|कर्त्री|कर्म|कार्य|कारण|कर्तार|क्रिया", "ग|गत|गति|गम्य|गमन|गामी|गामिनी|गामिता",
    "द|दा|दान|दाता|दात्री|दायक|दायी|दायिनी|दायिता|दायित्व", "धर|धार|धारी|धारक|धारण|धि|धारिणी", "वान|वान्|वती|वंत|वंती|वत्ता|वत्", "मान|मान्|मती|मंत|मत्ता",
    "वाचक|वाची|वाच्य|वचन", "वाहक|वाही|वाहन|वह"))
SMALL = re.compile("(?:से|में|को|पर|का|की|के|सहित|करके|कर)$")
# what the rules get wrong, by the words themselves: (the word before, X) -> the word
OWN = {
    ("आन-बान", "शान"): "आन-शान", ("उत्तर-दान", "पूर्ण"): "उत्तरदायित्वपूर्ण", ("कंबुकंठ", "धर"): "कंबु-धर", ("चश्मदीद", "ई"): "चश्मदीद गवाही", ("जटा-जूट", "धारी"): "जटा-धारी",
    ("महेश", "श्वर"): "महेश्वर", ("महेश", "श्वरी"): "महेश्वरी", ("लंकेश", "वर"): "लंकेश्वर", ("हृदयेश", "वर"): "हृदयेश्वर", ("हृदयेश", "वरी"): "हृदयेश्वरी",
    ("दूरागत", "ईकृत"): "दूरीकृत", ("दूरागत", "ईभूत"): "दूरीभूत", ("दूधाधारी", "आहारी"): "दूधाहारी", ("पील-बान", "वान"): "पीलवान", ("प्राण-दाता", "त्री"): "प्राण-दात्री",
    ("शल्य-चिकित्सक", "विज्ञान"): "शल्य-विज्ञान", ("समुद्र-फेन", "वर्ती"): "समुद्रवर्ती", ("सिंहासन", "आसीन"): "सिंहासनासीन",
    ("जीवन्मुक्त", "मुक्ति"): "जीवन्मुक्ति",
}


def bones(word: str) -> str:
    return re.sub("[^क-ह]", "", D(word))


def base(items: list[tuple[int, str]]) -> tuple[int, str]:
    """(number, form) of the word that ‹˚X› leans on, among those printed in full before it: the last one, without the verb of a phrase
    (then the number is -1, unless the word is also printed by itself)."""
    if not items:
        return -1, ""
    at, last = items[-1]
    last = re.sub(r"\s*\([^)]*\)", "", last).strip()
    words = last.split()
    if len(words) < 2 or "," in last:
        return at, last
    single = next((x for x in reversed(items[:-1]) if " " not in x[1] and x[1] in words), None)
    if single:
        return single
    return (-1, words[0]) if words[-1].endswith("ना") or SMALL.match(words[-1]) else (at, last)


def cut(first: str, member: str) -> int:
    """Where the first member ends in ‹first›, a word with the headword's beginning ``member``: -1 if it does not begin like that."""
    a, b = D(first), D(member).strip("-")
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    while 0 < n < len(a) and a[n] in "\u093c":
        n -= 1
    return n if n and bones(a[:n]) == bones(b) else -1


def with_consonant(head: str, word: str, rest: str) -> tuple[str, str]:
    """(word + X, or X in place of the last member; the rule that decided)."""
    w, x = D(word), D(rest)
    if ENDING.match(rest):
        return w + x, "ending"
    begin = max(cut(w, head), 1)
    places = [m.start() for m in AKSHARA.finditer(w) if m.start() >= begin]
    want = bones(x)
    if len(want) > 1:
        for p in reversed(places):
            if bones(w[p:]).startswith(want[:2]):
                return w[:p] + x, "same root"
    for family in FAMILY:
        if family.match(rest):
            for p in range(begin, len(w)):             # also inside a cluster: ज्योतिष्मान, ˚मती
                if family.match(N(w[p:])):
                    return w[:p] + x, "same family"
    last = w.rfind("-") + 1 or (begin if cut(w, head) > 0 else 0)
    if last and w[last:last + 1] and bones(w[last:])[:1] == want[:1] and w[last] in x[0]:
        return w[:last] + x, "same first consonant"
    return w + x, "added"


def with_vowel(head: str, word: str, rest: str) -> tuple[str, str]:
    w, x = D(word), D(rest)
    sign, tail = SIGN[x[0]], x[1:]
    begin = max(cut(w, head), 1)
    follow = re.match("([ंँ]?)([क-ह])", tail)
    if follow:                                        # the same vowel before the same consonant
        for p in range(len(w) - 1, begin - 1, -1):
            piece = w[p:]
            if sign and piece.startswith(sign + follow[0]) or not sign and re.match("[क-ह]\u093c?$", w[max(0, p - 1):p]) and piece.startswith(follow[0]) and (follow[1] or tail.startswith("कता")):
                return w[:p] + sign + tail, "same root"
    if rest.startswith("इका") and w.endswith("क"):
        return w[:-1] + sign + tail, "ka"
    if w[-1] in SIGNS:
        if w[-1] in "ुू" and x[0] == "ई" or w[-1] in "ीृैौ" and sign:
            return (w[:-1] + sign + tail, "vowel dropped") if w[-1] == "ी" and x[0] in "इई" else (w + x, "vowel kept")
        w = w[:-1]
    elif w.endswith("\u094d"):
        w = w[:-1]
    if not sign and len(bones(tail)) > 1 and not re.match("(?:नीय|कता|निक)", tail):          # करतल + अमलक
        sign = "ा"
    return w + sign + tail, "added"


# the rules after which the new word is made from the word before it, not from the headword
ON_WORD = {"added", "ending", "ka", "vowel kept", "vowel dropped"}


def full(head: str, word: str, rest: str) -> tuple[str, str]:
    """(the word for ‹˚rest› after ``word``, under the headword ``head``; the rule that made it)."""
    dash = "-" if rest.lstrip(". ").startswith("-") else ""
    x = rest.strip("-. ")
    word = (word or head).strip("-")
    if (word, x) in OWN:
        return OWN[word, x], "own"
    if " " in x:                                      # ‹˚इया पावड़ी›
        first, more = x.split(" ", 1)
        made, why = full(head, word, dash + first)
        return f"{made} {more}", why
    if x[:1] in SIGN:
        made, why = with_vowel(head, word, x)
    else:
        made, why = with_consonant(head, word, x)
        if why == "added" and dash and not D(word).endswith("\u094d"):           # धनुर् + ˚-धारी is one word
            made = D(word) + "-" + D(x)
        elif dash and why != "ending" and made[:-len(D(x))][-1:] not in "-\u094d":
            made = made[:-len(D(x))] + "-" + D(x)
    return N(made), why
