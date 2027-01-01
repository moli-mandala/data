"""Write out the forms that Turner shortens with ``°``, which stands for letters of the form before it.

``kolhā, °lā`` is kolā, ``ugālnā, ugār°`` is ugārnā, ``kalyapāla-, °yāp°`` is kalyāpāla- and ``korā, k° lugā``
is korā lugā. The letters that he prints are laid over the form before so that they differ least from the
part they replace. ``text-corrections.csv`` has the full spelling where that goes wrong.
"""

import re
import unicodedata

# a letter with its marks; an aspirate such as ``gh`` counts as one, but ``r̥h`` is two
_LETTER = re.compile(r"(?:<(?P<tag>\w+)>.*?</(?P=tag)>|[kgcjtdpbnmlr](?!\u0325)[\u0300-\u036f]*(?:h|{h})|.)[\u0300-\u036f]*")
_VOWELS = set("aeiouəɔεʌɪɛœᵃᵉⁱᵒᵘʸᵊ")
_KINDRED = [set("rlntd"), set("sh")]  # sounds that take each other's place more often than others
_SUFFIX = re.compile(r"([aiu])([kgytd])\u0301?'?[ai][\u0304\u0306]*")
_ACUTE = "\u0301"


def _letters(form):
    return [match[0] for match in _LETTER.finditer(unicodedata.normalize("NFD", form))]


def _plain(letter):
    return unicodedata.normalize("NFD", re.sub("<[^>]+>", "", letter))[:1]


def _is_vowel(letter):
    return _plain(letter) in _VOWELS


def _is_aspirate(letter):
    return len(letter) > 1 and "h" in letter[1:] and "<" not in letter


def _is_accented(letter):
    return _ACUTE in letter and (_is_vowel(letter) or "\u0325" in letter)


def _unaccented(letters):
    return [letter.replace(_ACUTE, "") if _is_accented(letter) else letter for letter in letters]


def _distance(a, b):
    """How different two letters are."""
    if a == b:
        return 0
    if _plain(a) == _plain(b):
        return 0.2
    if any(sounds >= {_plain(a), _plain(b)} for sounds in _KINDRED) or "h" in (a, b) and (
            _is_aspirate(a) or _is_aspirate(b)):
        return 0.65
    return 2 if _is_vowel(a) != _is_vowel(b) else 0.6 if _is_vowel(a) else 0.8


def _change(old, new, added):
    """What it costs to turn one row of letters into the other; ``added`` is the price of one more letter."""
    row = [added * place for place in range(len(new) + 1)]
    for letter in old:
        before, row = row, [row[0] + 0.8]
        for place, other in enumerate(new, 1):
            row.append(min(before[place - 1] + _distance(letter, other), before[place] + 0.8, row[-1] + added))
    return row[-1]


def _edge(old, new):
    """The price of putting the outermost printed letter in the place of another one."""
    if old == new:
        return 0
    if _plain(old) == _plain(new):
        return 0.8 if _is_aspirate(old) != _is_aspirate(new) else 0.4 if _is_vowel(new) else 0.2
    if new == "h" and _is_aspirate(old):
        return 0.2
    if _is_vowel(old) and _is_vowel(new):
        return 1.1
    # a consonant takes the place of another one only where the form does not have the same
    return 5 + _distance(old, new)


def _cheapest(prices):
    """The place with the lowest price; of equals the last one."""
    return min(prices, key=lambda item: (round(item[1], 3), -item[0]), default=(None,))[0]


def _joined(kept, printed, after=()):
    """One word has one accent: ``udumbára-, udú°`` is udúmbara-."""
    if any(map(_is_accented, printed)):
        kept, after = _unaccented(kept), _unaccented(after)
    return unicodedata.normalize("NFC", "".join([*kept, *printed, *after]))


def _stem(new, old):
    """What a suffix such as ``°aka-`` is added to: vihār(a)- keeps its stem, ``-aga-`` gives way to it."""
    suffix = _SUFFIX.fullmatch("".join(_unaccented(new)))
    if not suffix or suffix[2] in "td" or not _is_vowel(old[-1]):
        return None
    there = _SUFFIX.fullmatch("".join(_unaccented(old[-3:])))
    alike = [*map(_plain, old[-3:])] == [*map(_plain, new)]
    stem = old[:-3] if alike or there and (there[2] in "kg" or suffix[2] == "y") else old[:-1]
    glide = {"i": "iy", "u": "uv"}.get(suffix[1])
    while glide and (stem[-1:] == [suffix[1]] or "".join(stem[-2:]) == glide):  # ``lōkiya-, °ika-`` is lōkika-
        stem = stem[:-1]
    return stem


def _end(end, form):
    """``°lā`` after ``kolhā``."""
    new, old = _letters(end), _letters(form)
    if stem := _stem(new, old):
        return _joined(stem, new)
    if end in ("ka", "ga", "ya", "kā") and _is_vowel(old[-1]) and _plain((["", *old])[-2]) != end[0]:
        return _joined(_unaccented(old), new)
    prices = []
    for place in range(min(1, len(old) - 1), len(old)):
        price = _change(old[place + 1:], new[1:], 0.6)
        price += 0.9 if _plain(old[place]) + _plain(new[0]) in ("uw", "wu", "uv", "vu") else _edge(old[place], new[0])
        if not _is_vowel(new[0]) and _plain("".join(old[place + 1:])) == _plain(old[place]) != _plain("".join(new[1:])):
            price += 1  # ``ēkatta-, °tatā-`` is ēkattatā-: a double consonant stays whole
        prices.append((place, price))
    place = _cheapest(prices)
    if new[0] == "h" and _is_aspirate(old[place]):  # ``panhī, °hiyā`` is panhiyā
        return _joined([*old[:place], old[place].replace("h", "")], new)
    return _joined(old[:place], new)


def _beginning(start, form):
    """``ugār°`` after ``ugālnā``."""
    new, old = _letters(start), _letters(form)
    place = _cheapest([
        (place, _edge(old[place], new[-1]) + _change(old[:place], new[:-1], 1))
        for place in range(max(1, len(old) - 1))
    ])
    rest = old[place + 1:]
    if _is_aspirate(old[place]) and not _is_aspirate(new[-1]) and _plain(old[place]) == _plain(new[-1]):
        aspirated = _joined((), new, ["h", *rest])  # ``ac̣hī́, ãc̣°`` is ãc̣hī́
        if aspirated != form:
            return aspirated
    return _joined((), new, rest)


def _middle(middle, form):
    """``°yāp°`` after ``kalyapāla``."""
    new, old = _letters(middle), _letters(form)
    place = _cheapest([
        (place, sum(map(_distance, old[place:], new))) for place in range(1, len(old) - len(new) + 1)])
    return None if place is None else _joined(old[:place], new, old[place + len(new):])


def _word(short, form):
    if short.startswith("°") and short.endswith("°"):
        return _middle(short.strip("°"), form) or short
    if short.startswith("°"):
        return _end(short[1:], form)
    return _beginning(short[:-1], form)


def written_out(short, form):
    """The full spelling of a shortened form; one that is not shortened comes back as it is."""
    short, words = re.sub("^°-", "°", short), re.findall("[^ -]+", form)
    if not words or not short.strip("°"):
        return short
    parts = re.split("([ -])", short)
    if len(parts) == 1:
        return _word(short, form.strip(" -")) if "°" in short else short
    for number, part in enumerate(parts):
        if re.fullmatch(r"\w[\u0300-\u036f]*h?°", unicodedata.normalize("NFD", part)):  # ``k° lugā``
            parts[number] = next((word for word in words if word.startswith(part[:-1])), words[0])
        elif part.strip("°") != part and part != "°":
            same_place = len(parts) == 2 * len(words) - 1
            parts[number] = _word(part, words[number // 2 if same_place else -1 if number else 0])
    return "".join(parts)
