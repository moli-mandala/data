"""How alike two spellings are, which entry a cross-reference means, and which entries are one word."""
import re
import unicodedata
from collections import defaultdict
from functools import cache

import headwords

VOWELS = {'a': 'a', 'á': 'a', 'i': 'i', 'í': 'i', 'u': 'u', 'ú': 'u', 'e': 'e', 'ai': 'e', 'o': 'o', 'au': 'o'}
NEAR_VOWELS = {frozenset(pair) for pair in ('ie', 'uo', 'ai', 'au', 'ae', 'ao')}
CLASSES = {}
for row in ('k kh g gh', 'ch chh j jh', 'ṭ ṭh ḍ ḍh', 't th d dh', 'p ph b bh'):
    for n, letter in enumerate(row.split()):
        CLASSES[letter] = (row, n // 2, n % 2)          # place, voice, breath
NASALS = {'n', 'ṉ', 'ṇ', 'n̄g', 'ñ'}
LIQUIDS = {'r', 'ṛ', 'l'}
CLOSE = {frozenset(pair): cost for *pair, cost in (
    ('w', 'v', 0), ('w', 'b', .25), ('v', 'b', .25), ('w', 'bh', .4), ('w', 'm', .5), ('b', 'm', .5), ('s', 'sh', .1), ('s', 'h', .4), ('s', 'chh', .4), ('sh', 'chh', .4),
    ('j', 'z', .1), ('j', 'y', .4), ('g', 'n̄g', .3), ('ph', 'f', .1), ('kh', 'q', .3), ('k', 'q', .1), ('ṛ', 'ḍ', .2), ('ṛ', 'ḍh', .4), ('ṛ', 'ṭ', .5),
    ('ṛ', 'ṉ', .6), ('l', 'n', .6), ('w', 'u', .3), ('w', 'o', .3), ('y', 'i', .2), ('y', 'e', .3), ('m', 'n', .5), ('m', 'ṇ', .3), ('n', 'ṇ', .1))}


@cache
def letters(roman):
    """The letters of a spelling, each with 2 behind it if it is written double."""
    out, j, text = [], 0, re.sub(r"[·'’\s-]", '', roman.lower())
    text = re.sub(r'(?:n̄|ṇ|n(?=g))g+', 'ṇg', text)
    while j < len(text):
        piece = headwords.pieces(text, j)[0]
        j += len(piece)
        piece, double = headwords.single(piece)
        if out and piece == out[-1][0] and piece not in VOWELS:
            double, _ = True, out.pop()
        out.append((piece, double))
    return tuple(out)


@cache
def swap(a, b):
    if a == b:
        return 0
    if a in VOWELS and b in VOWELS:
        return .15 if VOWELS[a] == VOWELS[b] else .35 if frozenset((VOWELS[a], VOWELS[b])) in NEAR_VOWELS else .5
    if a in NASALS and b in NASALS:
        return .1
    if a in LIQUIDS and b in LIQUIDS:
        return .3
    if a in CLASSES and b in CLASSES:
        (p, v, h), (q, w, g) = CLASSES[a], CLASSES[b]
        dental = {p[0], q[0]} == {'t', 'ṭ'}
        if p == q or dental:
            return .4 * dental + .4 * (v != w) + .25 * (h != g)
    return CLOSE.get(frozenset((a, b)), 1)


@cache
def drop(letter):
    return {'a': .25, 'ṇ': .3, 'h': .4, 'y': .5}.get(letter, .4 if letter in VOWELS else 1)


@cache
def apart(one, other):
    """How far two spellings are from each other, 0 to about 1, by letters that differ out of all letters."""
    return measure(letters(one), letters(other), 9)


def measure(a, b, limit):
    """`apart` for two lists of letters; it gives up when the distance is sure to be above the limit."""
    size, row = max(len(a), len(b), 1), [0.0]
    if abs(len(a) - len(b)) * drop('a') > limit * size:     # no letter is cheaper to drop than an a
        return 9
    for letter, _ in b:
        row.append(row[-1] + drop(letter))
    for x, xx in a:
        new = [row[0] + drop(x)]
        for j, (y, yy) in enumerate(b):
            new.append(min(row[j] + swap(x, y) + .1 * (xx != yy), row[j + 1] + drop(x), new[j] + drop(y)))
        row = new
        if min(row) > limit * size:
            return 9
    return row[-1] / size


# ---------------------------------------------------------------- the words that a cross-reference names

SPLIT = re.compile(r'\s*(?:[,;&]|\.(?=\s)|\bor\b|\band\b)\s*')
NEAREST = .2                    # how far a name may be from the entry it means, when only a folded spelling agrees


def names(reference):
    """The words of a reference one by one: `Thuhar, Thohar in Dandá thuhar` is Thuhar and Thohar."""
    parts = (re.split(r' (?:in|under) ', part)[0].strip(' .()') for part in SPLIT.split(reference))
    return [part for part in parts if part]


def exact(name):
    return re.sub(r"[·'’-]", '', name.lower()).strip(' .')


def joined(name):
    return exact(name).replace('v', 'w').replace(' ', '')


def folded(name):
    """Without accents, double letters and the difference between n, ṇ and ṉ."""
    bare = unicodedata.normalize('NFC', re.sub('\u0301', '', unicodedata.normalize('NFD', joined(name).replace('n̄', 'n'))))
    return re.sub(r'(.)\1', r'\1', re.sub('[ṇṉ]', 'n', bare))


def bare(name):
    text = unicodedata.normalize('NFD', folded(name)).encode('ascii', 'ignore').decode()
    return text.replace('mh', 'm').replace('nh', 'n')


def skeleton(name):
    """The consonants of a name, without the nasals and without voice and breath."""
    return ''.join(CLASSES[letter][0][0] if letter in CLASSES else 'r' if letter in LIQUIDS else letter[0]
                   for letter, _ in letters(name.replace('f', 'ph')) if letter not in VOWELS and letter not in NASALS and letter not in 'hywvm')


LEVELS = (exact, joined, folded, bare)


class Index:
    """Finds the entries that a name means, by ever looser spellings."""

    def __init__(self, items):
        self.levels = [defaultdict(list) for _ in LEVELS]
        self.initials = defaultdict(list)
        for item in items:
            for level, spell in zip(self.levels, LEVELS):
                level[spell(item.roman)].append(item)
            self.initials[bare(item.roman)[:1]].append((skeleton(item.roman), item))

    def find(self, name, but=()):
        """The entries of the first level that has any; `but` are the entries that hold the reference."""
        for n, (level, spell) in enumerate(zip(self.levels, LEVELS)):
            found = [item for item in level.get(spell(name), ()) if item not in but]
            if n > 1:
                found = nearest(name, found, NEAREST)
            if found:
                return found
        return []

    def guess(self, name, but, limit, suits=lambda item: True):
        """The nearest entries of the same first letter, for a name that no entry is spelled like."""
        bones = skeleton(name)
        near = [item for consonants, item in self.initials[bare(name)[:1]]
                if (consonants[:2] == bones[:2] or consonants[-2:] == bones[-2:]) and item not in but and
                measure(letters(name), letters(item.roman), limit) <= limit]
        return nearest(name, [item for item in near if suits(item)], limit)


def nearest(name, items, limit):
    distances = [(measure(letters(name), letters(item.roman), limit), item) for item in items]
    least = min((distance for distance, _ in distances), default=1)
    return [item for distance, item in distances if distance == least <= limit]
