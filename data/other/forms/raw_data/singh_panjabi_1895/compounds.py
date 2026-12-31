"""The compounds and phrases that stand under a headword, each written out in full.

The book joins alternatives and leaves out what they share: `akál maut or mirt` is akál maut and akál mirt.
"""
import csv
import re
import unicodedata
from functools import cache
from pathlib import Path

import relate

READINGS = Path(__file__).parent / 'compound-readings.csv'
SPLIT = re.compile(r'\s*(?:[,;&]|\.(?=\s)|\bor\b|\band\b)\s*')


def plain(text):
    """The bare letters of a spelling."""
    return ''.join(ch for ch in unicodedata.normalize('NFD', text.lower()) if ch.isalpha() or ch == ' ')


def stem(head):
    head = plain(head)
    short = re.sub(r'(?:[aeiou]+n?|n)$', '', head)
    return short if len(short) > 2 else head


def holds(words, heads):
    """Whether a compound has the headword, or a form of it, in it."""
    text = plain(words)
    return any(stem(head) in text or any(relate.apart(word, head) <= .2 for word in words.split()) for head in heads)


def infinitive(verb, word):
    """Whether `word` is the infinitive of the verb form before it: charh, charhṉí; ṭuṭ, ṭuṭṭṉá; kaṭṭí, kaṭṭṉá."""
    verb, word = (re.sub(r'(.)\1', r'\1', plain(text)) for text in (verb, word))
    return any(re.fullmatch(re.escape(form) + '[ua]?n(?:a|e|i)', word) for form in {verb, re.sub(r'(?<=..)(?:ne|e|i)$', '', verb)})


def tail(base, new):
    """Put `new` in the place of the last member of a one-word compound: bágbáṉ, váṉ -> bágváṉ."""
    if '-' in base:
        return base[:base.rindex('-') + 1] + new
    starts = [k for k in range(2, len(base) - 1) if unicodedata.combining(base[k]) == 0]
    if not starts:
        return new
    best = min(starts, key=lambda k: (round(relate.apart(base[k:], new), 2), k))
    return base[:best] + new


@cache
def readings():
    with READINGS.open(encoding='utf-8', newline='') as handle:
        return {(row['entry'], row['words']): row['read_as'].split(' | ') if row['read_as'] else [] for row in csv.DictReader(handle)}


def alternates(words, heads, entry=''):
    """The compounds that one run names, in the order of the book."""
    if (entry, words) in readings():
        return readings()[entry, words]
    parts = [re.sub(r'- ', ' ', part).strip(" '") for part in SPLIT.split(words)]
    parts = [part for part in parts if part]
    if len(parts) > 1 and parts[0].lower() in heads and ' ' not in parts[0]:
        first, *rest = parts[1].split()
        if first.lower() == parts[0].lower():               # churásí or churásí lakkh
            parts = parts[1:]
        elif not holds(parts[1], heads):                    # a comma too many: parjá, pálak, patí
            parts = [f'{parts[0]} {parts[1]}', *parts[2:]]
        elif rest and relate.apart(parts[0], first) <= .3:  # khus, khush bú
            parts[0] = ' '.join([parts[0], *rest])
    out, base = [], []                                      # base: the last compound that was printed in full
    for n, part in enumerate(parts):
        now = part.split()
        if n == 0 and len(parts) > 1:
            after = parts[1].split()
            if len(now) < len(after) and not holds(part, heads):    # bágaṛ or káṇgaṛ charhí
                now += after[len(now):]
        elif n and len(now) == 1 and len(base) > 2 and infinitive(base[-2], now[0]):
            now = base[:-2] + now                           # jid charh jáṉí, charhṉí
        elif n and len(now) > 1 and len(base) > 1 and infinitive(now[0], base[-1]):
            out.append(' '.join(base[:-1] + now))           # akkh badalná or badal laiṉá
            continue
        elif n and len(now) < len(base) and (not holds(part, heads) or
                                             len(now) == 1 and holds(base[-1], heads) and not holds(' '.join(base[:-1]), heads)):
            now = base[:-len(now)] + now                    # akál maut or mirt; kálá jihá, jiháṇ
        elif n and len(base) == len(now) == 1 and not holds(part, heads) and plain(part)[:3] != plain(base[0])[:3]:
            now = [tail(base[0], part)]
        elif n and len(now) > 1 and not holds(part, heads):
            place = max((k for k, word in enumerate(base[:-1]) if holds(word, heads)), default=None)
            if place is not None and not holds(base[-1], heads):
                out.append(' '.join(base[:place + 1] + now))    # laṇgar waṇḍṉá, járí karná
                continue
        if holds(' '.join(now), heads) or not base:
            base = now
        out.append(' '.join(now))
    return list(dict.fromkeys(out))
