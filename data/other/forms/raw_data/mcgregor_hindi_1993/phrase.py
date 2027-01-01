"""Write out what McGregor abbreviates in the phrases and compounds inside an article."""
from __future__ import annotations

import re
import unicodedata as U

import ring
from supply import Head, bones, stem, supply

N = lambda s: U.normalize("NFC", s)
D = lambda s: U.normalize("NFD", s)
RULED = re.compile(r"\s*\(([^()]*)\)\s*$")                          # ‹(को)› at the end: the postposition that the phrase asks for
CLASS = (("ना", "verb"), ("नी", "verb"), ("ने", "verb"), ("ते", "part"), ("ता", "part"), ("ती", "part"), ("कर", "abs"))


def plain(printed: str) -> str:
    s = re.sub(r"</?(?:deva|i|shw)>", "", printed)
    s = re.sub(r"\s+", " ", s).strip(" ,;")
    s = s.replace("°", "˚")
    return re.sub(r"(?<=[^\s(])\(", " (", s)


LENGTH = str.maketrans({"ी": "ि", "ू": "ु", "ै": "े", "ौ": "ो", "ई": "इ", "ऊ": "उ", "ऐ": "ए", "औ": "ओ", "ं": None, "ँ": None, "\u093c": None})
# words that have the headword in a shape of their own
SHAPE = {"आना": "आ(?:$|[यएईइओऊ]|ता|ती|ते|कर)", "नया": "न[एई]", "जब": "जभी", "तब": "तभी", "अब": "अभी", "कब": "कभी", "सब": "सभी", "इति": "इत्यादि", "मृतक": "मृत", "पश्चात्": "पश्चा", "पुंस्": "पुं", "पुमान्": "पुं", "जहान": "जहाँ", "मस्सा": "मसे", "जाना": "ग", "करना": "कि", "होना": "हु"}


def dull(word: str) -> str:
    """The word without what DSAL's text has wrong most often: vowel length and nasal signs."""
    return D(word).translate(LENGTH)


def shapes(head: str) -> list[str]:
    """What a form or compound of the headword begins with, besides its stem: ‹धुएँ›, ‹किराए›, ‹आरोग्य-शाला›, ‹अवश्यंभावी›."""
    d = D(head)
    out = [re.sub("(?:या|आ|वा|यी|ई|ये|ए)[ंँ]?$", "", d)] if len(bones(d)) > 1 else []
    out += [re.sub("ता$", "", d)] if len(bones(d)) > 2 else []
    out += [re.sub("म\u094d?-?$", "", d)] if re.search("म[\u094d-]$", d) else []
    return [x for x in out if x != d and len(x) > 1]


OPEN_END = re.compile("(?<=.)[आएओ][ँं]?$")


def holds(phrase: str, head: str) -> bool:
    """Does the phrase contain the headword, or a form of it?"""
    whole, given = head, N(head).strip("-")
    head = re.sub("(?<=..)ना$", "", given)
    if re.search("[क-ह][क-ह]\u094d$", D(head)) and not N(head).endswith("र्"):       # जीवत्, जीवन्मुक्त
        head = N(D(head)[:-2])
    phrase, head = (re.sub("र्([क-ह])्\\1", r"र्\1", N(x)) for x in (phrase, head))        # वार्त्ता, वार्तालाप
    h, b = stem(head), bones(head)
    if not h:
        return False
    words = [w for w in re.split(r"[\s,()/-]+", phrase) if w]
    if len(re.sub(r"[^क-हअ-औ]", "", h)) == 1 and len(h) < 3:        # लौ, लू: one consonant is no sign that ‹लगाना› contains it
        return any(D(w).startswith(D(head).rstrip("ंँ")) or D(w).endswith(D(given)) or bones(w) == b for w in words)
    if any(stem(w).startswith(h) or h in D(w) for w in words) or h in D(phrase).replace(" ", ""):
        return True
    if (base := OPEN_END.sub("", head)) != head and any(OPEN_END.sub("", w) == base for w in words):        # कुआँ, कुएँ, कुओं
        return True
    if len(b) > 2 or len(b) == 2 and len(words) == 1 and not words[0].endswith("ना") and len(D(phrase)) > len(D(head)):
        if any(b in bones(w) if re.match("[अ-औ]", h) else bones(w).startswith(b) for w in words):
            return True
    if given in SHAPE and any(re.match(SHAPE[given], w) for w in words):
        return True
    if len(b) > 1 and any(dull(w).startswith(dull(h)) and len(dull(w)) <= len(dull(given)) + 3 for w in words if given.endswith("ना") or not w.endswith("ना")):
        return True
    if any(dull(w).startswith(dull(x)) for x in shapes(N(whole)) for w in words):
        return True
    return "-" in head and all(any(stem(w).startswith(stem(x)) or bones(x) and bones(w) == bones(x) for w in words) for x in head.split("-"))


def alternatives(phrase: str) -> list[str]:
    """‹A B, or C› as [‹A B›, ‹A C›], ‹A, or B, C› as [‹A C›, ‹B C›]."""
    if not re.search(r"\bor\b|/", phrase):
        return [phrase]
    m = re.search(r"\s*\(or ([^()]*)\)", phrase)                    # ‹~ (or आँखें) बहाना›
    if m:
        before, after = phrase[:m.start()].split(), phrase[m.end():]
        n = len(m[1].split()) if before[-1] != "~" else 1
        return alternatives(" ".join(before) + after) + alternatives(" ".join(before[:-n] + [m[1]]) + after)
    phrase = re.sub(r",?\s*(?:m|f|adj|adv)\.(?=\s*or\b)", "", phrase)
    parts = [p.strip(" ,") for p in re.split(r",?\s*\bor\b\s*|\s*/\s*", phrase)]
    parts = [p for p in parts if p]
    if len(parts) < 2:
        return [phrase.replace(" or ", " ").strip()]
    tail = ""
    m = re.match(r"([^,]+),\s*(.+)$", parts[-1])
    if m and "(" not in m[1]:
        parts[-1], tail = m[1].strip(), m[2].strip()
    first = parts[0].split()
    out = [parts[0]]
    for p in parts[1:]:
        words = p.split()
        if "~" in p or "˚" in p or len(first) == 1 and "~" not in first[0]:
            out.append(p)
            continue
        if first[0] == "~" and len(first) == 1:
            out.append(p)
            continue
        kind = next((k for e, k in CLASS if words[-1].endswith(e)), "")
        at = len(first) - 1
        if len(words) > 1 and words[-1] == first[-1]:  # ‹मन में, or हृदय में›
            at = max(0, len(first) - len(words))
        elif kind:
            at = next((i for i in range(len(first) - 1, -1, -1) if any(first[i].endswith(e) for e, k in CLASS if k == kind)), at)
        out.append(" ".join(first[:at] + words + (first[at + 1:] if kind and at + 1 < len(first) and False else [])))
    return [f"{p} {tail}".strip() for p in out]


def forms(phrase: str, head: str) -> list[str]:
    """The alternatives of a phrase. A form of the headword that stands beside it shares the rest with it: ‹~, or तोपें, चलाना, or छोड़ना›."""
    m = re.fullmatch(r"~\s*,?\s*or ([^\s~,˚/-]+),? (?!or\b)(.+)", phrase)
    if m and m[1] != head and stem(head) and stem(m[1]).startswith(stem(head)) and len(m[1]) <= len(head) + 4:
        return [f"{one} {rest}" for rest in alternatives(m[2]) for one in ("~", m[1])]
    return alternatives(phrase)


LABEL = re.compile(r",?\s*\b(?:m|f|adj|adv)\.?(?=\s*(?:,|\bor\b|$))")
VERB_END = re.compile("(?:ना|ने)$")


def commas(phrase: str) -> list[str]:
    """‹A, B› as two forms, unless the comma is part of one saying: ‹घड़ी में तोला, घड़ी में माशा›."""
    if "," not in phrase:
        return [phrase]
    parts = [p.strip() for p in phrase.split(",") if p.strip()]
    if len(parts) < 2:
        return parts or [phrase]
    if any(p.startswith("˚") for p in parts[1:]):
        return parts
    words = [p.split() for p in parts]
    if max(map(len, words)) < 3 and all(D(p)[:2] == D(parts[0])[:2] for p in parts) and not any(len(w) > 1 and VERB_END.search(w[-1]) for w in words):
        return parts                                  # ‹फूल-सुँघी, फूल-सुँघनी›
    verbs = [bool(VERB_END.search(re.sub(r"\s*\([^)]*\)$", "", p))) for p in parts]
    if all(verbs):                                    # ‹आँसू आना, चलना›
        if len(words[0]) > 1 and all(len(w) == 1 for w in words[1:]):
            return [parts[0]] + [" ".join(words[0][:-1] + w) for w in words[1:]]
        return parts
    if verbs[-1] or len(words[-1]) == 1 and re.fullmatch("पर|में|से", parts[-1]):        # ‹तोपें, चलाना›, ‹ताना, ताने, मारना›
        first, tail = words[0], parts[-1]
        return [f"{parts[0]} {tail}"] + [" ".join(first[:-len(w)] + w + [tail]) for w in words[1:-1]]
    return [phrase]


def tidy(phrase: str) -> str:
    """Without the signs that DSAL has left in a phrase: ‹किंकर्तव्य- विमूढ़›, ‹प्राणों. पर›, ‹(for उच्चै:श्रवस्)›."""
    s = re.sub(r"\s*\((?:for|=)[^)]*\)", "", phrase)
    s = re.sub(r"(?<=[ऀ-ॿ])\.(?= [ऀ-ॿ])", "", s)
    s = re.sub(r"(?<=[ऀ-ॿ])(?:- ?-|- | -)(?=[ऀ-ॿ])", "-", s)
    return re.sub(r"\s+", " ", s).strip(" ,;.!")


LEANS = re.compile("(?:का|की|के|को|में|से|पर|तक|ने)(?: |$)")           # what stands after a noun, so that a phrase cannot begin with it


def write_out(head: str | Head, printed: str, section: str, before) -> tuple[list[str], str, str]:
    """(the phrase and its alternatives in full, the postposition it asks for, a remark).

    ``before``: [(number, form)] of the words printed in full before it, or one such word."""
    items = [(0, before)] if isinstance(before, str) and before else before or []
    about = head if isinstance(head, Head) else Head(head, verb=head.endswith("ना") and len(head) > 3)
    head = about.deva
    s, ruled, remark = plain(printed), "", ""
    if s.count("(") > s.count(")"):
        s += ")"
    m = RULED.search(s)
    if m and re.fullmatch(r"[ऀ-ॿ,;./\s]+(?:(?:or|and)[ऀ-ॿ,;./\s]+)*", m[1]):
        ruled, s = m[1].strip(), s[:m.start()].strip()
    word, out = head.strip("-"), []
    if s in about.own:
        full, _, asked = about.own[s].replace("~", word).partition(" (")
        return full.split(" / "), asked.rstrip(")") or ruled, "written out"
    for p in [q for a in forms(LABEL.sub("", s), word) for q in commas(a)]:
        q = p.strip(" ,!?।.")
        m = RULED.search(q)
        if m and " " in q and re.fullmatch(r"[ऀ-ॿ,\s]+", m[1]):       # ‹~ मलना (पर), or लगाना›
            ruled, q = ruled or m[1].strip(), q[:m.start()].strip()
        if tidy(q) in about.own:
            out.append(about.own[tidy(q)].replace("~", word))
            remark = "written out"
            continue
        if q.startswith("*") and "˚" in s:            # ‹˚ई, *ता›
            q = "˚" + q[1:]
        if q.startswith("˚"):
            q, how = ring.full(head, ring.base(items)[1], q[1:].strip())
            remark = remark or how
        elif "~" in q:
            if q.startswith("~ ") and "~" not in q[1:] and stem(re.split("[ -]", q[2:])[0]) == stem(head) and (head.endswith("ना") or not re.search(r"^[^\s-]+ना$", q[2:].split(" (")[0])):       # ‹~ चूहे का बिल›, but ‹~ जाना› under जान
                q = q[2:]
            q = re.sub(r"\s*~\s*(?=-)", "~", q)
            q = re.sub(r"~(?=[ऀ-ॿ])", "~ ", re.sub(r"(?<=[ऀ-ॿ])~", " ~", q))                       # ‹वह कार की~चला›
            q = q.replace("~", word)
        elif section == "use" and (LEANS.match(q) and not LEANS.match(head) or not holds(q, head)):
            q, how = supply(about, tidy(q))
            remark = f"headword supplied: {how}" if how else remark
        out += [N(tidy(x)) for x in q.split(" / ")]
    seen = [x for x in dict.fromkeys(out) if x]
    return seen, ruled, remark
