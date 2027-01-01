"""Write McGregor's definitions out: his abbreviations in full, as English words."""
from __future__ import annotations

import functools
import re

from labels import AREA, IN_WORDS, CLASS, STYLE, SUBJECT, WORDS

FULL = {
    "sthg.": "something", "&c.": "etc.", "partic.": "particular", "Partic.": "Particular", "esp.": "especially", "usu.": "usually", "specif.": "specifically", "correl.": "correlative", "redupl.": "reduplicated", "predic.": "predicative", "orthogr.": "orthographic", "s.vv.": "under", "s.v.": "under", "incl.": "including",
    "orig.": "originally", "approx.": "approximately", "trad.": "traditional", "prop.": "properly", "sc.": "namely", "viz.": "namely", "subj.": "subjunctive", "inf.": "infinitive",
    "perf. part.": "perfective participle", "perf.": "perfective", "comp.": "composition", "cpds.": "compounds", "adjs.": "adjectives", "exclam.": "exclamation:", "Engl.": "English",
    "hon.": "honorific", "hww.": "headwords", "hw.": "headword", "infld.": "influenced", "syn.": "synonym", "prec.": "preceding", "interrog.": "interrogative",
    "formant.": "formant", "w.r.": "a wrong reading", "opp.": "opposed", "auxil.": "auxiliary", "dep.": "dependent", "Bihar.": "Bihar", "Raj.": "Rajasthan", "Panj.": "Panjabi", "Kan.": "Kannada", "Skt.": "Sanskrit",
}
WORD = re.compile(r"(?<![\w.&])(?:" + "|".join(sorted(map(re.escape, FULL), key=len, reverse=True)) + r")(?!\w)")
# what McGregor says about the use of a word
USE = {
    **{k: v for k, v in WORDS.items() if k not in ("esp.", "usu.")}, **{k: v for k, v in STYLE.items() if k != "reg."}, **{f"{k}.": v for k, v in SUBJECT.items() if k not in ("law", "arch", "comm", "fin", "drama", "logic", "print", "min", "physics")},
    "reg.": "regional", "obs.": "obsolete", "Brbh.": "Braj", "Av.": "Awadhi", "E.H.": "early Hindi", "U.": "Urdu", "S.H.": "Dakhini", "Pl.": "Platts", "HŚS.": "Hindī śabd-sāgar", "HŚS": "Hindī śabd-sāgar",
    "sl.": "slang", "Musl.": "Muslim usage", "Naut.": "nautical", "onom.": "imitative",
}
KIND = {k: " ".join(IN_WORDS[x] for x in v if x in IN_WORDS and not (x == "verb" and len(v) > 1)) or v[0] for k, v in CLASS.items()} | {"hon.": "honorific"}
ANY = lambda names: "|".join(sorted(map(re.escape, names), key=len, reverse=True))
RUN = re.compile(rf"(?<![\w.])(?:{ANY(USE)})(?:(?: ?[,&] ?| and | or | )(?:{ANY(USE)}|\((?:{ANY(AREA)})\)))*(?!\w)")
# what is left of McGregor's terms in running text once the labels are taken: ‹in neg. contexts›
LEFT = {"voc.": "vocative", "obl.": "oblique", "neg.": "negative", "dimin.": "diminutive", "prob.": "probably", "ppn.": "postposition", "2 pers. pl.": "second person plural", "2nd pers.": "second person", "2nd pers": "second person",
        "dem. pron.": "demonstrative pronoun", "with imp.": "with imperative", "ellipt.": "elliptical", "emphat.": "emphatic"}
LATE = re.compile(r"(?<![\w.])(?:" + ANY(LEFT) + r")(?!\w)")
LINK = r"especially|as|usually|often|also|sometimes|or|and|with|in|chiefly|probably|formerly|now|rarely|especially in|particle|noun|verb|coalesced"


def plain(markup: str) -> str:
    s = re.sub(r"<sp>\s*\*?\s*([^<]*)</sp>", lambda m: "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(c)] if c.isdigit() else c for c in m[1].strip()), markup)
    s = re.sub(r"</?(?:deva|i|def|shw|tran|hw|span)[^>]*>", "", s)
    return re.sub(r"\s+", " ", s).strip()


def use(run: str) -> str:
    """‹Brbh. & 19c.› as ‹Braj, 19th century›."""
    found = re.findall(rf"{ANY(USE)}|{ANY(AREA)}", run)
    return ", ".join(dict.fromkeys(USE.get(x) or {"eastern": "eastern dialect", "western": "western dialect", "northern": "northern dialect", "southern": "southern dialect"}.get(AREA[x], AREA[x].capitalize()) for x in found))


def bracket(inside: str) -> str:
    """The abbreviations in a bracket: the word classes too where it holds nothing else, ‹(m., pl.)›, but not in ‹(e.g. sampuṭak, m. small casket)›."""
    names = {**KIND, **USE}
    if re.fullmatch(rf"(?:(?:{LINK})\b\s*|(?:{ANY(names)})(?!\w)|[\s,;&?/]+)+\.?", inside):
        inside = re.sub(rf"(?<![\w.])(?:{ANY(names)})(?!\w)", lambda m: names[m[0]], inside)
        inside = re.sub(r"\b(masculine|feminine|plural|singular|refl|reflexive|oblique), (?=plural|singular|pronoun)", r"\1 ", inside)
    return RUN.sub(lambda m: use(m[0]), inside)


@functools.cache
def full(text: str) -> str:
    """The abbreviations in words: ‹; fig. a farthing› as ‹; (figurative) a farthing›."""
    text = re.sub(r"(?<=[^\s;:][ -])(gram|hind|lit)\.(?=\s*(?:$|[;)]))", r"\1", text)          # ‹rice and gram.›, ‹a doe, hind.›, ‹to be lit.› are words
    text = re.sub(r"(?<=\bor )poet\.(?=;)|(?<!specif\. )(?<![\w.])poet\.(?=\s*[^\s;])", "poetic", text)     # the style; ‹<i>Poet.</i>› and ‹specif. poet.› are the field
    text = re.sub(r"^(fin|law|min)\.(?= [a-z])", lambda m: f"({SUBJECT[m[1]]})", text)                              # ‹accepted; <i>law.</i> naturalised›
    text = WORD.sub(lambda m: FULL[m.group()], text)
    text = re.sub(r"(?<![\w.])w\.(?= )", "with", text)
    text = re.sub(r"\(q\.v\., ?(\d+)\.\)", r"(sense \1)", text)
    text = re.sub(r",? ?\(q\.v\.\)|,? ?\bq\.v\.", "", text)
    out, depth, start = [], 0, 0
    for i, c in enumerate(text + "\0"):
        if c == "(" and not depth or c == "\0" and not depth:
            out.append(RUN.sub(lambda m: f"({use(m[0])})", text[start:i]))
            start = i
        depth += {"(": 1, ")": -1}.get(c, 0)
        depth = max(depth, 0)
        if c == ")" and not depth or c == "\0" and depth:
            inside = text[start + 1:i]
            out.append(f"({bracket(inside)}" + ")" * (c == ")"))
            start = i + 1
    text = "".join(out).replace("\0", "")
    text = re.sub(r"\b(forms|Forms) ((?:chiefly |also |inv\. )?)(m\.|f\.|inv\.)(?: (and|or) (m\.|f\.))?(?= )", lambda m: f"{m[1]} {m[2].replace('inv.', 'invariable')}{KIND[m[3]]}" + (f" {m[4]} {KIND[m[5]]}" if m[4] else ""), text)
    text = LATE.sub(lambda m: LEFT[m[0]], text)
    text = re.sub(r"(?<=[^\W\d_]{4})\.\)", ")", text)                       # ‹(as postposition often inverted.)›
    text = re.sub(r"&c(?![\w.])", "etc.", text).replace(" & ", " and ")
    text = re.sub(r"\((W|E)\.(?=[,)])", lambda m: f"({dict(W='western', E='eastern')[m[1]]} dialect", text)      # ‹a credit account (W.)›
    text = re.sub(r"\b(m|f)\. (?=gender)", lambda m: dict(m="masculine ", f="feminine ")[m[1]], re.sub(r"(?<=[ (])id\.(?=\))", "the same", text))
    text = re.sub(r"\(\?\?+(?=\))", "(?", re.sub(r"\(\s*\?+\s+(or |and |see also )?(?=\S)", lambda m: f"({m[1] or ''}perhaps ", text))          # ‹the white kite (? white vulture)›
    text = re.sub(r"(?:^|(?<=\s))\?+ (?=[\w=])", "perhaps ", text)                                                      # ‹a dove; ? the ring-dove›
    text = re.sub(r"\bsthg\b", "something", text).replace("g\u0331", "ḡ").replace("g\u0320", "ḡ")                          # ‹to reject (sthg said)›; ‹a pellet bow (g̠ulel)›
    text = re.sub(r"\(=(?=[^\s)])", "(= ", text)                                                                          # ‹inappropriate (=अनमेल)›
    return re.sub(r"\(\s+(?=\S)", "(", re.sub(r"(?<=\S)\s+\)", ")", text))
