#!/usr/bin/env python3
"""Install Minegishi & Murmu 2001, *Santali Basic Lexicon with Grammatical Notes* (ILCAA, Tokyo).

``keyed.txt`` is the lexicon as printed, pp. 1-199, keyed from the open-access scan.  One line to an
entry, and one more for each further section that the book opens with a diamond::

    page|Devanagari|transcription|part of speech|kana form|gloss
    +|part of speech|kana form|gloss

``//`` divides numbered senses and ``see`` marks a cross-reference.  The example sentences, the
Japanese glosses and most of the notes were not keyed.  Slips of the print are kept in the keyed
text and corrected below.

    python3 data/other/forms/raw_data/santali_minegishi_murmu_2001/import_source.py --install
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import arguments, finish, nfc, row, sha256  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20261231-minegishi-santali"
SOURCE = "minegishi2001santali"
PDF_SHA256 = "1818db0e0305e8ef03389384be35b339b9c0734524b50a64185d32e402c058de"
SEED = 20010001
TAG = dialect_tag("sa", "zoller-sa-singhbhum", "Singhbhum")

POS = {"n": "noun", "v": "verb", "vi": "verb intr", "vt": "verb tr", "vt/vi": "verb", "a": "adj", "adv": "adv",
       "num": "num", "pron": "pron", "pp": "postp", "conj": "conj", "int": "interj", "suffix": "suffix",
       "interrogative": "interr", "v. causative": "verb caus", "derivative n": "noun derived",
       "v. /onom.": "verb onomatopoeia", "N.P.": "noun multiword-expression", "adv. P": "adv multiword-expression",
       "phrase": "noun multiword-expression", "idiom": "verb multiword-expression", "post v": "", "preverb": ""}
PLACES = {"post v": "Used after a verb.", "preverb": "Used before a verb."}
# Labels that contradict the English and the Japanese gloss.
LABELS = {"p092.02": "n", "p169.05": "n", "p048.01": "v", "p164.02": "v", "p174.01": "v", "p038.02:b": "v"}

# Printed form -> the form that the Devanagari and, where given, the kana form or the examples show.
FORMS = {
    (12, "joto apan apin"): ("apan apin", "Printed joto apan apin, but the Devanagari has only apan apin, and joto is ‘all’."),
    (102, "datlom"): ("datrom", "Printed datlom, but the Devanagari and both examples have datrom."),
    (112, "nu"): ("nunu", "Printed nu, but the Devanagari and the kana form have nunu."),
    (118, "parwa"): ("pawra", "Printed parwa, but the Devanagari has pawra."),
    (137, "bayad"): ("bhayad", "Printed bayad, but the Devanagari has bhayad."),
}
REMARKS = {
    (114, "pãḍu"): "The Devanagari on p. 114 stands for pə̃ḍu, the one on p. 115 for pãḍu.",
    (141, "maṛaṅ te"): "The Devanagari leaves out te.",
}
# English glosses that the Japanese gloss and the index number contradict.
GLOSSES = {(69, "jahãy"): "someone", (161, "ridəy"): "heart", (190, "hap˺ta"): "week"}
ETYMOLOGY = {(122, "phus phus"): "Compare Hindi फेफड़ा phephra."}

# Long explanations: a short gloss, and the rest as a note.
SPLIT = {
    "do not do (Prohibition). alo-m (2.sg), alo-bin (2.du), alo-pe (pl), alo-laṅ (1. du), alo-bo (1.pl)":
        ("do not do (prohibition)", "alo-m (2sg), alo-bin (2du), alo-pe (2pl), alo-laṅ (1du), alo-bo (1pl)."),
    "“habitual event in the past”, meaning it happend many times. The phrase requires verbal “kana” form.":
        ("habitual event in the past", "The event happened many times. Needs the kana form of the verb."),
    "“progressive event in the past”. The phrase requires verbal “kana” form. Compared with kan tahẽ kana, kan "
    "tahen means the action was happening in the past (but it doesn't refer to its completeness). Also, it is used "
    "to indicate further past than kan tahena":
        ("progressive event in the past", "Needs the kana form of the verb. Unlike kan tahẽ kana it does not say "
         "whether the action was completed, and it lies further back than kan tahena."),
    "“progressive event in the near past”. The phrase requires verbal “kana” form. Compared with kan tahen, kan "
    "tahena means the action was just happening at the near past (still it doesn't refer to the completeness).":
        ("progressive event in the near past", "Needs the kana form of the verb. It does not say whether the action "
         "was completed."),
    "oat. People use it as mixing with wheat, or fry it.": ("oat", "People mix it with wheat, or fry it."),
    "river. Also pronounced as [gaḍa]": ("river", ""),
    "cousin. cf. brother, sister": ("cousin", ""),
    "to sit (cross legged). Used only in the expression below.":
        ("to sit (cross-legged)", "Used only in this expression."),
    "lung. cf. Hindi फेफड़ा phephra": ("lung", ""),
    "ugly. i.e. not beautiful": ("ugly, not beautiful", ""),
    "term for indicating fathers-in-law, or mothers-in-law of both sides as a pair. Those people are regarded as in "
    "joking relations.": ("fathers-in-law or mothers-in-law of both sides as a pair",
                          "They are regarded as being in a joking relation."),
    "March-April (Off season for cultivation. Flowers in bloom). Munda, Oraon's new year begins in this month.":
        ("March-April (off season for cultivation, flowers in bloom)",
         "The new year of the Munda and the Oraon begins in this month."),
    "stout. i.e. “good body”": ("stout", "Literally “good body”."),
    "October-November (after bhador bõga Then rice paddy in bloom.)":
        ("October-November (after bhador bõga, when the rice paddy is in bloom)", ""),
}
# Slips and spellings of the English glosses; every one must still be found in the keyed text.
SPELLING = {
    "desease": "disease", "having excercise": "having exercise", "dycentery": "dysentery", "substract": "subtract",
    "releaved": "relieved", "one's tusk": "one's task", "rectanglar": "rectangular", "particlar": "particular",
    "crashing soil": "crushing soil", "lightening": "lightning", "carendar": "calendar", "farmars": "farmers",
    "artizans": "artisans", "phisically": "physically", "eye desceases": "eye disease", "suppy": "supply",
    "existance": "existence", "flogs": "frogs", "to risen": "to raise", "(temporally)": "(temporarily)",
    "unripen": "unripe", "engage bangle": "engagement bangle", "to mow (of bulls": "to moo (of bulls",
    "a cock' skin": "a cock's skin", "(ones' hair)": "(one's hair)", "bambooshoot": "bamboo shoot",
    "walls are build": "walls are built", "to slap)": "to slap", "long(of time)": "long (of time)",
    "(to do ) as": "(to do) as", "catch). to toss": "catch), to toss", "to cast. (to": "to cast (to",
    "of no use.), toss": "of no use), to toss", "to throw. (a stone, soil, aiming at a target to hit. no injury if it hits.)":
    "to throw (a stone, soil, aiming at a target to hit, no injury if it hits)", "Congratulations !": "Congratulations!",
    "(a set of tools necessary for a work.)": "(a set of tools necessary for a work)",
    "from about 2 to 5 o'clock.": "from about 2 to 5 o'clock", "“continuity”": "continuity",
    "Do (something": "do (something",
}


def records() -> list[dict]:
    """The keyed entries and sections, numbered by printed page and position."""
    found, counts = [], {}
    for line in (HERE / "keyed.txt").read_text(encoding="utf-8").splitlines():
        first, *rest = [nfc(part) for part in line.split("|")]
        if first == "+":
            pos, kana, gloss = rest
            section += 1
        else:
            page, section = int(first), 1
            native, form, pos, kana, gloss = rest
            counts[page] = counts.get(page, 0) + 1
        key = f"p{page:03d}.{counts[page]:02d}" + (f":{chr(96 + section)}" if section > 1 else "")
        found.append({"key": key, "page": page, "native": native, "form": form, "pos": pos, "kana": kana, "gloss": gloss})
    return found


def meaning(printed: str) -> tuple[str, list[str]]:
    """The joined senses, and a note for each synonym, antonym or explanation."""
    senses, notes = [], []
    for sense in printed.split(" // "):
        relations = []
        while match := re.match(r"\[(SYN|ANT) ([^\]]+)\] ", sense):
            relations.append(({"SYN": "Synonym", "ANT": "Antonym"}[match[1]], match[2]))
            sense = sense[match.end():]
        sense, note = SPLIT.get(sense, (sense, ""))
        for wrong, right in SPELLING.items():
            sense = sense.replace(wrong, right)
        sense = re.sub(r"\bsth\b\.?", "something", sense.replace("s.o.", "someone"))
        senses.append(sense)
        numbered = f" of ‘{sense}’" if " // " in printed else ""
        notes += [f"{kind}{numbered}: {word}." for kind, word in relations] + [note]
    words = [set(re.split(r", ", sense)) for sense in senses]
    kept = [sense for i, sense in enumerate(senses)
            if not any(words[i] < words[j] or (words[i] == words[j] and j < i) for j in range(len(senses)) if j != i)]
    return "; ".join(kept), [note for note in notes if note]


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows, audit, seen, keys = [], [], {}, {}
    found = records()
    text = "\n".join(item["gloss"] for item in found)
    if unused := [old for old in [*SPLIT, *SPELLING] if old not in text]:
        raise ValueError(f"corrections that no longer apply: {unused}")
    for item in sorted(found, key=lambda item: item["pos"] == "see"):  # targets before cross-references
        base, page = f"minegishi-santali-2001:{item['key']}", item["page"]
        source = f"{SOURCE}[p. {page}]"
        entry = {"record": base, "raw": {name: item[name] for name in ("page", "native", "form", "pos", "kana", "gloss")},
                 "keys": []}
        audit.append(entry)
        form, remark = FORMS.get((page, item["form"]), (item["form"], REMARKS.get((page, item["form"]), "")))
        if item["pos"] == "see":
            target = keys[item["gloss"]]
            rows.append(row("sa", form, target[3], source, base, native=item["native"], variant_of=target[10],
                            notes=" ".join(filter(None, [f"Cross-reference to {item['gloss']}.", remark])),
                            tags=target[14].split()))
            entry.update(status="ingested", keys=[base])
            continue
        if item["gloss"].startswith("kana form of"):
            entry.update(status="excluded", reason="verb form of the preceding entry, given in its note")
            continue
        gloss, notes = meaning(item["gloss"])
        if (page, form) in GLOSSES:
            gloss, printed = GLOSSES[page, form], gloss
            remark = f"The English gloss is printed “{printed}”, but the Japanese one and the index have ‘{gloss}’."
        pos = LABELS.get(item["key"], item["pos"])
        parents = []
        if item["pos"] == "derivative n" and item["kana"]:
            entry["_parent"] = item["kana"]
        elif item["kana"]:
            notes.insert(0, f"Kana form: {item['kana']}.")
        notes = [remark, PLACES.get(pos, ""), *notes]
        first, *others = [part for part in form.split(", ")]
        kept = seen.get((first, gloss, pos))
        if kept:
            kept[7] += f";{source}"
            entry.update(status="merged", merged_into=[kept[10]], reason="same word, section and gloss")
            continue
        kept = row("sa", first, gloss, source, base, native=item["native"], notes=" ".join(filter(None, notes)),
                   etymology=ETYMOLOGY.get((page, first), ""), parents=parents, tags=[TAG, *POS[pos].split()])
        rows.append(kept)
        seen[first, gloss, pos] = kept
        keys.setdefault(first, kept)
        entry.update(status="ingested", keys=[base])
        for number, other in enumerate(others, 2):
            rows.append(row("sa", other, gloss, source, f"{base}:v{number}", native=item["native"], variant_of=base,
                            notes=kept[6], tags=kept[14].split()))
            entry["keys"].append(f"{base}:v{number}")
    by_key = {item[10]: item for item in rows}
    for entry in audit:
        if parent := entry.get("_parent"):
            by_key[entry["keys"][0]][13] = keys[parent][10]
    order = {item["record"]: index for index, item in enumerate(sorted(audit, key=lambda item: item["record"]))}
    audit.sort(key=lambda item: order[item["record"]])
    rows.sort(key=lambda item: item[10])
    return rows, audit


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"printed book": {"sha256": PDF_SHA256, "doi": "10.15026/0002000648", "retrieved": "2026-12-31"},
              "keyed.txt": sha256(HERE / "keyed.txt")}
    summary = finish(STEM, HERE, "minegishi-santali", rows, audit, seed=SEED, inputs=inputs, install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
