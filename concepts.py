"""Map free-text glosses to Concepticon concept sets.

Runs after make_cldf: reads cldf/forms.csv, assigns each form zero or more Concepticon
concepts (via pysem's bundled mapper), and writes a concept catalogue (cldf/concepts.csv)
plus form->concept links (cldf/form_concepts.csv).

The mapper knows only the spelling of a gloss. Where an English word has two meanings, such as
'fly', gloss_homonyms.py tells which one a form has, and assign() corrects the links with it.
"""

import csv
import os
import re
import sys
from pathlib import Path

# pysem resolves competing Concepticon matches by comparing Python sets of gloss parts, so tie
# order follows per-process string-hash randomisation and concepts.csv used to drift between
# otherwise identical builds. When run as the pipeline stage, re-exec under a fixed seed before
# pysem is imported. Importers (tests) get the module as-is.
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable, *sys.argv])

from pysem import to_concepticon
from pysem.glosses import parse_gloss

from gloss_homonyms import CATEGORY, pieces, read_senses, settled_meanings

# minimum mapper similarity to accept a Concepticon match (pysem's score; higher = better)
MIN_SCORE = 3

# Disable pysem's own splitting after we have split only at top-level separators.
# Its splitter runs before bracket parsing and would otherwise split citations or
# etymological notes containing commas and semicolons.
NEVER_SPLIT = r"(?!x)x"

_NUMBER = re.compile(r"[\d,]+")

# pysem takes "a", "the" and "to" off a word before it looks it up, but not "an".
_AN = re.compile(r"^an (?=\w)", re.IGNORECASE)

# Markup, and the voice in Kharia glosses: 'active: make watery; middle: become watery'.
_NO_MEANING = re.compile(r"<[^>]+>|\b(?:active|middle):", re.IGNORECASE)


def _split_top_level(text):
    """Split enumerated senses without splitting inside brackets."""
    closers = {"(": ")", "[": "]", "{": "}", "（": "）"}
    expected = []
    parts = []
    start = 0
    i = 0
    while i < len(text):
        char = text[i]
        if char in closers:
            expected.append(closers[char])
        elif expected and char == expected[-1]:
            expected.pop()
        elif not expected:
            separator_length = 0
            if char in ",;" and not re.match(r",\d{3}\b", text[i:]):  # but not in 100,000
                separator_length = 1
            elif text[i : i + 4].casefold() == " or ":
                separator_length = 4
            if separator_length:
                part = text[start:i].strip(" .?")
                if part:
                    parts.append(part)
                i += separator_length
                start = i
                continue
        i += 1
    final = text[start:].strip(" .?")
    if final:
        parts.append(final)
    return parts


def sense_candidates(gloss):
    """Return distinct ``(text, pos)`` candidates for a source gloss.

    The complete gloss is retained so pysem can recognize combined Concepticon
    labels.  Its parsed constituents are also returned so enumerated senses can
    each receive a concept.  Unlike the old regular-expression splitter, this
    preserves bracketed context and lets pysem infer parts of speech from markers
    such as ``to`` and ``(v.)``.
    """
    text = _NO_MEANING.sub("", gloss).strip(" .?")
    if not text:
        return []

    candidates = [(text, "")]
    for constituent in _split_top_level(text):
        item = parse_gloss(_AN.sub("a ", constituent), language="en", splitter=NEVER_SPLIT)[0]
        candidates.append((item.gloss.strip(" .?"), item.pos))
    return list(dict.fromkeys(candidate for candidate in candidates if candidate[0]))


def _legacy_senses(gloss):
    """Return candidates produced by the pre-parse_gloss compatibility path."""
    text = _NO_MEANING.sub("", gloss)
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"\[[^\]]*\]", " ", text)
    parts = re.split(r"[;]|,(?!\d{3}\b)| or ", text)
    return [part.strip(" .?") for part in parts if part.strip(" .?")]


def _stray_number(text, label, category):
    """Tell whether a numeral comes from a page number or a fraction ('spring IV: 95', '1/4')."""
    text = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", text).casefold()
    return (
        category == "numeral"
        and re.search(r"\d", text) is not None
        and _NUMBER.fullmatch(text.strip(" .?")) is None
        and label.split()[0].casefold() not in text
    )


def _concepts_by_text(glosses):
    """Return {gloss: [(candidate text, [(concepticon_id, label, pos), ...]), ...]}."""
    # Collect distinct (text, POS) candidates across all glosses.  to_concepticon
    # keys its output only by text, so batch separately by POS to avoid collisions.
    candidates_by_gloss = {}
    candidate_groups = {}
    for g in glosses:
        candidates = [
            (text, pos, NEVER_SPLIT) for text, pos in sense_candidates(g)
        ]
        # Keep the former mapper as a compatibility channel.  Its default pysem
        # splitter is significant for some slash-delimited historical glosses. It
        # would also make 100 out of 100,000.
        candidates.extend(
            (text, "", NEVER_SPLIT if _NUMBER.fullmatch(text) else None) for text in _legacy_senses(g)
        )
        candidates = list(dict.fromkeys(candidates))
        candidates_by_gloss[g] = candidates
        for text, pos, splitter in candidates:
            candidate_groups.setdefault((pos, splitter), {}).setdefault(
                text.casefold(), text
            )

    sense_concepts = {}
    for (pos, splitter), texts_by_key in candidate_groups.items():
        concepts = [{"gloss": text, "pos": pos} for text in texts_by_key.values()]
        kwargs = {"splitter": splitter} if splitter is not None else {}
        hits = to_concepticon(concepts, language="en", pos_ref="pos", **kwargs)
        for key, text in texts_by_key.items():
            res = hits.get(text) or []
            sense_concepts[(key, pos, splitter)] = [
                (cid, label, match_pos)
                for cid, label, match_pos, score in res
                if score >= MIN_SCORE and not _stray_number(text, label, match_pos)
            ]

    return {
        gloss: [
            (text, sense_concepts.get((text.casefold(), pos, splitter), []))
            for text, pos, splitter in candidates
        ]
        for gloss, candidates in candidates_by_gloss.items()
    }


def _distinct(concepts):
    return list({concept[0]: concept for concept in concepts}.values())


def map_glosses(glosses):
    """Return {gloss: [(concepticon_id, label, pos), ...]} for a list of raw gloss strings.
    Distinct senses are mapped in one batch; multiple concepts per gloss are kept."""
    return {
        gloss: _distinct(concept for _, concepts in found for concept in concepts)
        for gloss, found in _concepts_by_text(glosses).items()
    }


def correct(found, meanings, senses):
    """Return the concepts of a form without those that belong to another meaning of its gloss.

    found: [(candidate text, its concepts), ...]; meanings: {English word: [Sense, ...]}, what
    gloss_homonyms.py settled for this form; senses: the same for all that a word can mean.
    """

    def fits(concept, words):
        for word in words & meanings.keys():
            if not any(concept[0] in sense.ids for sense in meanings[word]):
                if len(words) == 1 or any(concept[0] in sense.ids for sense in senses[word]):
                    return False
        return True

    kept = []
    for text, concepts in found:
        words = {word for word, _ in pieces(text)}
        kept.extend(concept for concept in concepts if fits(concept, words))
    for settled in meanings.values():
        for sense in settled:
            if sense.ids and not any(concept[0] in sense.ids for concept in kept):
                kept.append((sense.ids[0], sense.name, CATEGORY[sense.pos[0]]))
    return _distinct(kept)


def assign(rows, meanings=None):
    """rows: list of (form_id, gloss). Returns (catalogue, links).
    catalogue: {concept_id: (label, category)}; links: list of (form_id, concept_id).
    meanings: {form_id: {English word: [Sense, ...]}}, see correct()."""
    meanings = meanings or {}
    senses = read_senses()
    glosses = sorted({g for _, g in rows if g})
    found = _concepts_by_text(glosses)
    catalogue = {}
    links = []
    for fid, gloss in rows:
        if not gloss:
            continue
        if fid in meanings:
            concepts = correct(found[gloss], meanings[fid], senses)
        else:
            concepts = _distinct(concept for _, concepts in found[gloss] for concept in concepts)
        for cid, label, cat in concepts:
            catalogue[cid] = (label, cat)
            links.append((fid, cid))
    return catalogue, links


def main(forms_path="cldf/forms.csv"):
    rows = []
    with open(forms_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            # an address that leads on to another word is no word of its own
            if not r.get("Redirect"):
                rows.append((r["ID"], r.get("Gloss", "")))
    catalogue, links = assign(rows, settled_meanings(Path(forms_path).parent))
    with open("cldf/concepts.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "Name", "Category"])
        for cid, (label, cat) in sorted(catalogue.items()):
            w.writerow([cid, label, cat])
    with open("cldf/form_concepts.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Form_ID", "Concept_ID"])
        w.writerows(links)
    forms_with = len({fid for fid, _ in links})
    print(f"concepts: {len(catalogue)}")
    print(f"links: {len(links)}; forms with >=1 concept: {forms_with}")


if __name__ == "__main__":
    main(*sys.argv[1:])
