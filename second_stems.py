"""Second stems that a dictionary prints in brackets after the word: ``tin- (tint-)``.

The Dravidian dictionaries give the citation form with its other stem, its plural or its oblique.
All three describe the word and are not part of it, so the site shows them in the notes. That is
where the Tamil stems of the DEDR already stand (``tamil_morphology.py``). A source asks for this
with ``forms.stems_in_notes: true`` in its YAML settings; ``Original`` keeps the printed text.
"""

from __future__ import annotations

import re

# "tin- (tint-)", "tōrndal ( tōrndaśil" (cut off), "rēmb-(-it-)" (no space). A bracket inside a
# word, as in *mā(ŋ)-, is an optional sound and stays. The text layer of the Toda dictionary puts
# the dot of a letter after the bracket ("piɫy-̣ (piɫc-)̣").
BRACKET = re.compile(
    r"(?:\s+|(?<=\w-)(?=\([^()*]*-\)$))\((?P<open> ?)(?P<stems>[^()]*)(?:\)|$)(?P<marks>[\u0300-\u036f]*)"
)
# The DEDR importer drops an italic label ("caṭ (pl. caṭṭul)") and tags the word with it instead.
LABELS = ("pl", "obl", "acc", "dat", "gen", "voc", "sg", "fem", "masc")
PROSE = re.compile(
    r"\b(?:before|after|always|with|past|future|also|from|for|irregular|as|in|imperative|infinitive|"
    r"gerund|only|or)\b|=|^\?.|.\?$|<"
)


def _labelled(stems: str, tags: list[str], label_lost: bool) -> tuple[str, set[str]]:
    """The stems with the labels that survive only as tags of the word, and the tags used up."""
    labels = [label for label in LABELS if label in tags]
    used: set[str] = set()
    parts = []
    for part in re.split(r"\s*,\s*", stems):
        label = "obl" if part.endswith("-") and not part.startswith("-") else "pl"
        if label_lost and len(labels) == 1:
            label = labels[0]
        if label in labels:
            parts.append(part if label in used else f"{label}. {part}")
            used.add(label)
        else:
            parts.append(part)
    return ", ".join(parts), used


def split_second_stems(form: str, original: str, tags: str, drop_hyphen: bool = False) -> tuple[str, str, str]:
    """``(word, note, tags)`` for a form that may carry bracketed stems.

    ``drop_hyphen`` is for sources whose words are shown without their final hyphen: "tin" as well.
    """
    word_tags = tags.split()
    if re.search(r"\w\S*\s*\?$", form) and not form.startswith("?"):
        form = form.rstrip(" ?")  # the author's doubt about the whole form
        word_tags.append("uncertain")
    brackets = list(BRACKET.finditer(form))
    word = BRACKET.sub("", form).strip(" :;,")
    if not brackets or not re.search(r"\w", word):
        return form, "", " ".join(dict.fromkeys(word_tags))
    if drop_hyphen:
        word = word.rstrip("-")
    printed = [match["stems"].strip() for match in BRACKET.finditer(original)]
    notes = []
    for index, match in enumerate(brackets):
        stems = match["stems"].strip(" ;,") + match["marks"]
        source = printed[index] if len(printed) == len(brackets) else stems
        if stems == "?":
            word_tags.append("uncertain")
        elif PROSE.search(source):
            notes.append(f"({source})")  # the dictionary's own words, in its own spelling
        elif stems:
            stems, used = _labelled(stems, word_tags, bool(match["open"]))
            word_tags = [tag for tag in word_tags if tag not in used]
            notes.append(f"({stems})")
    return word, "; ".join(notes), " ".join(dict.fromkeys(word_tags))
