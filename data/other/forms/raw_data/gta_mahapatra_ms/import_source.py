#!/usr/bin/env python3
"""Install Khageswar Mahapatra's unpublished *Gta' Word List* (keyed by David Stampe).

``sealang.tsv`` is SEAlang's digital copy, extracted with ``../munda_batch_2026/sealang.py``.  The
list covers the words from ``a`` to ``ɖ`` only.  Its notes mix comments (``!``), queries (``??``),
donor words (``#Des.`` Desia) and partner words (``[+ x]``); some of them were left in the
original ASCII notation.  ``M:`` quotes a second gloss source that the copy does not name.

    python3 data/other/forms/raw_data/gta_mahapatra_ms/import_source.py --install
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import arguments, finish, optional, row, sha256  # noqa: E402
from sealang import read  # noqa: E402

STEM = "20261231-mahapatra-gta"
SOURCE = "mahapatra-gta-ms"
SNAPSHOT_SHA256 = "654a9df1e4fe36d39b39ad4a4f879364fff4a6e7bb1146b11fa4a314b0bb5019"
SEED = 10101345

DONORS = {"Des": "Desia", "D": "Desia", "Or": "Oriya", "Loan": "", "P": None, "K": None}
CAPITALS = str.maketrans({"ɗ": "ɖ", "O": "ɔ", "I": "ɪ", "L": "ɭ", "Õ": "ɔ̃"})
ENGLISH = {"figurative", "fem", "color-eyed", "spelling", "form", "sp"}
ASCII = [("@~", "ə̃"), ("a~", "ã"), ("e~", "ẽ"), ("i~", "ĩ"), ("o~", "õ"), ("u~", "ũ"), ("@", "ə"), ("`", "ˀ"),
         ("D", "ɖ"), ("T", "ʈ"), ("R", "ɽ"), ("G", "ŋ"), ("N", "ɳ"), ("O", "ɔ"), ("I", "ɪ")]
# Entries whose gloss or form needs the note, or that lost a separator in the digital copy.
FIELDS = {
    "i683": {"gloss": "top for spinning", "note": "#Des.bÕra ."},
    "i233": {"gloss": "earth to distend", "note": "??"},
    "i1027": {"gloss": "the poor, 'have nots'", "note": ""},
    "i741": {"gloss": "pig", "note": "!gbug"},
    "i70": {"gloss": "a subsect [class] of Gtaˀ, lit. opium-eater", "note": "#Des. ??"},
    "i898": {"gloss": "stone; swidden, hill-side land reclaimed by slash-and-burn method",
             "note": "![konda +] ![ljo +]"},
    "i708": {"gloss": "measuring basket, equal to Oriya maɳɔ; [several] boˀɽe make one kanɖe "
                      "(Or. pouʈi) and 3 kanɖe make one goɽsa"},
    "i753": {"gloss": "moment"}, "i749": {"gloss": "stray animals (without guide)"},
    "i767": {"gloss": "to stand leaning beside a post, tree, etc."},
    "i555": {"gloss": "immobility of the limbs", "note": "??paralysis? ![+ bə`-nco]"},
    "i981": {"gloss": "to press down with weight", "note": "!in nig caˀ ."},
    "i1086": {"gloss": "grass not to grow"}, "i1282": {"gloss": "to get choked"},
    "i376": {"gloss": "paddy-cleaners, persons hired for fanning paddy"},
    "i392": {"gloss": "full stomach; stomach in digested state"},
    "i515": {"gloss": "curvature; gap in between two joining planks"},
    "i44": {"gloss": "three days from today"}, "i254": {
        "gloss": "quantity marker, prefixed to pronominal adverbs and adjectives"},
    "i1343": {"gloss": "the first flooding in the field"}, "i875": {"gloss": "the person sent out"},
    "i510": {"form": "ba-rəg", "note": "![+ ba-to]"},
    "i534": {"form": "baˀ-lig", "note": "![+ taˀ-maˀ]"},
    "i245": {"note": "#Des.OrOn from Skt.OnnO"},
    "i538": {"gloss": "husband's sister's husband (kinship term); brother (for sister as addressed)",
             "note": "??cf. bõya ; vocative with bõya"},
    "i838": {"gloss": "mallet, club, handle-bar, bamboo stick with the bulb attached; a kind of fish",
             "note": "!M: having the bulb; the fish is Or. gɔɽisɔ"},
    "i595": {"note": "??cf. bsa , hũŋbo , hũbo"},
    "i853": {"note": "!lit. the time when the ground becomes hot (heat-earth-time)??"},
    "i642": {"note": "??"}, "i177": {"note": "??"}, "i1129": {"note": "!feminine form ??"}, "i367": {"note": "??cf. wa-"},
    "i1235": {"note": "![ul@~ +]"}, "i1322": {"note": "??to climb over a fence?"},
    "i1274": {"note": "!FW. ??what kind, relative or interrogative?"},
    "i90": {"note": "!cf. tur, tur-tia"}, "i128": {"note": "!cf. a`-Da"}, "i350": {"note": "![+ tItur]"},
    "i615": {"note": "!cf. -piˀ suffix of many bird names"},
    "i864": {"gloss": "sister (used by female addresser only)"},
}
NO_GLOSS = {"", "G", "G ??", "G--![hilaG +]", "!no VI form"}


def tidy(form: str) -> str:
    """``ɗ`` is the copy's glyph for the list's retroflex D; some capitals were not converted."""
    return form.translate(CAPITALS)


def ascii_word(text: str) -> str:
    for old, new in ASCII:
        text = text.replace(old, new)
    return tidy(text).strip(" .")


def forms(printed: str) -> list[str]:
    text = printed.strip().strip("+").strip()
    text = re.sub(r"\s*\+\s*", " ", text)
    if text == "e/ə/we-nɗiaˀ":
        return ["e-nɖiaˀ", "ə-nɖiaˀ", "we-nɖiaˀ"]
    return [form for piece in re.split(r", ?|/", text) for form in optional(tidy(piece))]


def quoted(text: str) -> str:
    """A remark with its Gtaˀ words in one notation; English words are left alone."""
    text = re.sub(r"(?<=er)`s\b|(?<=ck)`s\b", "'s", text).replace("Des.", "Des. ").replace(";;", "; ").replace("e:ba", "e: ba")
    text = text.replace("%", "")  # marks a botanical name
    words = [ascii_word(piece) if re.search(r"[`@]|[aeiou]~|[a-z][DTRGNO]", piece) else piece
             for piece in re.sub(r"[<>]", "", text.replace("ɗ", "ɖ")).split()]
    text = re.sub(r"\s+([,.;)])", r"\1", " ".join(words)).replace(".,", ",").replace(",,", ", ")
    return text.strip(" .;,")


def explain(note: str) -> tuple[str, str, list[str]]:
    """The note as (note, etymology, tags); only the copy's markers are interpreted."""
    tags, etymology, remarks = [], "", []
    if "??" in note:
        tags.append("uncertain")
    donor = re.search(r"#(Des|D|Or|P|K|Loan)\.\s*([^#!?\[]*)", note)
    if donor:
        name, cited = DONORS[donor[1]], quoted(donor[2].translate(CAPITALS))
        if name is None:  # words compared under an abbreviation that the copy does not explain
            etymology = f"Compared with “{donor[1]}. {cited}”."
        else:
            tags.append("loanword")
            etymology = f"From {name} {cited}".strip() + "." if name else "Marked as a loanword."
        note = note.replace(donor[0], " ")
    if "#asmiya" in note:
        note, etymology = "", "The first part, asmiya, is from Assamese."
    for partner in re.findall(r"\[([^\]]*)\]", note):
        words = [ascii_word(piece) for piece in re.split(r"\+|,,", partner) if piece.strip(" .<>?=")]
        if words:
            remarks.append(f"{'used with' if '+' in partner else 'cf.'} {', '.join(dict.fromkeys(words))}")
    marker = "!"
    for piece in re.split(r"(\?\?|!)", re.sub(r"\[[^\]]*\]\.?", " ", note)):
        if piece in ("??", "!"):
            marker = piece
            continue
        piece = quoted(piece)
        if not re.search(r"\w", piece) or piece in ("M:", "M"):
            continue
        if marker == "??":
            piece = f"query: {piece}".replace("spellg", "spelling")
        elif " " not in piece and piece not in ENGLISH:
            piece = "cf. " + piece.removeprefix("cf.")
        remarks.append(piece)
    return re.sub(r"\bM:[\s.]*", "M: ", "; ".join(remarks)), etymology, tags


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows, audit, used = [], [], set()
    for record in read(HERE / "sealang.tsv"):
        item = record["item"].split(".")[0]
        entry = {"record": f"mahapatra-gta-ms:{item[1:]}", "raw": record, "keys": []}
        audit.append(entry)
        fields = {**record, **FIELDS.get(item, {})}
        if item in FIELDS:
            used.add(item)
        if fields["gloss"].strip() in NO_GLOSS or not fields["form"]:
            entry.update(status="excluded", reason="no gloss in the list")
            continue
        note, etymology, tags = explain(fields["note"])
        gloss, _, other = fields["gloss"].partition("M:")
        if other:
            note = "; ".join(filter(None, [f"M: {other.strip(' .')}", note]))
        base = entry["record"]
        for index, form in enumerate(forms(fields["form"]), 1):
            key = base + (f":v{index}" if index > 1 else "")
            rows.append(row("gt", form, quoted(gloss),
                            f"{SOURCE}[item {item[1:]}]", key, notes=note, etymology=etymology,
                            variant_of=base if index > 1 else "", tags=tags))
            entry["keys"].append(key)
        entry["status"] = "ingested"
    if used != set(FIELDS):
        raise ValueError(f"unused field fixes: {sorted(set(FIELDS) - used)}")
    return rows, audit


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"SEAlang page": {"sha256": SNAPSHOT_SHA256, "retrieved": "2026-12-31"},
              "sealang.tsv": sha256(HERE / "sealang.tsv")}
    summary = finish(STEM, HERE, "mahapatra-gta", rows, audit, seed=SEED, inputs=inputs,
                     install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
