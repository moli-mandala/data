"""For tests of source packages whose letter table was reviewed before the house letters for digraphs reached it.

Such a package keeps the table that its review approved. That one leaves the digraphs of the source as they are
printed: kh for kʰ, ts for ʦ, Bailey's underlined s̲h̲ for ś. The table in ``conversion/`` has the rules that
``profile_policy.py`` asks for beside the reviewed ones.
"""

import re
import unicodedata

from pathlib import Path

# Bailey's keys (1908 and 1920) explain the underlined pairs as one sound each. Where the line is missing
# under sh, the same word has it elsewhere (shaṭh, s̲h̲aṭh 'sixty').
BAILEY = (("s\u0332h\u0332", "ś"), ("S\u0332h\u0332", "ś"), ("z\u0332h\u0332", "ź"), ("k\u0332h\u0332", "x"),
          ("K\u0332h\u0332", "x"), ("g\u0332h\u0332", "ɣ"), ("ts", "ʦ"), ("dz", "ʣ"), ("dẓ", "ʣ"), ("sh", "ś"))


def bailey_display(literal: str) -> str:
    """A literal display form of Bailey's in house letters. An h after a stop or an affricate is aspiration."""
    form = unicodedata.normalize("NFC", literal).replace("s\u0331\u1e96", "ś")  # two lines of another kind
    for written, letter in BAILEY:
        form = form.replace(unicodedata.normalize("NFC", written), letter)
    return unicodedata.normalize("NFC", re.sub(r"([kgcjtdṭḍṛpbʦʣz])h", r"\1ʰ", form))


def rules(table: Path) -> dict[str, str]:
    """Grapheme -> house letter."""
    lines = Path(table).read_text(encoding="utf-8").splitlines()[1:]
    return dict(line.split("\t")[:2] for line in lines if "\t" in line)


def keeps_reviewed_rules(table: Path, reviewed: Path, changed: dict[str, str] | None = None) -> bool:
    """Whether a table has every rule of the one that a package's review approved, and beyond them
    only rules for letters that stand together, which cannot change the reading of a single letter.
    ``changed`` names the rules that read otherwise on purpose."""
    now, then = rules(table), rules(reviewed) | (changed or {})
    added = [[c for c in unicodedata.normalize("NFD", g) if not unicodedata.combining(c)] for g in now.keys() - then.keys()]
    return then.items() <= now.items() and all(len(letters) > 1 for letters in added)


def nair_display(printed: str) -> str:
    """A word of Nair's Kerala lists (2013) in house letters: double vowels are long, a line below is a macron below."""
    word = unicodedata.normalize("NFD", printed).lower().strip(".").replace("і", "i")  # one ї is the Ukrainian letter
    word = re.sub(r"([aieou])(\u0303?)\1\2(?![\u0300-\u036f])", lambda m: m[1] + "\u0304" + m[2], word)
    word = re.sub(r"([lnrtd])\u0332", lambda m: m[1] + "\u0331", word)
    for sign, letter in (("s\u030c", "s\u0301"), ("s´", "s\u0301"), ("n\u030c", "ŋ"), ("–", "-"), ("—", "-"), ("+", "-"), ("\\", "")):
        word = word.replace(sign, letter)
    return unicodedata.normalize("NFC", word)
