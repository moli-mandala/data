"""Read the cited works out of the references of Sheth's articles.

``sheth_sources`` has the abbreviations of the printed list and matches them exactly.  Not every
reference has them so: the book itself spells some otherwise, and DDSA misreads others.  The table
``sheth_2026/cited-works.tsv`` names both kinds, checked against six scans of the book:

* ``*`` in the first column: a spelling that is no abbreviation at all (``सुअ`` for ``सूअ``), in
  whatever article it stands;
* the key of an article: the very words of a reference in which one abbreviation stands for another
  (``स ६७`` for ``सम ६७``), or in which a sign between two works is lost.  Where the third column is
  empty, the whole bracket names no work: Sheth puts a word of the definition into it (``(कर्म)``), or
  the bracket belongs to the headword or to a quotation.
"""
from __future__ import annotations

import collections
import csv
import importlib.util
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TABLE = HERE / "sheth_2026/cited-works.tsv"


def load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


catalogue = load("sheth_sources", ROOT / "sheth_sources.py")

LETTERS = "\u0900-\u0963\u0970-\u097f\u200c\u200d"
NUMERALS = "०१२३४५६७८९0123456789"
# what may stand after the abbreviation of a work: nothing, a number, a leaf, a commentary
LOCATOR = re.compile(rf"\s*(?:$|[{NUMERALS}.,(—–-]|(?:टी|टि|भा|पत्र|पृ|गा|गाथा|श्लो)(?![{LETTERS}]))")

APART = re.compile(rf"\s*;\s*(?=(?:[—–-]\s*)?(?:टी|टि|भा|पत्र)(?![{LETTERS}]))")
NUMBER = re.compile(f"[{NUMERALS}]")
# "(उप पु ३०)", "(उप १३९ ठी)": misread for "उप पृ" (the pages of the printed Upadeśapada) and "टी"
PLACES = ((re.compile(rf"(?<![{LETTERS}])उप (?:पृपृ|पृ़|पु|पू|पं|प)-? ?(?=[{NUMERALS}])"), "उप पृ "),
          (re.compile(rf"(?<=[{NUMERALS}] )(?:ठी|टो|टीं|ट)(?![{LETTERS}])"), "टी"),
          (re.compile(rf"(?<![{LETTERS}])धर्मं?-? (वि|सं)(?= ?[{NUMERALS}])"), r"धर्मं\1"))
# words of a place that are also abbreviations of works
WITHIN = {"भा", "टी", "टि", "गा", "पृ", "पव", "नि", "वि", "सं", "सर्ग", "सर्गं"}


class CitedWorks:
    def __init__(self, table=TABLE, works=catalogue.WORKS):
        self.spellings, self.passages, self.remarks = {}, collections.defaultdict(list), set()
        with table.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                if row["article"] == "*":
                    assert row["ddsa"] not in self.spellings, row
                    self.spellings[row["ddsa"]] = row["book"]
                elif row["book"]:
                    self.passages[row["article"]].append((row["ddsa"], row["book"]))
                else:
                    self.remarks.add((row["article"], row["ddsa"]))
        self.main, self.plays = ({work["Abbreviation"].split()[0] for work in works if work["Scope"] == scope}
                                 for scope in ("main", "nat"))
        self.name = re.compile(rf"[{LETTERS}]+°?")
        ends = rf"(?=([{LETTERS}]+°?)\s*(?:[;,){NUMERALS}—–-]|(?:पृ|टी|भा)(?![{LETTERS}])|$))"
        self.comma = re.compile(rf",\s*{ends}")
        self.inner = re.compile(rf"\s*[()>]+\s*{ends}")
        self.lost = re.compile(rf"(?:(?<=[{NUMERALS}])|(?<= टी)|(?<= भा))['’:.]?\s+{ends}")
        self.used = set()

    def read(self, article, reference):
        """The reference as one or more texts for ``sheth_sources.reference_tags``."""
        text = re.sub(r"\s+", " ", reference)
        remark = article, text.strip("() ")
        if remark in self.remarks:
            self.used.add(remark)
            return []
        for old, new in self.passages.get(article, ()):
            text, found = re.subn(
                rf"(?<![{LETTERS}{NUMERALS}]){re.escape(old)}(?![{LETTERS}{NUMERALS}])", new, text)
            if found:
                self.used.add((article, old))
        text = text.strip("()।| ")
        for misread, right in PLACES:
            text = misread.sub(right, text)
        # "(उप ७२८; टी)", "(ठा ४, २; पत्र २२६)": the commentary or the leaf of the work before it
        text = APART.sub(" ", text)
        # "(घर वगैरह (वव १, ६": a bracket in the bracket
        text = self.inner.sub(lambda match: "; " if self.known(match.group(1)) else match.group(), text)
        # "(महा, कप्प)": a comma instead of the semicolon between two works
        text = self.comma.sub(lambda match: "; " if self.known(match.group(1)) else match.group(), text)
        # "(सूअ १, ९ पण्ह १, ४)", "(औप प्रासू १५१)": no sign at all between two works
        text = self.lost.sub(lambda match: "; " if self.another(match.group(1)) else match.group(), text)
        text = "; ".join(self.parted(part.strip()) for part in re.split("[;；]", text))
        groups, plays = [[]], False
        for part in re.split("[;；]", text):
            part = self.spelt(part.strip(" ,('‘’"))
            name = self.first(part)
            if name == "नाट":
                rest = self.spelt(part.removeprefix("नाट").lstrip(" .—–-"))
                part, plays = "नाट" + (" — " + rest if rest else ""), True
                if self.first(rest) in self.main - self.plays:
                    # "(नाट — मुद्रा ३९)": a play of the main list, "(नाट — सुपा २७)": misread for "(नाट; सुपा २७)"
                    groups[-1].append("नाट")
                    groups.append([rest])
                    continue
            elif plays and name and (name not in self.plays or name in self.main and not NUMBER.search(part)):
                # "(नाट — मृच्छ ३५; सुपा ३४)", "(नाट — मृच्छ ९४; पाअ)": the main list again after the plays
                groups.append([])
                plays = False
            groups[-1].append(part)
        return ["(" + "; ".join(group) + ")" for group in groups if any(group)]

    def tags(self, article, references):
        """Tags and claims as ``sheth_sources.reference_tags`` gives them.

        A claim keeps the reference as DDSA has it, and in ``read_as`` the text that was matched.
        """
        works, claims = [], []
        for reference in references:
            remark = re.sub(r"\s+", " ", reference).strip("() ")
            if (article, remark) in self.remarks:
                claims.append({"raw": remark, "status": "no-reference", "reference": reference,
                               "reason": "the bracket names no work"})
            for text in self.read(article, reference):
                found, read = catalogue.reference_tags([text])
                works += found
                plain = text.strip("() ") == re.sub(r"\s+", " ", reference).strip("() ")
                claims += [dict(claim, reference=reference, **({} if plain else {"read_as": text})) for claim in read]
        return list(dict.fromkeys(works)), claims

    def check(self, articles):
        """Every passage of these articles must have been found in one of their references."""
        articles = set(articles)
        missed = [(article, old) for article in articles for old, _ in self.passages.get(article, ())
                  if (article, old) not in self.used]
        missed += [key for key in self.remarks if key[0] in articles and key not in self.used]
        if missed:
            raise ValueError(f"cited-works.tsv: passages without a match: {sorted(missed)}")

    def first(self, part):
        match = self.name.match(part)
        return match.group() if match else ""

    def spelt(self, part):
        first = self.first(part)
        rest = part[len(first):]
        # "(दास आदि)" is a remark, and only "(दास ५, १)" names a work
        return (self.spellings.get(first, first) if LOCATOR.match(rest) else first) + rest

    def another(self, name):
        """Whether the word names a work of the main list, and not a place in the work before it."""
        name = name.rstrip("°")
        return bool(name) and name not in WITHIN and self.spellings.get(name, name).split()[0] in self.main

    def parted(self, part):
        first = self.first(part)
        rest = part[len(first):].lstrip()
        if first != "नाट" and self.known(first) and self.another(self.first(rest)) \
                and LOCATOR.match(rest[len(self.first(rest)):]):
            return first + "; " + rest
        return part

    def known(self, name):
        return name in self.spellings or name in self.main or name in self.plays
