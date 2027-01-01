"""Where the words come from.

The book gives no etymologies, so these links are Jambu's own. ``links.csv`` has a line for each word whose origin is known:

* ``etyma``: entries of Turner's *Comparative Dictionary of the Indo-Aryan Languages*, the likeliest one first; or a Sanskrit
  word that Turner lacks and Jambu has as a source of Dravidian loans (``loan-…``); or the key of a source word in Sen's
  etymological dictionary; or the ID of a word of another modern language;
* ``relation``: ``inherited``, ``borrowed``, with ``lender`` from which language, or ``derived``: formed in Bengali from the word
  that ``compared`` names;
* ``basis``: ``turner`` = Turner's entry has the Bengali word; ``sanskrit`` = the word is spelled like a Sanskrit word in Turner's
  entry; ``sen`` = Sen gives this etymology; ``jambu`` = Sen has the same word, and Jambu gives it this origin;
* ``compared``: the word there, its meaning and, where the etymon does not say it, the place: Sen's page or Turner's number;
* ``reason``: why the relation or the number is not the one that ``basis`` suggests, or how the two words differ. If it begins with
  "Turner is not sure" or "Sen is not sure", the word gets the tag ``uncertain``.

``candidates.csv`` has the words that were compared and not linked. README.md says how both were made.
"""

from __future__ import annotations

import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from rows import SOURCE, Rows

HERE = Path(__file__).parent
SEN = "sen1971bengali"
SIDECAR_FIELDS = ["Form_ID", "Etymon_ID", "Kind", "Rank", "Status", "Source", "Notes", "Pos"]
KINDS = {"inherited": "reflex", "borrowed": "borrowed", "derived": "derived"}


@dataclass(frozen=True)
class Link:
    key: str
    word: str
    etyma: str
    relation: str
    lender: str
    basis: str
    compared: str
    reason: str

    @property
    def in_table(self) -> bool:
        """The forms table holds one entry of Turner's, one Sanskrit word or one source word that Sen names, without the source of the
        link. All others go to the sidecar, also a loan from a section such as 97-2x or 12958a-2: a build drops such numbers from
        Borrowed_From_Key without an error. The sidecar in turn does not take Sen's source words, because they have no origin."""
        numbers = r"\d\S*" if self.relation == "inherited" else r"\d+(-\d+|[a-z]?)|loan-\S+"
        return self.etyma.startswith(SEN) or (
            self.basis in ("turner", "sanskrit") and self.relation != "derived" and bool(re.fullmatch(numbers, self.etyma)))

    @property
    def uncertain(self) -> bool:
        return " is not sure" in self.reason

    @property
    def tags(self) -> list[str]:
        loan = ["loanword", f"loan:{self.lender}"] if self.relation == "borrowed" else []
        return loan + ["uncertain"] * self.uncertain


def read_table(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def add_links(rows: Rows, links: list[Link]) -> None:
    """A word with an etymon of its own hangs on that and not on another word of the book. The variants of a loan are loans."""
    tags = {}
    for link in links:
        row = rows.by_key.get(link.key)
        if row is None or row.native != link.word or row.variant_of or link.key in tags:
            raise ValueError(f"links.csv does not fit the rows: {link}")
        tags[link.key] = link.tags
        row.derived_from = []
        if link.in_table and link.relation == "inherited":
            row.inherited_from = link.etyma
        elif link.in_table:
            row.borrowed_from = link.etyma if link.etyma.startswith(SEN) else f"id:{link.etyma}"
    for row in rows.rows:
        row.tags += tags.get(row.variant_of or row.key, [])


# ---------------------------------------------------------------- links that the forms table cannot hold

def permanent_ids(rows: Rows, keys: set[str], stem: str, repository: Path) -> dict[str, str]:
    """{key: ID} of words of this book (``p1:e1``).

    A build gives a new row an ID that follows from its Entry_Key and its place in the file; later builds keep that ID.
    """
    if str(repository) not in sys.path:
        sys.path.append(str(repository))
    from assign_form_ids import fingerprint, mint_id

    places = {f"{SOURCE}:{row.key}": index for index, row in enumerate(rows.rows) if row.key in keys}
    ids = {}
    with (repository / "data/form-identities.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["Status"] == "active" and row["Source_Key"] in places:
                ids[row["Source_Key"].removeprefix(f"{SOURCE}:")] = row["Form_ID"]
    for name, index in places.items():
        ids.setdefault(name.removeprefix(f"{SOURCE}:"), mint_id(fingerprint({}, name), f"{stem}-{index}", set()))
    if missing := keys - ids.keys():
        raise ValueError(f"no ID for {sorted(missing)}")
    return ids


def sidecar(rows: Rows, links: list[Link], stem: str, repository: Path) -> list[dict[str, str]]:
    """The rows of data/other/forms/etymologies/20261231-biswas-bengali.csv"""
    links = [link for link in links if not link.in_table]
    ids, out = permanent_ids(rows, {link.key for link in links}, stem, repository), []
    for link in links:
        places, word = re.findall(r"\[([^\]]*)\]", link.compared), link.compared.rsplit(" [", 1)[0]
        for rank, etymon in enumerate(link.etyma.split(), 1):
            if link.basis == "sen":
                source, note = f"{SEN}[{places[rank - 1]}]", f"Sen gives this origin for {word}"
            elif link.basis == "jambu":
                source, note = f"{SEN}[{places[0]}]", f"the same word as Sen's {word}, for which Jambu gives this origin"
            elif etymon.startswith("f_"):
                hindi_only = word.startswith("H. ")
                source, note = f"CDIAL[{places[0]}]", "the Hindi word there" if hindi_only else f"Turner gives {word} as a loan"
            elif link.relation == "derived":
                source, note = f"CDIAL[{etymon.split('-')[0]}]", link.reason or f"formed from {word}, which Turner lists there"
            else:
                source, note = f"CDIAL[{etymon.split('-')[0]}]", "Turner lists the word under this entry too" if rank > 1 else ""
            out.append(dict(zip(SIDECAR_FIELDS, (
                ids[link.key], etymon, KINDS[link.relation], str(rank), "uncertain" if link.uncertain else "accepted", source, note, ""))))
    return out
