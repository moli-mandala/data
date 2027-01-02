"""Put inherited Nuristani words under Proto-Indo-Iranian and mark the others as loans.

Turner files Nuristani words under his Indo-Aryan headwords, and the sources on Nuristani are
matched to his numbers.  But Nuristani is a branch beside Indo-Aryan and Iranian: an Indo-Aryan word
can only have been lent to it, and what it inherited comes from Proto-Indo-Iranian (Aryaman Arora's
decision of 2027-01-01).  ``data/nuristani_origins.csv`` says for each entry which of its Nuristani
words are which, with the source of that reading:

    inherited  ``reflex`` of the Proto-Indo-Iranian form, or of the Proto-Nuristani form that
               continues it; a word of several parts has a ``component`` link to each of them
    borrowed   ``borrowed`` from the entry, or from the word that the row names instead
    loanword   a loan whose source word Jambu lacks: the tag ``loanword`` and no link
    unknown    no link

Rows with the status ``uncertain`` name the likelier reading.  Its words get the tag ``uncertain``
and keep the other reading as a link of rank 2.  The parts of a compound and the base of a derived word
follow the same rows: an inherited part leads to its Proto-Indo-Iranian form, a borrowed one to the entry.

``data/strand_piir.csv`` spells the Proto-Indo-Iranian forms of Strand's lexicon like all others, or
names the entry that has the same form already.

This is the last step on the graph before the Dravidian loans, after permanent IDs and the curated
links.  A curated link that already leads to a Proto-Indo-Iranian form or names a source word stays.
An entry without a row keeps its Nuristani words, with the tag ``etymology-group``; the command
``uv run python nuristani_origins.py`` lists such entries in the built tables.
"""
from __future__ import annotations

import csv
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORIGINS = "data/nuristani_origins.csv"
ORIGIN_FIELDS = ["Entry_ID", "Headword", "Meaning", "Origin", "Status", "Etymon_ID", "Etymon_Form",
                 "Words", "Source", "Note"]
STRAND = "data/strand_piir.csv"
STRAND_FIELDS = ["Strand_ID", "Printed", "Gloss", "Form", "Etymon_ID", "Etymon_Form"]
GROUP_TAG = "etymology-group"
GROUP_NOTE = "grouping:cdial; no decision on its origin yet"
COMPARISON_PREFIX = "nuristani:"
ATTESTATION_KINDS = ("reflex", "borrowed", "variant")
READER = "claude-opus-5-6"  # who extended a printed reading to words that the source does not name
OLDER = {"PNur", "Indo-ir", "IE"}  # what a Nuristani word can be inherited from
KATI = {"Kt", "Kam", "Bashg", "Kaf"}  # names that the sources use for dialects of one language
LANGUAGES = {"PNur", "Ash", "Wg", "Gmb", "Pr", *KATI}
SECTION = re.compile(r"(\d+[a-z]?)-\d+x?")  # the address of a numbered form in one of Turner's entries


# ------------------------------------------------------------------------------ the tables


def read_table(path, fields):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != fields:
            raise ValueError(f"{path} columns are {reader.fieldnames!r}, expected {fields!r}")
        return list(reader)


def read_origins(root=ROOT):
    """Return the rows of the origin table after checking that each can be applied."""
    path = root / ORIGINS
    rows = read_table(path, ORIGIN_FIELDS)
    named = defaultdict(Counter)
    for number, row in enumerate(rows, 2):
        words = row["Words"].split(";")
        named[row["Entry_ID"]].update(words)
        problem = None
        if row["Origin"] not in {"inherited", "borrowed", "loanword", "unknown"}:
            problem = "unknown origin"
        elif row["Status"] not in {"accepted", "uncertain"}:
            problem = "unknown status"
        elif row["Etymon_ID"] and row["Origin"] in {"loanword", "unknown"}:
            problem = "an etymon without a link"
        elif row["Origin"] == "borrowed" and ";" in row["Etymon_ID"]:
            problem = "two sources of one loan"
        elif row["Origin"] == "inherited" and not row["Etymon_ID"] and row["Status"] != "uncertain":
            problem = "inherited without an etymon"
        elif not row["Source"] or not all(re.fullmatch(r"[\w-]+(\[[^\]]+\])?", source)
                                          for source in row["Source"].split(";")):
            problem = "invalid source"
        elif not all(re.fullmatch(r"f_\w+", word) or row["Entry_ID"] and word in {"others", *LANGUAGES}
                     for word in words):
            problem = "invalid words"
        if problem:
            raise ValueError(f"{path}, line {number}: {problem}")
    for entry, words in named.items():
        if max(words.values()) > 1 or (entry and "others" not in words):
            raise ValueError(f"{path}: entry {entry!r} names words twice or not all of them")
    return rows


def read_catalog(root=ROOT):
    """Return ``{old form: entry}`` and ``{blank placeholder: entry}``, by their IDs in the sources."""
    heads, placeholders = {}, {}

    def put(mapping, child, entry):
        if mapping.setdefault(child, entry) != entry:
            raise ValueError(f"Two entries for {child}: {mapping[child]} and {entry}")

    with (root / "data/nuristani_cognates.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            put(heads, row["Proto_Nuristani_ID"], row["Indo_Aryan_ID"])
            put(placeholders, row["Ancestor_ID"], row["Indo_Aryan_ID"])
    for name, column, entry in (
        ("nuristani_borrowings.csv", "Proto_Nuristani_ID", "Indo_Aryan_ID"),
        ("nuristani_cdial_groups.csv", "Group_ID", "CDIAL_ID"),
    ):
        with (root / "data" / name).open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                put(heads, row[column], row[entry])
    return heads, placeholders


# ------------------------------------------------------------------------------ comparing words


CONSONANTS = str.maketrans({
    "ʦ": "c", "ċ": "c", "ć": "c", "ʣ": "z", "ʒ": "z", "ž": "z", "ʐ": "z", "č": "č", "ǰ": "j",
    "ɣ": "g", "ʂ": "s", "ŋ": "n", "ɽ": "r", "ḷ": "l", "w": "v",
})


def consonants(word):
    """The consonants of a word without the differences between the transcriptions of its sources."""
    word = word.lower().replace("j̈", "z").translate(CONSONANTS)
    word = "".join(c for c in unicodedata.normalize("NFD", word) if c.isalpha())
    word = word.replace("dz", "z").replace("ts", "c")
    return re.sub(r"(.)\1+", r"\1", re.sub(r"[aeiouyəɨɔæǝɐʉʌʔhɑɪʊøɛœ]", "", word))


def language_group(language):
    return "Kati" if language in KATI else language


# ------------------------------------------------------------------------------ the graph


class Placement:
    """One run of the step over the word table and the links; see :func:`place_words`."""

    def __init__(self, forms, edges, aliases, nuristani):
        self.by_id = {row["ID"]: row for row in forms}
        self.edges, self.aliases, self.nuristani = edges, aliases, nuristani
        self.link = {edge["Child_ID"]: edge for edge in edges
                     if str(edge["Rank"]) == "1" and edge["Kind"] in ATTESTATION_KINDS}
        self.changed = Counter()

    def own(self, address):
        """The node that an ID of a source belongs to now."""
        if address not in self.by_id:
            address = self.aliases.get(address, address)
        return address

    def find(self, address):
        """The same, after redirects; an address that leads nowhere is an error."""
        seen = set()
        address = self.own(address)
        while self.by_id.get(address, {}).get("Redirect"):
            if address in seen:
                raise ValueError(f"Redirect cycle at {address}")
            seen.add(address)
            address = self.own(self.by_id[address]["Redirect"])
        if address not in self.by_id:
            raise ValueError(f"No entry {address}, which a table on Nuristani names")
        return address

    def language(self, node):
        return self.by_id[node]["Language_ID"] if node in self.by_id else ""

    def add_tag(self, node, tag):
        row = self.by_id[node]
        row["Tags"] = " ".join(dict.fromkeys([*row.get("Tags", "").split(), tag]))

    def spell_strand(self, rows):
        """Respell Strand's Proto-Indo-Iranian forms and return the ones that repeat an entry."""
        repeated = {}
        for row in rows:
            node = self.own(row["Strand_ID"])
            if node not in self.by_id or self.language(node) != "Indo-ir":
                raise ValueError(f"{row['Strand_ID']} is no Proto-Indo-Iranian form of Strand's")
            if row["Etymon_ID"]:
                repeated[node] = self.find(row["Etymon_ID"])
            else:
                self.by_id[node].update(Form=row["Form"], Original=row["Printed"].lstrip("*"))
        return repeated

    def entry_of(self, node):
        """The Indo-Aryan entry that a Nuristani word stands under before this step, if any.

        A loan from a named word and a word that a source puts under a Proto-Indo-Iranian form stay.
        """
        if node in self.heads:
            return self.heads[node]
        edge = self.link.get(node)
        if edge is None or edge["Kind"] == "borrowed":
            return None
        parent = edge["Parent_ID"]
        if edge["Source"] and self.language(parent) == "Indo-ir":
            return None
        if parent in self.heads:
            return self.heads[parent]
        if parent in self.placeholders:
            return self.placeholders[parent]
        return self.find(parent) if self.language(parent) == "Indo-Aryan" else None

    def read(self, rows):
        """Resolve the table to ``{entry: [(words, reading)]}``; see :meth:`rows_on`."""
        readings = defaultdict(list)
        for row in rows:
            etyma = tuple(self.find(i) for i in row["Etymon_ID"].split(";") if i)
            reading = dict(origin=row["Origin"], uncertain=row["Status"] == "uncertain", etyma=etyma,
                           source=row["Source"])
            entry = self.find(row["Entry_ID"]) if row["Entry_ID"] else ""
            words = {self.own(word) for word in row["Words"].split(";")}
            readings[entry].append((words, reading))
        self.readings = readings

    def whole(self, entry):
        """The entry that a numbered section belongs to, or the entry itself."""
        section = SECTION.fullmatch(entry)
        return self.find(section[1]) if section and section[1] in self.by_id else entry

    def rows_on(self, entry):
        """What the table says about the words of an entry. A section without rows follows its whole entry."""
        return self.readings.get(entry) or self.readings.get(self.whole(entry), [])

    def reading_of(self, node, rows, edge=None):
        """The reading of one word: a row that names it, then its language, then all the others.

        READER is named too where the source does not say that this word is one of those it means.
        """
        edge = edge or self.link.get(node, {})
        extended = READER in edge.get("Source", "") and edge["Parent_ID"] not in self.heads
        for key in (node, self.language(node), "others"):
            for words, reading in rows:
                if key in words:
                    if (extended or key == "others") and READER not in reading["source"]:
                        reading = dict(reading, source=f"{reading['source']};{READER}")
                    return reading
        return None


def same_origin(one, other):
    return (one["origin"], one["etyma"]) == (other["origin"], other["etyma"])


def cite_entry(row, entry):
    """Name the entry in the citation of a word that Turner lists there and that now leaves it."""
    number = re.match(r"\d+[a-z]?", entry)
    if number:
        row["Source"] = re.sub(r"(?:^|(?<=;))CDIAL(?=;|$)", f"CDIAL[{number[0]}]", row.get("Source", ""))


def place_words(forms, edges, catalog, origins, strand, aliases, nuristani):
    """Mutate forms and edges in place.

    Returns how many words got which link, and the rows of ``cldf/comparisons.csv`` that lead from
    Turner's entries to the Proto-Indo-Iranian forms of the words that he lists there.
    """
    p = Placement(forms, edges, aliases, nuristani)
    heads, placeholders = catalog
    p.heads = {p.own(head): p.find(entry) for head, entry in heads.items()}
    p.placeholders = {p.own(i): p.find(entry) for i, entry in placeholders.items()
                      if p.own(i) in p.by_id}
    for node in p.placeholders:
        if p.by_id[node].get("Form") or p.language(node) != "Indo-ir":
            raise ValueError(f"{node} is no blank placeholder")
    moved = {**p.placeholders, **p.spell_strand(strand)}
    for node, target in moved.items():
        p.by_id[node].update(Redirect=target, Status="entry")
    p.read(origins)

    # Every word that stands under an entry, and what the table says about it.
    entry, reading, variants = {}, {}, []
    for row in forms:
        node = row["ID"]
        if row["Language_ID"] not in nuristani or row.get("Redirect"):
            continue
        edge = p.link.get(node)
        above = p.language(edge["Parent_ID"]) if edge else ""
        if edge and edge["Kind"] == "variant" and above in nuristani - {"PNur"}:
            variants.append(node)  # follows the word that it is a variant of
        elif (at := p.entry_of(node)) is not None:
            entry[node] = at
            reading[node] = p.reading_of(node, p.rows_on(at))
        elif edge and edge["Kind"] == "reflex" and above not in OLDER | nuristani:
            edge["Kind"] = "borrowed"
            p.changed["borrowed from another language"] += 1

    def own_head(node):
        """The Proto-Nuristani form that a source puts the word under, if it has the same origin."""
        head = p.link[node]["Parent_ID"] if node in p.link else ""
        agrees = reading[node] and reading.get(head) and same_origin(reading[node], reading[head])
        return head if agrees else ""

    # The words under each such form, to find the one that another source's record of a word repeats.
    records, heads_of = defaultdict(set), defaultdict(list)
    for node in reading:
        if head := own_head(node):
            if head not in records:
                heads_of[entry[head]].append(head)
            word = p.by_id[node]
            records[head].add((language_group(word["Language_ID"]), consonants(word["Form"])))

    def old_form(node):
        """The Proto-Nuristani form for a word, and the source of that link."""
        if p.language(node) == "PNur":
            return "", ""
        if head := own_head(node):
            return head, p.link[node]["Source"]
        word = (language_group(p.language(node)), consonants(p.by_id[node]["Form"]))
        found = [head for head in {*heads_of[entry[node]], *heads_of[p.whole(entry[node])]}
                 if word in records[head] and same_origin(reading[node], reading[head])]
        return (found[0], f"strand;{READER}") if len(found) == 1 else ("", "")

    def inherited_form(of):
        """The Proto-Indo-Iranian form behind an entry, for a loan that may be inherited."""
        for _, its in p.rows_on(of):
            if its["origin"] == "inherited" and len(its["etyma"]) == 1:
                return its["etyma"][0]
        above = ancestry(of, p.link, moved)
        return next((i for i in above if p.language(i) == "Indo-ir"), "")

    links = {}
    for node, its in reading.items():
        own, at, row = [], entry[node], p.by_id[node]

        def add(parent, kind, source, rank=1, pos="", note=""):
            own.append(dict(Child_ID=node, Parent_ID=parent, Kind=kind, Rank=str(rank),
                            Pos=str(pos), Source=source, Note=note))

        row["Tags"] = " ".join(t for t in row.get("Tags", "").split() if t != GROUP_TAG)
        if its and its["uncertain"]:
            p.add_tag(node, "uncertain")
        if its is None or its["origin"] == "inherited" and not its["etyma"]:
            add(at, "reflex", its["source"] if its else "", note=GROUP_NOTE)
            p.add_tag(node, GROUP_TAG)
            p.changed["without a decision"] += 1
        elif its["origin"] == "inherited":
            head, source = old_form(node)
            if head:
                add(head, "reflex", source)
            elif len(its["etyma"]) == 1:
                add(its["etyma"][0], "reflex", its["source"])
            else:
                for pos, etymon in enumerate(its["etyma"], 1):
                    add(etymon, "component", its["source"], pos=pos)
            if its["uncertain"]:
                add(at, "borrowed", its["source"], rank=2)
            p.changed["inherited"] += 1
        elif its["origin"] == "borrowed":
            add(its["etyma"][0] if its["etyma"] else at, "borrowed", its["source"])
            if its["uncertain"] and (other := inherited_form(at)):
                add(other, "reflex", its["source"], rank=2)
            p.changed["borrowed"] += 1
        else:
            head, source = old_form(node)
            if head:
                add(head, "reflex", source)
            if its["origin"] == "loanword":
                p.add_tag(node, "loanword")
            p.changed["without a source word"] += 1
        links[node] = own
        row["Status"] = "" if own else "entry" if row["Language_ID"] == "PNur" else "unlinked"
        if not any(link["Parent_ID"] == at and link["Rank"] == "1" for link in own):
            cite_entry(row, at)
    for node in variants:
        main = p.link[node]["Parent_ID"]
        if main in links and "CDIAL[" in p.by_id[main].get("Source", ""):
            cite_entry(p.by_id[node], entry[main])

    for edge in p.edges:
        node, part = edge["Child_ID"], edge["Parent_ID"]
        if edge["Kind"] not in {"component", "derived"} or p.language(node) not in nuristani:
            continue
        its = p.reading_of(node, p.rows_on(p.find(part)), edge) if p.language(part) == "Indo-Aryan" else None
        if its and its["origin"] == "inherited" and len(its["etyma"]) == 1:
            edge.update(Parent_ID=its["etyma"][0], Source=its["source"])
            if its["uncertain"]:
                p.add_tag(node, "uncertain")

    for words, _ in p.readings[""]:
        for node in [*words, *(i for i, edge in p.link.items() if edge["Parent_ID"] in words)]:
            p.add_tag(node, "loanword")

    rebuild_edges(p, links, moved)
    return p.changed, comparisons(p)


def ancestry(node, link, moved=()):
    """A node and everything above it by accepted links."""
    seen = []
    while node and node not in seen:
        seen.append(node)
        node = link[node]["Parent_ID"] if node in link else ""
        if node in moved:
            node = moved[node]
    return seen


def rebuild_edges(p, links, moved):
    """Put the new links in place of the old ones, and lead links to a redirected node on."""
    kept = [link for own in links.values() for link in own]
    for edge in p.edges:
        child = edge["Child_ID"]
        if child in moved or child in links and edge is p.link.get(child):
            continue
        if edge["Parent_ID"] in moved:
            edge["Parent_ID"] = moved[edge["Parent_ID"]]
            if edge["Parent_ID"] == child:  # an Indo-Aryan entry and its former placeholder
                if edge is p.link.get(child):
                    p.by_id[child]["Status"] = "entry"
                continue
        if (edge["Kind"] == "reflex" and p.language(child) in p.nuristani
                and p.language(edge["Parent_ID"]) not in OLDER | p.nuristani):
            edge["Kind"] = "borrowed"  # a second proposal of the word's source
        kept.append(edge)
    accepted = {(edge["Child_ID"], edge["Parent_ID"]) for edge in kept if str(edge["Rank"]) == "1"}
    unique = {}
    for edge in kept:
        pair = edge["Child_ID"], edge["Parent_ID"]
        if str(edge["Rank"]) == "1" or pair not in accepted:
            place = (edge["Kind"], str(edge["Rank"]), str(edge.get("Pos", "")))
            unique.setdefault((*pair, *place), edge)
    p.edges[:] = sorted(unique.values(), key=lambda e: (
        e["Child_ID"], e["Kind"], int(e["Rank"] or 1), int(e.get("Pos") or 0), e["Parent_ID"]))


def comparisons(p):
    """Lead from Turner's entries to the old forms of the Nuristani words that he lists there."""
    link, parts = {}, defaultdict(list)
    for edge in p.edges:
        if str(edge["Rank"]) == "1":
            if edge["Kind"] in ATTESTATION_KINDS:
                link[edge["Child_ID"]] = edge
            elif edge["Kind"] == "component":
                parts[edge["Child_ID"]].append(edge["Parent_ID"])
    pairs = set()
    for row in p.by_id.values():
        number = re.search(r"(?:^|;)CDIAL\[(\d+[a-z]?)\]", row.get("Source", ""))
        if not number or row["Language_ID"] not in p.nuristani:
            continue
        above = ancestry(row["ID"], link)
        known = ancestry(p.find(number[1]), link)
        pairs.update((number[1], i) for i in [*above, *parts[above[-1]]]
                     if p.language(i) == "Indo-ir" and i not in known)
    return [dict(
        ID=f"{COMPARISON_PREFIX}{number}:{etymon}", Entry_ID=p.find(number), Compared_Entry_ID=etymon,
        Relation="related", Direction="undetermined", Confidence="high", Source=f"CDIAL[{number}]",
        Evidence=f"Turner lists Nuristani words of this origin under {p.by_id[p.find(number)]['Form']}.",
    ) for number, etymon in sorted(pairs)]


def apply_to_build(forms, edges_path, aliases, root=ROOT):
    """The hook of assign_form_ids.py, which passes the word table that it has in memory."""
    from edges_build import EDGES_HEADER, validate_edge_dicts

    with (root / "cldf/languages.csv").open(encoding="utf-8") as stream:
        nuristani = {row["ID"] for row in csv.DictReader(stream) if row["Clade"] == "Nuristani"}
    with edges_path.open(encoding="utf-8", newline="") as stream:
        edges = list(csv.DictReader(stream))
    changed, compared = place_words(
        forms, edges, read_catalog(root), read_origins(root), read_table(root / STRAND, STRAND_FIELDS),
        aliases, nuristani,
    )
    validate_edge_dicts(edges, {row["ID"]: row.get("Status", "") for row in forms})
    with edges_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=EDGES_HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(edges)
    add_comparisons(compared, edges_path.parent / "comparisons.csv")
    return changed


def add_comparisons(rows, path):
    """Put the rows in place of the ones that an earlier run wrote."""
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        kept = [row for row in reader if not row["ID"].startswith(COMPARISON_PREFIX)]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted([*kept, *rows], key=lambda row: row["ID"]))


def undecided(root=ROOT):
    """Return ``{entry: words}`` for the entries of the built tables that have no row yet."""
    with (root / "cldf/forms.csv").open(encoding="utf-8", newline="") as stream:
        waiting = {row["ID"]: f"{row['Language_ID']} {row['Form']}" for row in csv.DictReader(stream)
                   if GROUP_TAG in row["Tags"].split()}
    found = defaultdict(list)
    with (root / "cldf/edges.csv").open(encoding="utf-8", newline="") as stream:
        for edge in csv.DictReader(stream):
            if edge["Child_ID"] in waiting and edge["Rank"] == "1":
                found[edge["Parent_ID"]].append(waiting[edge["Child_ID"]])
    return found


if __name__ == "__main__":
    for entry, words in sorted(undecided().items()):
        print(entry, ", ".join(words), sep="\t")
