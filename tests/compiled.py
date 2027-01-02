"""Look up a source's words and links in the compiled tables.

A word is found by its entry key through the registry of permanent IDs, data/form-identities.csv.
"""

import csv
import unicodedata
import warnings
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import section_addresses
from etymology_assignments import ACCEPTED, ORIGIN, changed_since_build, in_force, read_assignments, with_own_origin
from originals import NotCheckedHere
from turner_sections import KINDS, PLACE

DATA = Path(__file__).resolve().parents[1]


def _read(path):
    with (DATA / path).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


@lru_cache(maxsize=1)
def form_ids():
    """Entry key -> permanent ID. An entry of data/other/params has no key and goes by its name (pkus-14)."""
    return {row["Source_Key"] or row["Legacy_ID"]: row["Form_ID"]
            for row in _read("data/form-identities.csv") if row["Status"] == "active"}


@lru_cache(maxsize=1)
def word_ids():
    """Entry key -> permanent ID of the word that has the entry now: its own, or the one that it was joined with."""
    now = {row["Legacy_ID"]: row["Form_ID"] for row in _read("cldf/old-addresses.csv")}
    joined = {row["Source_Key"]: now[row["Form_ID"]] for row in _read("data/form-identities.csv")
              if row["Status"] != "active" and row["Source_Key"] and row["Form_ID"] in now}
    return joined | form_ids()


@lru_cache(maxsize=1)
def rows_without_a_word():
    """Entry keys of the rows that data/other/form-corrections.csv leaves out of the tables, such as "no data"."""
    return {row["Entry_Key"] for row in _read("data/other/form-corrections.csv") if row["Action"] == "drop"}


def words_of(entry_keys):
    """IDs of the words that the rows with these entry keys are now, in one set for all of them.

    A row that the build joined with another one of its village is the word of both. A cell with two answers has a
    word for each, and the key of a later one is that of the cell with ":variant:2" behind it.
    """
    keys, ids = set(entry_keys), word_ids()
    missing = sorted(keys - ids.keys() - rows_without_a_word())
    assert not missing, (len(missing), missing[:5])
    return {word for key, word in ids.items() if key in keys or key.split(":variant:")[0] in keys}


@lru_cache(maxsize=1)
def _articles():
    return {row["Addendum_ID"]: row["Main_ID"] for row in _read("cldf/merges.csv")}


def article(entry):
    """The entry that has the words of an entry in the tables. One of Turner's Addenda that is joined with its
    article only redirects, and the build leads its words to the article."""
    return _articles().get(entry, entry)


def unsettled_links(source):
    """IDs of a source's words whose link is called uncertain. The build tags them so."""
    path = Path("data/other/forms/etymologies") / f"{source}.csv"
    rows = _read(path) if (DATA / path).exists() else ()
    return {row["Form_ID"] for row in rows if row["Status"] == "uncertain"} | _unsettled_in_own_sets()[source]


@lru_cache(maxsize=1)
def _links():
    links = defaultdict(list)
    for row in _read("cldf/edges.csv"):
        links[row["Child_ID"]].append(row)
    return links


def links_of(form_id):
    """The rows of cldf/edges.csv that lead from a word to its parents."""
    return _links().get(form_id, [])


@lru_cache(maxsize=1)
def _in_own_sets():
    """What Jambu says itself about the origin of words: the files of data/cognate-sets. They stand above the files of the sources.

    A word is left out as long as its origin there is not in the tables. Only a file that is new or has changed since the
    last build can have such words.
    """
    rows = read_assignments(sorted((DATA / "data/cognate-sets").glob("*-words.csv")))
    words = {row["Form_ID"] for row in rows}
    built = {(row["Child_ID"], row["Parent_ID"]) for row in _read("cldf/edges.csv") if row["Child_ID"] in words and row["Rank"] == "1"}
    later = set(changed_since_build())
    waiting = {row["Form_ID"] for row in rows if row.path in later and row["Rank"] == "1"
               and ((row["Form_ID"], row["Etymon_ID"]) in built) != (row["Status"] in ACCEPTED)}
    return [row for row in rows if row["Form_ID"] not in waiting]


@lru_cache(maxsize=1)
def _own_set_links():
    links = defaultdict(set)
    for row in _in_own_sets():
        if row["Status"] in ACCEPTED:
            links[row["Form_ID"]].add((row["Kind"], row["Etymon_ID"]))
    return links


def without_version(rows):
    """Rows of an etymology file with the cited works alone as their Source, without the version of Claude that worked the link out."""
    from etymology_assignments import VERSION

    return [{**row, "Source": VERSION.sub("", row["Source"])} for row in rows]


def own_set_links(form_id):
    """The (kind, parent) pairs that a word of a dictionary has from Jambu's own cognate sets and not from the dictionary."""
    return _own_set_links().get(form_id, set())


@lru_cache(maxsize=1)
def _with_own_origin():
    return with_own_origin(_in_own_sets())


@lru_cache(maxsize=1)
def _moved():
    """What has its words elsewhere now, as far as the tables have none under it any more.

    Those are the entries and words that Jambu joined with another one (data/editorial-changes.csv), the forms of Strand's
    that another entry has already (data/strand_piir.csv), and the sections of Turner's entries that the build no longer
    makes (data/cdial/section-addresses.csv)."""
    parents = {link["Parent_ID"] for links in _links().values() for link in links}
    joined = {row["ID"]: row["Into"] for row in _read("data/editorial-changes.csv")}
    joined |= {row["Strand_ID"]: row["Etymon_ID"] for row in _read("data/strand_piir.csv") if row["Etymon_ID"]}
    # An entry that no dictionary numbers has a permanent ID, and the build writes that one into the etymology files.
    names = {*joined, *joined.values()}
    own = {row["Legacy_ID"]: row["Form_ID"] for row in _read("cldf/form-id-aliases.csv") if row["Legacy_ID"] in names}
    moved = {address: own.get(into, into) for name, into in joined.items() for address in (name, own.get(name, name))}
    return {name: entry for name, entry in (section_addresses.leads() | moved).items() if name not in parents}


def home(entry):
    """The entry that has the words of this one in the tables. The build leads those of an addendum that Turner puts to
    an entry of his main part to that entry, and those of a joined entry or of a section that is gone to the other one."""
    entry = article(entry)
    while entry in _moved():
        entry = article(_moved()[entry])
    return entry


def place(form_id, kind, entry):
    """The parent that a word has in the tables, where its source links it to this entry: the one that has the words of the
    entry now, or if that is a whole entry of Turner's, perhaps the section in it that turner_sections.py found."""
    entry = home(entry)
    parents = [link["Parent_ID"] for link in links_of(form_id) if link["Kind"] == kind and link["Rank"] == "1"]
    sections = [parent for parent in parents if (found := PLACE.fullmatch(parent)) and found[1] == entry and found[2]]
    return sections[0] if kind in KINDS and sections and entry not in parents else entry


def as_built(form_id, links):
    """The (kind, parent) pairs of a word in the tables, where its source gives it ``links``.

    An origin that Jambu gives the word itself stands in place of the source's. Both may be an entry that has its words
    elsewhere now, and a word that is linked to a whole entry of Turner's may stand in one of its sections."""
    if form_id in _with_own_origin():
        links = {link for link in links if link[0] not in ORIGIN}
    return {(kind, place(form_id, kind, parent)) for kind, parent in {*links, *own_set_links(form_id)}}


@lru_cache(maxsize=1)
def _unsettled_in_own_sets():
    """Source file -> its words in these sets whose link is uncertain."""
    from etymology_assignments import SidecarResolver

    words, by_source = {row["Form_ID"] for row in _in_own_sets() if row["Status"] == "uncertain"}, defaultdict(set)
    if words:
        origin = SidecarResolver(row for row in _read("data/form-identities.csv") if row["Form_ID"] in words)
        for word in words:
            by_source[origin.path_for(word).stem].add(word)
    return by_source


@lru_cache(maxsize=1)
def _curated():
    """Links that a person or another work added to a source: data/other/forms/etymologies and data/cognate-sets."""
    curated = defaultdict(set)
    sidecars = read_assignments(sorted((DATA / "data/other/forms/etymologies").glob("*.csv")))
    for row in in_force([*sidecars, *_in_own_sets()]):
        if row["Status"] in ACCEPTED:
            curated[row["Form_ID"]].add((row["Etymon_ID"], row["Kind"]))
    return curated


def curated_links(form_id):
    """The (parent, kind) pairs that the etymology files give a word."""
    return _curated().get(form_id, set())


@lru_cache(maxsize=1)
def awaiting_rebuild():
    """(word, parent, kind) of the curated links that the tables lack because they were added after the last build.

    The build writes down which files of curated links it has read. One that is new or has changed since
    may hold links that come into the tables only with the next rebuild; those of all others have to be there.
    """
    built = {(child, link["Parent_ID"], link["Kind"]) for child, links in _links().items() for link in links}
    return {(row["Form_ID"], home(row["Etymon_ID"]), row["Kind"]) for row in read_assignments(changed_since_build())} - built


@lru_cache(maxsize=1)
def retired_words():
    """IDs of the words that the sources no longer have: their addresses lead to other words now.

    Tables from before such a change still hold the words and their links.
    """
    ids = set()
    for path in sorted((DATA / "data/other/form_aliases").glob("*.csv")):
        for row in _read(path.relative_to(DATA)):
            ids.add(row.get("Retired_Form_ID") or form_ids().get(row.get("Retired_Source_Key")))
    return ids - {None}


def joined_words(rows):
    """IDs of the compiled rows that a rebuild joins with another one, whose links stand for both of them now.

    A survey list may give the same word of one village for one meaning twice, which is one entry since
    ``dedupe_by_meaning: village``. Tables from before that still hold each of them with its own link.
    """
    def letters(text):
        return "".join(char for char in text if char.isalnum() or unicodedata.combining(char))

    alike = defaultdict(list)
    for row in rows:
        language, tags, form, gloss = (row.get(key, "") for key in ("Language_ID", "Tags", "Form", "Gloss"))
        village = tuple(tag for tag in tags.split() if tag.startswith("dialect:"))
        alike[language, village, letters(form), letters(gloss)].append(row["ID"])
    repeated = {word for words in alike.values() for word in words
                if not curated_links(word) and any(map(curated_links, words))}
    return repeated | retired_words()


def awaits_rebuild(name, new_keys, known=None):
    """Whether the tables are still those from before a source was replaced by a new version.

    ``new_keys`` are entry keys, or names of entries, that only the new version has. As long as none of them is registered,
    the tables hold the old version, and a comparison with the new one says nothing; the test reports
    it in pytest's warnings summary and checks the rest. The next rebuild ends this for good.
    ``known`` is what the tables have, where the registry of words does not tell it: a section of an entry goes by its address.
    """
    new_keys = set(new_keys)
    assert new_keys, name
    if new_keys & (form_ids().keys() if known is None else set(known)):
        return False
    warnings.warn(f"{name}: the tables wait for a rebuild, so its words were not compared with them",
                  NotCheckedHere, stacklevel=2)
    return True


@lru_cache(maxsize=1)
def _registered_spellings():
    return {row["Source_Key"]: row["Original"] for row in _read("data/form-identities.csv") if row["Status"] == "active"}


def awaits_respelling(name, entry_key, form):
    """Whether the tables still have a word as it was spelled before its source file was corrected.

    One corrected word stands for all those of the correction: they reach the tables together.
    """
    if unicodedata.normalize("NFC", _registered_spellings()[entry_key]) == unicodedata.normalize("NFC", form):
        return False
    warnings.warn(f"{name}: the tables wait for a rebuild, so its corrected words were not compared with them",
                  NotCheckedHere, stacklevel=2)
    return True


def awaits_letters(name, compiled, now):
    """Whether the tables still have a word in the letters that its letter table gave it before.

    ``compiled`` is the form in the tables, ``now`` the one that the letter table gives today. One word stands for all
    words of the table: they reach the tables together.
    """
    if compiled == now:
        return False
    warnings.warn(f"{name}: the tables wait for a rebuild, so its words were not compared with the new letter table",
                  NotCheckedHere, stacklevel=2)
    return True


@lru_cache(maxsize=1)
def corrected_words():
    """Entry keys of the words that data/other/form-corrections.csv changes, separates or drops."""
    return {row["Entry_Key"] for row in _read("data/other/form-corrections.csv")}


def by_entry_key(entry_keys):
    """Entry key -> compiled form, for keys that must all be registered. The key of a row that the build
    joined with another one gives the word of both, and a row that holds no word is left out."""
    ids = {key: word_ids()[key] for key in entry_keys if key in word_ids() or key not in rows_without_a_word()}
    wanted = set(ids.values())
    rows = {row["ID"]: row for row in _read("cldf/forms.csv") if row["ID"] in wanted}
    return {key: rows[form_id] for key, form_id in ids.items()}


def assert_linked_only_by_curation(forms, own=None):
    """The source itself gives no etymology, so each link of its words has to be a curated one.

    Links between the source's own printed variants are allowed too, a word without any link has
    to say that it is unlinked, and no curated link may be missing, except those that wait for the
    next rebuild of the tables. Returns the linked words' IDs.
    ``own`` is the source's whole list, where ``forms`` is only a part of it.
    """
    joined = joined_words(own or forms)
    own = {row["ID"] for row in own or forms}
    assert forms
    linked = set()
    for row in forms:
        links = _links().get(row["ID"], [])
        kinds = {(link["Parent_ID"], link["Kind"]) for link in links}
        if row["ID"] in joined:                                         # its curated link is that of the other word now
            continue
        curated = {(place(row["ID"], kind, parent), kind) for parent, kind in curated_links(row["ID"])}
        missing = {(row["ID"], *link) for link in curated - kinds}
        assert not missing or missing <= awaiting_rebuild(), missing
        for parent, kind in kinds - curated:                            # a corrected link stays there as long
            assert missing or kind == "variant" and parent in own, (row["ID"], parent, kind)
        assert (row["Status"] == "unlinked") == (not links), (row["ID"], row["Status"], links)
        if curated & kinds:
            linked.add(row["ID"])
    return linked
