#!/usr/bin/env python3
"""Telugu words from other languages, and the word that each of them comes from.

``loans.csv`` has the words from Indo-Aryan, most of them from Sanskrit, and names the entry of Turner's dictionary (CDIAL)
that has the source. Most pairs were found by their spelling: a Telugu noun or adjective that
is a Sanskrit stem with a regular Telugu ending (``stems``), but for a few letters that Telugu writes in two ways
(``loose``). The column "form" has the spelling that agrees; it can be one that Gwynn lists beside the main word
(*kuṅkuma* beside *kuṅkam*). A verb in *-incu* was compared with Sanskrit verbs and nouns: *kampincu* 'to tremble' has
the entry of kámpatē, and *prēmincu* 'to love', which is no verb in Sanskrit, that of prēmán 'love'. All were then read,
and pairs that only look alike were left out (*ajam* 'pride; fright', not Sanskrit ajá 'goat').

The others changed their shape on the way: *rakkasi* 'demon' (Sanskrit rākṣasī), *ḍabbā* 'box'. They were found because
Jambu has the same word of another language under the entry. The column "through" names such a word (Prakrit rakkʰasī,
Hindi-Urdu ḍabbā). It is there as evidence; Telugu need not have the word from that language.

"cdial" is the number of the entry. "sanskrit" is the headword, with an asterisk where Turner reconstructs it, or a word
that he names in the entry (*ālavālam* 'basin round a tree', ālavāla under *āla). "basis" is "meaning" where the definition
has a word in common with that of the headword or of the word in "through", and "read" where they are worded differently
(*aŋkam* 'digit; act of a play; lap', aṅká 'hook; hip'). "sense" tells the parts of an article apart that has two such words
in one (*akṣam* 'axle' and 'dice'). Words under a set of Burrow and Emeneau's (``link.py``) are not listed here: their donor
is Jambu's record of the set.

"note" says what else speaks for a pair, mostly the meaning of the source or the dictionary that names it. "basis" is "note"
where the two words are spelled so differently that ``close`` would take the pair for a slip: *battāyi*, a kind of orange
'originally introduced from Batavia', Tamil vattāvi.

``donors.csv`` has the words whose source Turner does not have: words from Persian, Arabic, English and Portuguese, those of
Marathi and Hindi that he leaves out, and Sanskrit words that no later language of his has. "source" is that word in Jambu:
the ID of a record in ``data/other/params/``, or a word that another dictionary brought in, by its address (f_…) or, if that
dictionary came after the last build of the tables, by its ``Entry_Key`` (platts1884:p1020:e017). "word" is the same word after
the name of its language, and "cited" tells where it is printed. Many are from Uchida and Rajapurohit's
Kannada dictionary, which names the source of its loans; "through" is then the Kannada word that has it (*japtī* 'attachment
of property', Arabic ḍabṭ, Kannada japti). Few of these words came into Telugu straight from Persian or Arabic. The way, by
Urdu, Marathi or Kannada, is mostly unknown, and a Hindi-Urdu word in the list only means that Jambu has the source in that form.

    python loans.py          # words without a link that agree in spelling with a Sanskrit one, from the installed files;
                             # and first what the two lists say of other words that is not in Jambu's tables
"""

from __future__ import annotations

import csv
import re
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
DONORS = "data/other/params/20261231-dravidian-loan-donors.csv"      # sources of Dravidian loans that Turner does not have
ACCENTS = "\u0301\u0300\u0302\u0306\u0311"                         # acute, grave, circumflex, breve, inverted breve
NASALS = (("[kg]", "ŋ"), ("[cj]", "n"), ("[ṭḍ]", "ṇ"), ("[td]", "n"), ("[pb]", "m"), ("", "m"))
VERBS = ("ati", "atē", "yati", "yatē", "ayati", "ayatē", "ōti")
# Telugu ending → what stands in its place in the Sanskrit stem
ENDINGS = [
    ("incu", (*VERBS, "a", "ā", "i", "an", "as", "ana", "aṇa", "ita")),   # kampincu (kámpatē), prēmincu (prēmán)
    ("illu", (*VERBS, "a", "ita")),                                 # vardʰillu (várdʰatē)
    ("āyincu", ("ā", "a", "")),                                     # satāyincu (Hindi satā-nā)
    ("agincu", ("a", "ā")),                                         # iccagincu (iccʰā́)
    ("agillu", ("a", "ā")),                                         # kōpagillu (kōpa)
    ("am", ("a", "an", "as")),                                      # phalam, nāmam (nāman), manam (manas)
    ("aŋgā", ("a",)),                                               # the adverb of such a word: kʰaṇḍitaŋgā
    ("amulu", ("a",)),                                              # plurals: ṣaḍaŋgamulu,
    ("ālu", ("a",)),                                                # taṇḍulālu,
    ("alu", ("a", "ā")),                                            # tilalu,
    ("ulu", ("a", "u")),                                            # yakṣulu
    ("uḍu", ("a", "u", "i")),                                       # dēvuḍu, bʰānuḍu, sakʰuḍu
    ("ntuḍu", ("nt", "t")),                                         # balavantuḍu
    ("āju", ("ājan",)),
    ("uvu", ("u", "ū", "us")),                                      # guruvu, vadʰuvu
    ("ssu", ("s", "ṣ")),                                            # manassu
    ("ttu", ("t", "d", "dʰ")),                                      # vidyuttu, vipattu
    ("kku", ("c", "j", "ś", "k")),                                  # vākku
    ("a", ("a", "ā", "an", "as", "r̩")),                            # janma, uṣa, māta
    ("i", ("i", "ī", "in", "is")),                                  # mantri, jyōti
    ("ī", ("ī",)),
    ("ā", ("ā",)),
    ("u", ("u", "")),
    ("", ("",)),
]


def level(form: str) -> str:
    """A word as Turner or Gwynn spells it, without accents and with one way to write a nasal before a consonant."""
    form = unicodedata.normalize("NFD", form.lstrip("*").lower().replace("ś", "š"))
    form = unicodedata.normalize("NFC", "".join(letter for letter in form if letter not in ACCENTS)).replace("ṃ", "ṁ")
    for before, nasal in NASALS:
        form = re.sub(f"ṁ(?={before})" if before else "ṁ", nasal, form)
    form = re.sub(r"ñ(?=[cj])", "n", form).replace("š", "ś")
    return re.sub(r"[^\w\u0329ʰ]", "", form)


def stems(form: str) -> list[str]:
    """The Sanskrit stems that a Telugu word in Jambu's spelling can stand for."""
    return list(dict.fromkeys(level(form[: len(form) - len(ending)] + stem)
                              for ending, choices in ENDINGS if form.endswith(ending) for stem in choices))


def loose(form: str) -> str:
    """A levelled word without what Telugu spelling does not keep apart.

    ś is also written s (*salāka*), l also ḷ (*maŋgaḷam*), an aspirated consonant also plain, a visarga before a
    sibilant as that sibilant (*nissaraṇam*), and a consonant beside another one single or double (*tatvam*, *satvam*).
    """
    form = re.sub(r"ḣ(?=([sṣ]))", r"\1", form.replace("ś", "s").replace("ḷ", "l").replace("ʰ", ""))
    consonant = r"[^\Waeiouāīūēō\u0329]"
    return re.sub(rf"({consonant})\1(?={consonant})|(?<={consonant})({consonant})\2", lambda double: double[1] or double[2], form)


def agree(telugu: str, sanskrit: str) -> bool:
    """Whether the Telugu word is this stem with a Telugu ending."""
    return loose(level(sanskrit)) in map(loose, stems(telugu))


def bones(form: str) -> str:
    """The consonants of a word without dots, aspiration, voice and doubling.

    One letter stands for all nasals, one for k, x, q and ɣ, one for c, z and Marathi ʣ and ʦ, one for p and f, and ḍ for Hindi ṛ.
    """
    form = unicodedata.normalize("NFD", form.replace("ʰ", "").replace("ṛ", "ḍ")).translate(str.maketrans("ŋmgqxɣjzʣʦdbf", "nnkkkkcccctpp"))
    return re.sub(r"(.)\1+", r"\1", "".join(letter for letter in form if letter.isalpha() and letter not in "aeiouæəʿʾʔ"))


def close(telugu: str, other: str) -> bool:
    """Whether the two words have the same consonants, give or take one in each, or those of one stand within the other.

    That catches slips in the lists and proves nothing. A phrase counts by each of its words as well (*kuṣāmattu cēyu* 'to
    flatter'), and a nasal vowel can stand for a nasal (Marathi gũʣāīs, *gunjāyiṣī*).
    """
    def gaps(word: str) -> set[str]:
        return {word} | {word[:n] + word[n + 1:] for n in range(len(word))}

    nasal = unicodedata.normalize("NFC", unicodedata.normalize("NFD", other).replace("\u0303", "n"))
    return any(gaps(one) & gaps(two) or one.startswith(two) or two.startswith(one) or len(two) > 1 and two in one or len(one) > 1 and one in two
               for one in map(bones, (telugu, *telugu.split(), *stems(telugu))) for two in map(bones, (other, nasal)))


@dataclass(frozen=True)
class Loan:
    form: str                                                        # the spelling of the Telugu word that agrees
    sources: tuple[str, ...]                                         # entries of CDIAL or other words; that of the main meaning first
    words: tuple[str, ...]                                           # Turner's words, or the others with their languages
    cited: tuple[str, ...]                                           # where the sources are printed
    basis: str
    senses: tuple[str, ...]                                          # which meaning of the Telugu word it is, if not all
    through: tuple[str, ...]                                         # the word of another language that proves it, if one is needed

    @property
    def in_turner(self) -> bool:
        return self.sources[0][0].isdigit()

    @property
    def plain(self) -> bool:
        """The source file can name a whole entry, a record or the Entry_Key of a word. A numbered section (13574-2), the address
        of a word (f_…), the parts of an article and a second source need the sidecar."""
        return len(self.sources) == 1 and not re.fullmatch(r"\d+[a-z]?-\d+|f_\w+", self.sources[0]) and not self.senses[0]

    @property
    def key(self) -> str:
        """The source as the column Borrowed_From_Key has it: an Entry_Key as it is, everything else after "id:"."""
        return self.sources[0] if ":" in self.sources[0] else f"id:{self.sources[0]}"


def read(folder: Path = HERE) -> dict[tuple[int, int], list[Loan]]:
    """The loans of every article: one for each of its words that comes from another language."""
    found = defaultdict(list)
    for name in ("loans.csv", "donors.csv"):
        with (folder / name).open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                form, through = row["form"], row["through"].split()[-1:]
                if name == "loans.csv":
                    source, word, cited, near = row["cdial"], row["sanskrit"], f"CDIAL[{row['cdial']}]", through or [row["sanskrit"]]
                else:
                    source, word, cited, near = row["source"], row["word"], row["cited"], [row["word"].partition(" ")[2], *through]
                if row["basis"] == "note":
                    if not row["note"]:
                        raise SystemExit(f"{name}: {form} needs a note")
                elif not agree(form, word) and not any(close(form, other) for other in near):
                    raise SystemExit(f"{name}: {form} is not {row['through'] or word}")
                lines = found[int(row["page"]), int(row["entry"]), form]
                if source in (line[0] for line in lines):
                    raise SystemExit(f"{name}: {form} has {word} twice")
                lines.append((source, word, cited, row["basis"], row["sense"], row["through"]))
    out = defaultdict(list)
    for (page, entry, form), lines in found.items():
        sources, words, cited, basis, senses, through = zip(*lines)
        out[page, entry].append(Loan(form, sources, words, cited, basis[0], senses, through))
    return dict(out)


def proposals(repository: Path, words: list[tuple]) -> list[tuple]:
    """Attested Sanskrit words that agree with ``words``, (article, spelling, gloss): the same with [(number, headword, gloss)].

    Turner names many words inside the entry of another one: *parśukā* 'rib' under párśu. In Jambu they are rows
    without a number of their own that hang on the entry; 4,000 of the 14,000 attested words are found only that way.
    """
    import link

    merged = {row["Addendum_ID"]: row["Main_ID"] for row in link.read(repository / "cldf/merges.csv")}
    entry = {row["Child_ID"]: row["Parent_ID"] for row in link.read(repository / "cldf/edges.csv") if row["Kind"] in ("reflex", "variant")}
    glosses, found = {}, []
    for row in link.read(repository / "cldf/forms.csv"):
        if row["Language_ID"] != "Indo-Aryan":
            continue
        if re.fullmatch(r"\d+[a-z]?(-\d+)?", row["ID"]):
            glosses[row["ID"]] = row["Gloss"]
            found.append((row["ID"], row["Form"], row["Gloss"]))
        elif row["Source"].startswith("CDIAL") and row["ID"] in entry:
            found.append((entry[row["ID"]], row["Form"], row["Gloss"]))
    with (repository / DONORS).open(encoding="utf-8", newline="") as handle:
        found += [(number, form, gloss) for number, language, form, gloss, _ in csv.reader(handle) if language == "Indo-Aryan"]
    heads = defaultdict(list)
    for number, head, gloss in found:
        if head[:1] not in ("", "*"):
            heads[loose(level(head))].append((merged.get(number, number), head, gloss or glosses.get(number, "")))
    out = []
    for place, form, gloss in words:
        near = list(dict.fromkeys(head for stem in map(loose, stems(form)) for head in heads.get(stem, [])))
        if near:
            out.append((place, form, gloss, near))
    return out


def unproven(repository: Path) -> list[str]:
    """What the lists say of other words and the compiled tables do not: the words in "source", and those in "through" under their source.

    A record that came after the last build is looked up in its own file. A word of a dictionary that came after it is passed over,
    because only a build turns the spelling of that dictionary into Jambu's.
    """
    import link

    loans = [(f"{page}.{entry} {loan.form}", loan) for (page, entry), found in read().items() for loan in found]
    sources = {source for _, loan in loans for source in loan.sources}
    language = {row["ID"]: row["Name"] for row in link.read(repository / "cldf/languages.csv")}
    records = {source: row["Form_ID"] for row in link.read(repository / "cldf/form-id-aliases.csv") if (source := row["Legacy_ID"]) in sources}
    records |= {source: row["Form_ID"] for row in link.read(repository / "data/form-identities.csv") if (source := row["Source_Key"]) in sources}
    parents, words = defaultdict(list), defaultdict(list)
    for row in link.read(repository / "cldf/edges.csv"):
        parents[row["Child_ID"]].append(row["Parent_ID"])
    for row in link.read(repository / "cldf/forms.csv"):
        words[f"{language.get(row['Language_ID'], row['Language_ID'])} {row['Form']}"].append(row["ID"])
    for path in sorted((repository / "data/other/params").glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            for ident, code, form, *_ in csv.reader(handle):
                if ident in sources - records.keys():
                    words[f"{language.get(code, code)} {form}"].append(ident)

    def above(ident: str) -> set[str]:
        seen, waiting = set(), [ident]
        while waiting:
            ident = waiting.pop()
            if ident not in seen:
                seen |= {ident, ident.partition("-")[0]}             # a numbered section belongs to its entry
                waiting += parents.get(ident, [])
        return seen

    return [f"{name}: {word} is not {source}" for name, loan in loans if not loan.in_turner
            for source, word in zip(loan.sources, loan.words)
            if (":" not in source or source in records) and records.get(source, source) not in words.get(word, [])] + [
            f"{name}: {word} is not under {source}" for name, loan in loans for source, word in zip(loan.sources, loan.through)
            if word and not any(records.get(source, source) in above(ident) for ident in words.get(word, []))]


def main() -> None:
    import import_source
    import outputs
    import spelling

    linked = {key for article in outputs.read_audit(import_source.OUTPUTS["audit"]) for word in (article, *article.get("others", []))
              if word.get("dravidian", {}).get("parents") or "sanskrit" in word or "donor" in word for key in word["rows"]}
    rows = import_source.installed()
    linked |= {row["Entry_Key"] for row in rows if row["Variant_Of_Key"] or row["Derivation_Parent_Keys"]}
    entries = {row["Entry_Key"]: row for row in rows if row["Entry_Key"] not in linked}
    words = []
    for row in rows:                                                 # every spelling, those from other articles included
        entry = entries.get(row["Variant_Of_Key"] or row["Entry_Key"])
        if entry and ":inflection:" not in row["Entry_Key"]:
            words.append((".".join(re.findall(r"[\d.]+", entry["Entry_Key"])[1:]), spelling.house(row["Form"]), entry["Gloss"]))
    for line in unproven(import_source.ROOT):
        print(line)
    for place, form, gloss, near in proposals(import_source.ROOT, words):
        print(place, form, gloss, " / ".join(f"{number} {head} '{meaning}'" for number, head, meaning in near), sep="\t")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
