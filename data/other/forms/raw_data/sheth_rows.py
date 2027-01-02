#!/usr/bin/env python3
"""Turn the articles of Sheth's Prakrit dictionary into source rows.

``sheth_segment.py`` parses an article; this module makes of its entries

* a row for every sense of every headword (``…:s1:v1``);
* a row for every sense of every compound (``…:sub:1:s1:v1``), written out in full and derived
  from its headword;
* a row for every cited verb form or feminine (``…:paradigm:1``), derived from the sense it stands
  under, with a blank gloss;
* for a headword with one clear Sanskrit equivalent, the Sanskrit word and a ``related``
  comparison, under the rules of ``sheth_etyma.py``.

The dictionary came to Jambu in two parts, and each keeps its own files (``PARTS``).  The audits have
one record for each article: the rows it gave, every repair made to the digital text, what was left
out and why, and the resolution of each cited work.  The raw markup stays in
``sheth_2026/audit.jsonl.gz``, which is the only text that this module reads.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import importlib.util
import json
import multiprocessing
import random
import re
import shutil
import sys
import typing
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PACKAGE = HERE / "sheth_2026"
SOURCE = "sheth1923"


class Part(typing.NamedTuple):
    status: str  # of its articles in audit.jsonl.gz, which the import of September divided
    stem: str  # of its source files; the Sanskrit words and the comparisons have "-sanskrit" after it
    name: str  # of its audit, report and sample
    scope: str


PARTS = (
    Part("installed-input", "20260914-sheth", "plain",
         "The 31,501 DDSA articles with one plain definition for each sense, in Jambu since 14 September 2026"),
    Part("audit-only", "20261231-sheth-complex", "complex",
         "The 10,137 DDSA articles with verb forms, compounds or run-on senses, in Jambu since 31 December 2026"),
)


def load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


segment = load("sheth_segment", HERE / "sheth_segment.py")
etyma = load("sheth_etyma", HERE / "sheth_etyma.py")
references_of = load("sheth_references", HERE / "sheth_references.py")
catalogue = references_of.catalogue

LANGUAGES = {"अप": "Ap", "अशो": "As"}
DIALECTS = {
    "शौ": "dialect:Pk:s:Shauraseni",
    "मा": "dialect:Pk:mg:Magadhi",
    "पै": "dialect:Pk:pais:Paishachi",
    "चूपै": "dialect:Pk:cpais:Culika-Paishachi",
}
DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")
# the labels in segment.MISLABELLED
LABELS = {"वि": "adjective", "पुं": "masculine noun"}
# the labels that open an example inside a sense
EXAMPLES = {"noun f": "Feminine (स्त्री.)", "adv": "Adverb (क्रिवि.)"}

# "वही अर्थ", "देखो पूर्वोक्त अर्थ": the entry has the meaning of the one printed before it
SAME = re.compile(
    r"(?:देखो )?(?:वही|वहि|प[ूु]र[्व]*[वब]ोक्त|अनन्तर(?:ोक्त|[- ]उक्त)|पीछे का)"
    r"(?: (?:ही|पूर्वोक्त|अनन्तर(?:ोक्त|[- ]उक्त)|अर्थँ?))*")
# "देखो ऊपर का तीसरा अर्थ", "देखो °।वलि का पहला और दूसरा अर्थ"
NTH = re.compile(r"(?:देखो )?(\S+) (?:का|के) (\S+(?: और \S+)?) अर्थ(?: देखो)?")
AFORESAID = re.compile(r"(?:.*, )?(?:उक्त|पूर्वोक्त|अनन्तर उक्त) (?!अर्थ)")
ORDINALS = {"पहला": 1, "दूसरा": 2, "२रा": 2, "तीसरा": 3, "तिसरा": 3, "३रा": 3}
BEFORE = {"ऊपर", "पूर्व"}
# "ऊपर देखो" and "नीचे देखो" mean the article next to this one, except in these three places, where the word
# that fits stands beyond it.
BEYOND = {"p249:e14": "कुंडी", "p375:e49": "ढुक्क", "p490:e26": "धुअगाय"}
# Sanskrit suffixes among the equivalents of °-forms: °त्तण [°त्व] is a derivative, not a compound
SUFFIXES = set("क की त्व ता वत् मत् वती मती तर तम तन तस् शस् त्र मय मयी म मी मिका ल लु ीय विन् थ थी त्य कीय "
               "सात् कृत्वस्".split())
ADVERBIAL = {"धा", "था", "दा"}  # also roots, as in अंतद्धा [°धा]
FEMININE = {"नी"}  # आभोगिणी, but सेणाणी 'leader of an army' is a compound


def snapshot():
    with gzip.open(PACKAGE / "audit.jsonl.gz", "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def make_parser(articles):
    """The parser with its two word lists, both taken from the frozen snapshot."""
    # a meaning stands once in an article, in however many spellings of the headword it came in
    meanings = (text for article in articles for text in unique(row[3] for row in article["rows"]))
    references = (text for article in articles for text in article["printed_references"])
    return segment.Parser(segment.vocabulary(meanings),
                          segment.cited_works(references, catalogue.WORKS))


def unique(items):
    return list(dict.fromkeys(filter(None, items)))


def inflection(label):
    """Tags and name of a cited form: "वकृ", or two labels at once as in "प्रयो. वकृ." (causative present participle)."""
    *wider, last = label.split()
    tags, name, _ = segment.PARADIGM_LABELS[last]
    tags = tags.split()
    if "भवि" in wider:
        tags, name = ["fut" if tag == "pres" else tag for tag in tags], name.replace("present", "future")
    if "कर्म" in wider:
        tags, name = [*tags, "pass"], name.replace("participle", "passive participle")
    if "प्रयो" in wider:
        tags, name = [*tags, "caus"], "causative " + name
    return " ".join(tags), name


def gendered(tags):
    """Whether a word with these tags can have a feminine: an adjective, or a noun that is feminine too."""
    return bool({"adj", "f", "mf", "fn"} & set(" ".join(tags).split()))


def ringed(text):
    """The parser writes the vowel that Sheth prints after the ring (°ाहिव) with a danda."""
    return re.sub(r"°[।|]", "°ा", text)


class Builder:
    """Rows and audit of one article after another."""

    def __init__(self, parser, around):
        self.parser = parser
        self.works = references_of.CitedWorks()
        # article key -> [(row key, native)] of first senses, for compounds printed in an article
        # of their own
        self.first = {}
        # article key -> headwords of the articles before and after it, for "ऊपर देखो", "नीचे देखो"
        self.around = around

    def article(self, record, entries, tokens):
        self.key, self.record = record["entry_key"], record
        self.page, self.ordinal = record["page"], record["ordinal"]
        self.entries = entries
        self.rows, self.claims, self.skipped, self.compounds, self.articles = [], [], [], 0, 0
        self.sanskrit = []
        self.meanings = {}
        short = self.key.partition(":")[2]
        merged, repeated = segment.FRAGMENTS.get(short), segment.REPEATED.get(short)
        if repeated:  # the book has the article once
            self.skipped.append(f"not-an-article:repeats {SOURCE}:{repeated}")
        head, continued = None, ""
        if short in segment.CONTINUED:  # the key of the headword in the article before
            owner, headword = segment.CONTINUED[short]
            rows = self.first[f"{SOURCE}:{owner}"]
            continued = next((key for key, native in rows if native == headword), rows[0][0])
        for entry in [] if repeated else entries:
            if merged and entry is self.entries[0]:
                # DSAL cut this text off the article before it, as if it were a new headword
                self.skipped.append(f"not-an-article:continues {SOURCE}:{merged}")
                entry.forms = [form for form in entry.forms if short in segment.FRAGMENT_FORMS]
                self.forms(entry, self.key, [f"{SOURCE}:{merged}:s1:v1"], [self.first[f"{SOURCE}:{merged}"][0][1]])
                continue
            if entry.kind == "compound" and head is not None:
                self.compounds += 1
                base = f"{self.key}:sub:{self.compounds}"
                parent = continued if continued and head[0] is entries[0] else self.parent(head)
            elif entry.kind == "article":
                self.articles += 1
                base, parent = f"{self.key}:article:{self.articles}", ""
            else:
                base, parent = self.key, continued
            keys = self.senses(entry, base, parent, head)
            if entry.kind != "compound" or head is None:
                head = (entry, keys)
        audit = {
            "entry_key": self.key,
            "status": "installed-input" if self.rows else "audit-only",
            "rows": [row[10] for row in self.rows],
            "skipped": self.skipped,
            "issues": unique(issue for entry in self.entries for issue in entry.issues),
            "unresolved": [token.text for token in tokens
                           if token.role in ("", "unresolved", "stray-quotation-mark")
                           and token.kind not in ("D[", "]D", "BRK")],
            "source_tag_audit": self.claims,
            "sanskrit": [claim for claim, _, _ in self.sanskrit],
        }
        return audit

    def parent(self, head):
        """The first sense of the headword that ° stands for."""
        entry, keys = head
        stem = segment.STEMS.get(self.key.partition(":")[2])
        at = entry.natives.index(stem) if stem in entry.natives else 0
        return keys[at] if at < len(keys) else keys[0]

    def tags(self, base, lects, references, key):
        works, claims = self.works.tags(self.key, references)
        if claims:
            self.claims.append({"entry_key": key, "claims": claims})
        return " ".join(unique([*base, *(DIALECTS.get(lect) for lect in lects), *works]))

    @staticmethod
    def language(lects):
        languages = {LANGUAGES.get(lect, "Pk") for lect in lects}
        return languages.pop() if len(languages) == 1 else "Pk"

    def locator(self, *parts):
        return f"{SOURCE}[" + ", ".join(
            [f"DDSA web page {self.page}", f"article {self.ordinal}", *filter(None, parts)]) + "]"

    # -- headwords and compounds

    def senses(self, entry, base, parent, head):
        """One row per sense and spelling; returns the keys of the first sense."""
        text = lambda value: segment.tidy(value, self.parser.hindi)
        meanings = self.meanings[id(entry)] = []
        lects = unique(entry.lects or (head[0].lects if head and entry.kind == "compound" else []))
        natives = unique(entry.natives)
        if len(natives) < len(entry.natives):
            self.skipped.append("repeated-spelling:" + ", ".join(entry.natives))
        kept, running = [], entry.tags
        for sense in entry.senses:
            # "वसु न. … ३ पुं. जिनदेव। ४ वीतराग। … ११ स्त्री. पटरानी। १२ न. विमान": a label holds until
            # the next one, but "ब." (plural) only for its own sense.
            gloss = "; ".join(unique(map(text, sense.gloss)))
            if gloss or sense.crossreferences or sense.enumeration or sense.number and sense.quotes:
                running = [tag for tag in sense.tags if tag != "pl"] or running
                tags = unique([*running, "pl"]) if "pl" in sense.tags else running
                kept.append((sense, gloss, tags, []))
            elif sense.tags and sense.quotes and kept:
                # "चँवर; स्त्री. 'उवणहाओ बालवीअणो'": an example of the feminine, not another meaning
                kept[-1][3].append((sense, EXAMPLES[" ".join(sense.tags)]))
            elif any(form.gloss and entry.senses[form.sense] is sense for form in entry.forms):
                pass  # "३ स्त्री. °रा विद्या-विशेष": the row of the feminine has this meaning
            elif sense.number or sense.quotes or sense.references:
                self.skipped.append("sense-without-definition:" + (sense.number or "-"))
        if not kept:
            # only a Sanskrit equivalent, or only cited forms: the word itself is the record
            kept = [(entry.senses[0], "", entry.tags, [])]
        # what a doubt is about: "" the whole entry, or one of its spellings
        first, doubts = [], {issue.partition(":")[2] for issue in entry.issues
                             if re.match(r"(?!form-)\w[\w-]*-(?:doubtful|queried-in-print)", issue)}
        for index, (sense, gloss, tags, examples) in enumerate(kept, 1):
            if entry.lead:
                gloss = f"{text(entry.lead)}: {gloss}" if gloss else text(entry.lead)
            references = list(sense.references)
            notes = [self.example(quote) for quote in sense.quotes]
            for other, label in examples:
                notes += [f"{label}: {segment.quoted(quote)}" for quote in other.quotes]
                references += other.references
            for form in entry.forms:
                if not form.native and entry.senses[form.sense] is sense:
                    notes += [self.example(f"{form.label}. {quote}") for quote in form.quotes]
                    references += form.references
            if entry.intro and index == 1:
                notes.append("Source usage note: " + text(entry.intro))
            for label in (issue.split(":")[1].split(">")[0] for issue in entry.issues
                          if index == 1 and issue.startswith("label-corrected:")):
                notes.append(f"Sheth prints the label {label}. ({LABELS[label]}) here, but the word is a verb.")
            if sense.enumeration:
                notes.append("Source list: " + "; ".join(map(text, sense.enumeration)))
            seen = unique([*(entry.crossreferences if index == 1 else ()), *sense.crossreferences])
            meaning = self.repeated(entry, head, gloss or " ".join(seen), tags)
            if meaning:
                notes.append(f"Sheth prints \"{gloss or seen[0]}\" here; "
                             f"the definition is repeated from {meaning[1]}.")
                gloss, seen = meaning[0], seen if gloss else []
            elif index == 1 and AFORESAID.match(gloss) and entry is not self.entries[0]:
                notes.append("The definition refers back to " + segment.romanize(
                    self.entries[self.entries.index(entry) - 1].natives[0]) + ".")
            meanings.append((tags, gloss))
            if not (gloss or seen or entry.intro or sense.enumeration):
                notes.append("Sheth gives no definition here.")
            if seen:
                notes.append("Source cross-reference: " + "; ".join(
                    see + self.neighbour(entry, see) for see in seen))
            if entry.kind == "compound" and head and len(head[0].natives) > 1 and index == 1:
                notes.append("Printed as " + ", ".join(map(segment.repair_letters, entry.printed)) + " under " +
                             ", ".join(head[0].natives) + ".")
            grammar = [*tags, self.formation(entry) if entry.kind == "compound" else ""]
            equivalents = ringed("; ".join(unique(sense.etyma or entry.etyma)))
            for variant, native in enumerate(natives, 1):
                key = f"{base}:s{index}:v{variant}"
                printed, spelling = "", native
                if entry.kind == "compound" and head:
                    spelling = entry.printed[min(variant - 1, len(entry.printed) - 1)]
                    printed = "compound " + ringed(segment.repair_letters(spelling))
                elif entry.kind == "article":
                    printed = "run-on headword " + native
                number = sense.number.replace("–", "-").translate(DIGITS)
                spoken = unique(sense.lects) or entry.labels.get(native) or lects
                doubt = "uncertain" if doubts & {"", native, spelling} else ""
                row = [
                    self.language(spoken), "", segment.romanize(native), gloss, native, "",
                    ringed(" ".join(filter(None, notes))),
                    self.locator(printed, "sense " + number if number else ""), "", equivalents, key,
                    f"{base}:s{index}:v1" if variant > 1 else "", "", parent if variant == 1 else "",
                    self.tags([*grammar, doubt], spoken, references, key)]
                self.rows.append(row)
                if index == 1:
                    first.append(key)
                if entry.kind != "compound" or head is None:
                    self.counterpart(row, variant)
        self.first.setdefault(self.key, list(zip(first, natives)))
        self.forms(entry, base, first, natives, [(sense, tags) for sense, _, tags, _ in kept], lects)
        return first

    @staticmethod
    def example(quote):
        """"वकृ. 'पिअंतस्स …'" has the participle only inside its quotation."""
        label = re.match(rf"((?:[{segment.DEV}]+\. )+)(?=['‘])", quote)
        if not label:
            return segment.quoted(quote)
        names = " ".join(segment.PARADIGM_LABELS[part][1] for part in re.findall(rf"[{segment.DEV}]+", label.group()))
        return f"{names.capitalize()} ({label.group().strip()}): {segment.quoted(quote[label.end():])}"

    def repeated(self, entry, head, text, tags):
        """The definition that "वही अर्थ" or "देखो ऊपर का तीसरा अर्थ" stands for, and whose it is."""
        nth, at = NTH.fullmatch(text), self.entries.index(entry)
        if not at or not (nth or SAME.fullmatch(text)):
            return None
        owner = self.entries[at - 1]
        if nth and nth.group(1) not in BEFORE:
            # "अंत", the end of the headword's own senses, the headword itself, or a compound °X
            owner = next((other for other in self.entries if nth.group(1) in (*other.printed, *other.natives)),
                         head[0] if nth.group(1) == "अंत" else None)
        senses = self.meanings.get(id(owner))
        if not senses:
            return None
        if nth:
            numbers = [ORDINALS[word] for word in nth.group(2).split() if word in ORDINALS]
            chosen = senses[-2:] if nth.group(2) == "दो" else \
                [senses[number - 1] for number in numbers if number <= len(senses)]
        elif owner.kind == "compound":
            chosen = [sense for sense in senses if sense[0] == tags] or senses
        else:
            chosen = senses[-1:]  # अभयकुमार has the last meaning of अभय, not all four
        gloss = "; ".join(unique(gloss for _, gloss in chosen))
        return (gloss, segment.romanize(owner.natives[0])) if gloss else None

    def neighbour(self, entry, text):
        """The headword or compound that "ऊपर देखो" ('see above') and "नीचे देखो" ('see below') mean."""
        if text not in ("ऊपर देखो", "नीचे देखो"):
            return ""
        step, at = -1 if text.startswith("ऊपर") else 1, self.entries.index(entry)
        if entry.kind == "head":
            native = BEYOND.get(self.key.partition(":")[2]) or self.around[self.key][step > 0]
        else:
            near = [other for other in self.entries[at + step::step] if entry.kind == "compound"
                    or other.kind != "compound"] if at + step >= 0 else []
            native = near[0].natives[0] if near else ""
        return f" [{native}]" if native else ""

    def formation(self, entry):
        """Whether the element after ° is a suffix ("derived") or a word ("compound")."""
        parts = [part.lstrip("°।") for text in entry.etyma for part in re.split(", ?", text)]
        if parts:
            suffix = all(part in SUFFIXES or part in ADVERBIAL and "indecl" in entry.tags
                         or part in FEMININE and "f" in entry.tags for part in parts)
            return "derived" if suffix else "compound"
        seen = " ".join(text for text in (*entry.crossreferences, *entry.senses[0].crossreferences))
        for other in self.entries:
            if other.kind == "compound" and other.etyma and set(re.findall(r"°\S+", seen)) & set(other.printed):
                return self.formation(other)
        return "compound"

    def counterpart(self, row, variant):
        claim = dict(etyma.extract(row[9]), entry_key=row[10], raw=row[9])
        if claim["status"] == "absent":
            return
        out = comparison = None
        if claim["status"] == "sanskrit-equivalent":
            counterpart = row[10].rsplit(":v", 1)[0] + ":sanskrit"
            claim["counterpart_key"] = counterpart
            if variant == 1:
                prose = f"Sanskrit equivalent printed by Sheth for {row[2]}. Prakrit definition: " + (
                    row[3] or "(cross-reference only)" if "cross-reference" in row[6] else row[3] or "(none)")
                if claim["desya"]:
                    prose += ". Sheth labels the Prakrit word deśya."
                out = ["Sk", "", claim["form"], "", claim["native"], "", "", row[7], "", prose, counterpart,
                       "", "", "", ""]
            comparison = [
                row[10] + ":sanskrit-comparison", row[10], counterpart, "related", "undetermined", "high", row[7],
                f"Sheth prints Sanskrit equivalent [{row[9]}] for {row[2]}; this is a lexical correspondence, "
                "not an asserted historical derivation."]
        self.sanskrit.append((claim, out, comparison))

    # -- cited forms

    def forms(self, entry, base, parents, natives, senses=(), lects=()):
        merged = {}
        for form in entry.forms:
            if not form.native:
                continue
            if form.doubt == "reading":
                self.skipped.append("form-reading-doubtful:" + form.printed)
                continue
            same = merged.setdefault((form.native, form.label), form)
            if same is not form:
                same.references += form.references
                same.quotes += form.quotes
                same.gloss += form.gloss
                self.skipped.append("repeated-form:" + form.native)
        later = segment.LATER_FORMS.get(base.removeprefix(SOURCE + ":"))
        for index, form in enumerate(sorted(merged.values(), key=lambda form: form.native == later), 1):
            key = f"{base}:paradigm:{index}"
            # "य्चिश्तदि (पै)" belongs to the spelling with the same label, any other form to the first one
            at = next((i for i, native in enumerate(natives) if entry.labels.get(native) == form.lects), 0)
            lemma = segment.romanize(natives[at])
            labels = unique(form.lects) or entry.labels.get(natives[0]) or list(lects)
            if form.label.split() and form.label != "स्त्री":
                tags, name = inflection(form.label)
                printed = f"Printed {name} ({form.label.replace(' ', '. ')}.) of {lemma}."
                if f"label-from-ending:{form.native}>{form.label}" in entry.issues:
                    printed = f"Printed form of {lemma}, without a label; its ending is that of the {name}."
            elif form.label == "स्त्री":
                tags, printed = form.tags or "noun f", f"Printed feminine (स्त्री.) of {lemma}."
            else:
                tags, printed = form.tags or "verb", f"Printed inflected form of {lemma}."
            remark = re.search(r"\(([^?()]+)\)$", form.printed)
            if form.doubt == "print":
                printed += " Sheth marks the form with a question mark."
            elif remark:
                printed += f" Sheth adds “{remark.group(1)}”."
            # A form printed inside an earlier numbered sense belongs to that sense; the list at the end
            # of the article belongs to the word, but in "१ न. विनाश। २ वि. विनाशक; स्त्री. °णी" only the
            # adjective has a feminine.
            owner = parents[at]
            if senses and entry.senses[form.sense].number:
                at, tags_there = next(((i, there) for i, (sense, there) in enumerate(senses, 1)
                                       if sense is entry.senses[form.sense]), (1, senses[0][1]))
                if form.sense < len(entry.senses) - 1 or (
                        form.label == "स्त्री" and gendered(tags_there) and not gendered(senses[0][1])):
                    owner = f"{base}:s{at}:v1"
            self.rows.append([
                self.language(labels), "", segment.romanize(form.native), "; ".join(form.gloss), form.native, "",
                " ".join(filter(None, map(segment.quoted, form.quotes))), self.locator("form " + form.native), "",
                printed, key, "", "", owner,
                self.tags([*tags.split(), "derived", "uncertain" if form.doubt else ""], labels,
                          form.references, key)])


def parse(article):
    return PARSER.parse(article["raw_markup"], article["entry_key"]), PARSER.tokens


def build(articles, workers=4):
    """[(article, audit, rows, Sanskrit equivalents)] of all articles, in the order of the dictionary."""
    global PARSER
    PARSER = parser = make_parser(articles)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        parsed = dict(zip((article["entry_key"] for article in articles), pool.map(parse, articles, chunksize=100)))
    heads = [parsed[article["entry_key"]][0][0].natives[0] for article in articles]
    around = {article["entry_key"]: near for article, near in zip(articles, zip(["", *heads], [*heads[1:], ""]))}
    builder = Builder(parser, around)
    # an article that continues another one needs the keys of that one
    later = {f"{SOURCE}:{key}" for key in (*segment.CONTINUED, *segment.FRAGMENTS)}
    results = {}
    for article in sorted(articles, key=lambda article: article["entry_key"] in later):
        audit = builder.article(article, *parsed[article["entry_key"]])
        results[article["entry_key"]] = (audit, builder.rows, builder.sanskrit)
    builder.works.check(results)
    return [(article, *results[article["entry_key"]]) for article in articles]


def write_csv(path, rows, header=None):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if header:
            writer.writerow(header)
        writer.writerows(rows)


def sample(results, seed, size=20):
    """Articles to read against their rows: verbs, articles with compounds, and the rest."""
    strata = {"verb": [], "compound": [], "other": []}
    for article, audit, rows, counterparts in results:
        kind = "compound" if any(":sub:" in row[10] for row in rows) else \
            "verb" if any("verb" in row[14].split() for row in rows) else "other"
        strata[kind].append({
            "stratum": kind, "raw_markup": article["raw_markup"], **audit, "rows": rows,
            "sanskrit_rows": [out for _, out, _ in counterparts if out]})
    chosen = random.Random(seed)
    return [record for records in strata.values() for record in chosen.sample(records, min(size, len(records)))]


def write(part, results, output, seed):
    """Files of one part; returns its report."""
    counts, issues, statuses, works = (collections.Counter() for _ in range(4))
    forms, sanskrit, comparisons, audits = [], [], [], []
    for article, audit, rows, counterparts in results:
        counts["articles"] += 1
        counts["articles:" + audit["status"]] += 1
        issues.update(issue.partition(":")[0] for issue in audit["issues"] + audit["skipped"])
        for row in rows:
            kind = re.sub(r"[\d]+", "", row[10].split(":", 3)[3])
            counts["rows"] += 1
            counts["rows:" + ("form" if "paradigm" in kind else "compound" if "sub" in kind else
                              "run-on headword" if "article" in kind else "headword")] += 1
            counts["variants"] += bool(row[11])
            counts["language:" + row[0]] += 1
            counts["source-tagged rows"] += "Sheth:" in row[14]
        for claim, out, comparison in counterparts:
            statuses[claim["status"]] += 1
            sanskrit += [out] if out else []
            comparisons += [comparison] if comparison else []
        for detail in audit["source_tag_audit"]:
            works.update(claim["status"] for claim in detail["claims"])
        forms += rows
        audits.append(audit)
    counts["sanskrit rows"], counts["comparisons"] = len(sanskrit), len(comparisons)
    write_csv(output / f"{part.stem}.csv", forms)
    write_csv(output / f"{part.stem}-sanskrit.csv", sanskrit)
    write_csv(output / f"{part.name}-comparisons.csv", comparisons, etyma.COLUMNS)
    # not compressed: git keeps only the changed lines of a new version then (tests/test_github_limits.py)
    with gzip.GzipFile(output / f"{part.name}-audit.jsonl.gz", "wb", compresslevel=0, mtime=0) as stream:
        for audit in audits:
            stream.write((json.dumps(audit, ensure_ascii=False) + "\n").encode())
    report = {
        "source": SOURCE, "scope": part.scope,
        "snapshot_sha256": hashlib.sha256((PACKAGE / "audit.jsonl.gz").read_bytes()).hexdigest(),
        "counts": dict(sorted(counts.items())), "issues": dict(issues.most_common()),
        "sanskrit_equivalents": dict(statuses.most_common()), "reference_claims": dict(works),
        "seed": seed,
    }
    (output / f"{part.name}-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    (output / f"{part.name}-sample.json").write_text(
        json.dumps(sample(results, seed), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return report


def run(output, seed):
    output.mkdir(parents=True, exist_ok=True)
    results = build(list(snapshot()))
    keys = set()
    for _, _, rows, _ in results:
        for row in rows:
            assert len(row) == 15 and row[2] and row[4] and row[10] not in keys, row
            keys.add(row[10])
    for _, _, rows, _ in results:
        for row in rows:
            for key in filter(None, [row[11], *row[13].split("|")]):
                assert key in keys, (row[10], key)
    return {part.stem: write(part, [result for result in results if result[0]["status"] == part.status], output, seed)
            for part in PARTS}, results


def install(output):
    for part in PARTS:
        for stem in (part.stem, part.stem + "-sanskrit"):
            shutil.copyfile(output / f"{stem}.csv", HERE.parent / f"{stem}.csv")
        shutil.copyfile(output / f"{part.name}-comparisons.csv",
                        ROOT / "data/other/comparisons" / f"{part.stem}-sanskrit.csv")
        for name in ("audit.jsonl.gz", "report.json", "sample.json"):
            shutil.copyfile(output / f"{part.name}-{name}", PACKAGE / f"{part.name}-{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=ROOT / "tmp/sheth")
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    reports, _ = run(args.output, args.seed)
    if args.install:
        install(args.output)
    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
