"""What McGregor's abbreviations before a meaning say (his list is on pp. xvii-xix of the book)."""
from __future__ import annotations

import re

CLASS = {
    "m.": ("noun", "m"), "f.": ("noun", "f"), "n.": ("noun",), "adj.": ("adj",), "adv.": ("adv",), "v.t.": ("verb", "tr"), "v.i.": ("verb", "intr"), "v.": ("verb",),
    "ppn.": ("postp",), "prep.": ("prep",), "conj.": ("conj",), "interj.": ("interj",), "pron.": ("pron",), "num.": ("num",), "pref.": ("prefix",), "prefix": ("prefix",),
    "suffix": ("suffix",), "suff.": ("suffix",), "formant": ("suffix",), "encl.": ("part",), "enclitic": ("part",), "part.": ("participle",), "abs.": ("abs",), "imp.": ("impv",),
    "pl.": ("pl",), "sg.": ("sg",), "obl.": ("obl",), "voc.": ("voc",), "perf.": ("pp",), "dimin.": ("diminutive",), "inv.": ("indecl",), "neg.": ("neg",), "hon.": ("honorific",),
    "rel.": ("relative",), "interr.": ("interr",), "indef.": ("indef",), "dem.": ("demonstrative",), "refl.": ("refl",), "emphat.": ("emph",), "prop. n.": ("proper-noun",),
    "pr. n.": ("proper-noun",), "caus.": ("caus",), "pass.": ("pass",), "exclam.": ("interj",), "interrog.": ("interr",), "interrog. part.": ("part", "interr"), "noun and adj. formant.": ("suffix",), "prefix and adv.": ("prefix", "adv"), "noun formant.": ("suffix",), "noun formant": ("suffix",),
    "base.": ("obl",), "obl. base.": ("obl",), "sg. obl. base.": ("sg", "obl"), "pl. obl. base.": ("pl", "obl"), "obl. pl. base.": ("pl", "obl"), "imperf.": ("ipfv",), "1st": ("1",), "2nd": ("2",), "3rd": ("3",),
}
STYLE = {
    "arch.": "archaic", "obs.": "archaic", "colloq.": "colloquial", "vulg.": "vulgar", "pej.": "pejorative", "poet.": "poetic", "fig.": "figurative",
    "reg.": "dialectal",
}
WORDS = {
    "esp.": "especially", "usu.": "usually", "in comp.": "in compounds", "freq.": "frequently", "neol.": "neologism", "prov.": "proverb", "corr.": "corrupt form", "metr.": "metrical form",
    "incorr.": "incorrect form", "pop.": "popular form", "pronun. var.": "variant pronunciation", "metath.": "form with metathesis", "19c.": "19th century", "20c.": "20th century",
    "sl.": "slang", "iron.": "ironic", "joc.": "humorous", "euph.": "euphemistic", "euphem.": "euphemistic",          # Jambu has no tags for these
    "transf.": "by extension", "trans.": "by extension", "rhetor.": "rhetorical", "usu. inverted.": "usually before its noun", "often inverted.": "often before its noun",
}
LANGUAGE = {"Brbh.": "Brj", "Av.": "OAw", "E.H.": "OH"}             # literary Braj, Awadhi and early Hindi have entries of their own in Jambu
AREA = {"E.": "eastern", "W.": "western", "N.": "northern", "S.": "southern", "Raj.": "rajasthan", "Panj.": "panjab", "Bihar.": "bihar", "Bihar": "bihar"}
SUBJECT = {
    "admin": "administration", "aeron": "aeronautics", "agric": "agriculture", "anat": "anatomy", "archaeol": "archaeology", "archit": "architecture", "arch": "architecture",
    "arith": "arithmetic", "astrol": "astrology", "astron": "astronomy", "athl": "athletics", "ayur": "Ayurvedic medicine", "biol": "biology", "bot": "botany", "chem": "chemistry",
    "comm": "commerce", "drama": "drama", "econ": "economics", "electr": "electricity", "engin": "engineering", "fin": "finance", "geog": "geography", "geol": "geology",
    "geom": "geometry", "govt": "government", "gram": "grammar", "hind": "Hinduism", "hist": "history", "isl": "Islam", "law": "law", "ling": "linguistics", "lit": "literature",
    "logic": "logic", "math": "mathematics", "med": "medicine", "meteorol": "meteorology", "mil": "military", "mus": "music", "musl": "Muslim usage", "mythol": "mythology",
    "naut": "nautical", "philos": "philosophy", "philosoph": "philosophy", "phys": "physics", "physics": "physics", "poet": "poetics", "pol": "politics", "pros": "prosody",
    "rhet": "rhetoric", "techn": "technical", "zool": "zoology", "journ": "journalism", "psychol": "psychology", "educ": "education", "jur": "law", "photog": "photography",
    "print": "printing", "min": "mineralogy", "chronol": "chronology", "ornith": "ornithology", "theol": "theology", "mech": "mechanics", "dipl": "diplomacy", "athl": "athletics", "typ": "typography", "sociol": "sociology", "buddh": "Buddhism", "jain": "Jainism", "sikh": "Sikhism", "phonet": "phonetics", "phonol": "phonology",
}
OTHER = r"\((?:m|f|n|adj|adv)\.,? ?(?:Pl|HŚS)\W*|\((?:Pl|HŚS)\W*(?:m|f|n|adj|adv)\.\)\.?"
GENDER = {"m": "masculine", "f": "feminine", "n": "neuter", "adj": "adjective", "adv": "adverb"}
CITED = re.compile(r"\b(Pl|HŚS|HSS|HŚŚ|HṢS)\b")


def bare(label: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"</?i>", "", label)).strip()


LANGUAGES = {"Brj": "Braj", "OAw": "Awadhi", "OH": "early Hindi"}
IN_WORDS = {
    "adj": "adjective", "adv": "adverb", "verb": "verb", "tr": "transitive", "intr": "intransitive", "postp": "postposition", "conj": "conjunction", "interj": "interjection",
    "pron": "pronoun", "suffix": "suffix", "prefix": "prefix", "pl": "plural", "sg": "singular", "m": "masculine", "f": "feminine", "indecl": "invariable", "num": "numeral",
    "proper-noun": "proper name", "abs": "absolutive", "impv": "imperative", "participle": "participle", "voc": "vocative", "part": "particle", "prep": "preposition", "obl": "oblique",
    "indef": "indefinite", "interr": "interrogative", "demonstrative": "demonstrative", "honorific": "honorific", "neg": "negative", "relative": "relative",
    "pp": "perfective participle", "ipfv": "imperfective", "caus": "causative", "pass": "passive", "refl": "reflexive", "emph": "emphatic", "diminutive": "diminutive",
    "1": "1st person", "2": "2nd person", "3": "3rd person",
}


ALIKE = ({"masculine", "feminine"}, {"singular", "plural"}, {"adjective", "adverb", "postposition", "conjunction", "interjection", "pronoun", "numeral"})          # ‹adverb and postposition›


class Labels:
    """The labels of a word or a sense, sorted."""

    def __init__(self, printed: list[str]):
        self.tags: list[str] = []
        self.languages: list[str] = []
        self.areas: list[str] = []
        self.subjects: list[str] = []
        self.cited: list[str] = []
        self.words: list[str] = []                                 # labels that stay words: "esp.", "usu.", "in comp."
        self.urdu = False
        self.unknown: list[str] = []
        self.brackets = False
        rather = ""
        for label in printed:
            if label in ("esp.", "usu.", "freq."):                 # ‹usu. pl.›, ‹esp. in comp.›
                rather = WORDS[label]
            elif rather:
                self.words.append(f"{rather} {Labels([label]).said()}".strip())
                rather = ""
            else:
                self.add(label)

    def add(self, label: str) -> None:
        text = re.sub(r"^E\. H\.", "E.H.", bare(label).replace("v. t.", "v.t.").replace("v. i.", "v.i."))
        if text.startswith("?"):                                   # ‹? m.›, ‹m. ? Brbh.›
            text = text.lstrip("? ")
            if text in ("m.", "f.") and not {"m", "f"} & set(self.tags):
                self.words.append("gender uncertain")
            elif text:
                self.words.append(f"perhaps {Labels([text]).said() or text}")
                return
        if "<i>" in label and not re.match(r"\(?(?:esp\. |usu\. |often )?w\. |\(", label):
            if CITED.search(text):
                self.cited += [{"Pl": "Platts"}.get(x, "Hindī śabd-sāgar") for x in CITED.findall(text)]
                self.subjects += [SUBJECT[x.lower()] for x in re.findall(r"[A-Za-z]+", text) if x.lower() in SUBJECT]
                return
            text = text.replace("Reg.", "reg.")
            keys = [x.lower() for x in re.findall(r"[A-Za-z]+", text)]
            if keys and all(k in SUBJECT for k in keys):
                self.subjects += [SUBJECT[k] for k in keys]
                return
            if keys == ["sl"]:
                self.words.append(WORDS["sl."])
                return
        m = re.match(r"(also|often|chiefly|sometimes) (?!U\.)(?!inverted)(.+)", text)
        if m:                                                      # ‹often pl.›
            self.words.append(f"{m[1]} {Labels([m[2]]).said()}")
        elif text in CLASS:
            self.tags += CLASS[text]
        elif text in LANGUAGE:
            self.languages.append(LANGUAGE[text])
        elif text in ("U.", "chiefly U."):
            self.urdu = True
        elif text.startswith("reg.") or text.startswith("Reg."):
            self.tags.append("dialectal")
            self.areas += [AREA[x] for x in re.findall(r"Bihar\.?|Raj\.|Panj\.|[EWNS]\.", text) if x in AREA]
        elif text == "(?)":
            self.tags.append("uncertain")
        elif text in STYLE:
            self.tags.append(STYLE[text])
            if text == "obs.":
                self.words.append("obsolete")
        elif text in ("Raj.", "Panj.", "Bihar.", "S.H."):
            self.areas.append(AREA.get(text, "dakhini"))
        elif text.startswith("(") and re.fullmatch(r"\(.*\)\.?", text) and not re.fullmatch(OTHER, text) and not re.match(r"\([EWNS]\.\)|\((?:esp\. |usu\. |often )?w\. ", text):
            self.aside(label)
        elif text in WORDS:
            self.words.append(WORDS[text])
        elif re.fullmatch(r"\(?[EWNS]\.\)?", text):                # ‹hist. (W.)›, ‹1. W. a shoot, 2. E. a watering›
            self.tags.append("dialectal")
            self.areas.append(AREA[text.strip("()")])
        elif re.fullmatch(OTHER, text):                            # ‹f. (m., Pl.)›
            self.words.append(f"{GENDER[re.search(r'(?<!P)(?<!H)[a-z]+', text)[0]]} in {'Platts' if 'Pl' in text else 'Hindī śabd-sāgar'}")
        elif re.match(r"\(?(?:esp\. |usu\. |often )?w\. ", text):    # ‹ppn. w. के.›
            self.words.append(re.sub(r"\bw\.", "with", text.strip("(). ")).replace("esp.", "especially").replace("usu.", "usually").replace("neg", "a negative"))
        elif text.rstrip(".").casefold() in SUBJECT:
            self.subjects.append(SUBJECT[text.rstrip(".").casefold()])
        else:
            self.unknown.append(text)

    def aside(self, label: str) -> None:
        """Labels in a bracket: ‹(f.)› after m., ‹(? f., Pl.)›, ‹(Raj.)›, ‹(esp. pl.)›."""
        from parse import take_labels
        inner = Labels(take_labels(re.sub(r"^(and|also)\b\s*", "", label.strip("(). ")) + ".")[0])
        inner.words, more = [x for x in inner.words if x != "gender uncertain"], inner.words
        gender = [GENDER[x] for x in inner.tags if x in ("m", "f")]
        for x in [x for x in inner.words if x.startswith("also ") and x[5:] in GENDER.values()]:
            gender.append(x[5:])
            inner.words.remove(x)
        if gender:
            rest = inner.said({"m", "f", "noun"})
            self.words.append(("perhaps " if "gender uncertain" in more else "also ") + gender[0] + (f" ({rest})" if rest else ""))
        elif inner.cited and not inner.tags and not inner.words:
            self.cited += inner.cited
        elif self.languages and (inner.languages or inner.areas) and not inner.words:         # ‹Av. (Brbh.)›, ‹E.H. (Raj.)›
            self.words.append(f"also {inner.said()}")
        else:
            self.words.append(inner.said())

    def said(self, known: set[str] = frozenset()) -> str:
        """The labels in words: ‹Braj, music›, ‹masculine plural›; without the word classes in ``known``."""
        classes = [IN_WORDS[x] for x in dict.fromkeys(self.tags) if x in IN_WORDS and x not in known and not (x == "verb" and {"tr", "intr"} & set(self.tags))]
        words = ["".join(x if not i else f" and {x}" if any({x, classes[i - 1]} <= kind for kind in ALIKE) else f" {x}" for i, x in enumerate(classes))] if classes else []
        words += [LANGUAGES[x] for x in self.languages] + self.subjects
        words += [x for x in self.tags if x not in IN_WORDS and x not in ("dialectal", "noun") and not (x == "archaic" and "obsolete" in self.words)]
        words += [f"{x} dialect" if x in ("eastern", "western", "northern", "southern") else x.capitalize() for x in self.areas] or (["regional"] if "dialectal" in self.tags else [])
        words += ["Urdu"] * self.urdu + self.cited + self.words
        return ", ".join(dict.fromkeys(words))
