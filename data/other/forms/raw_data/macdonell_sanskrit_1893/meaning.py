"""Read what stands after a word: its grammar, its meaning, where it is found, and the book's own derivation."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from spelling import nfc
from words import Word

NEST = re.compile(r"<(lex|ab|cl|per|ls|lang|bot|zoo)(?: [^>]*)?>(.*?)</\1>")

CLASS = {"a.": "adj", "ad.": "adv", "m.": "m", "f.": "f", "n.": "n", "fem.": "f", "ɴ.": "noun", "prn.": "pron", "pn.": "pron", "prns.": "pron",
         "pp.": "pp", "fp.": "participle fut pass", "pr.": "pres", "pt.": "participle", "pf.": "perfect", "ft.": "fut", "fut.": "fut",
         "den.": "verb denom", "cs.": "caus", "des.": "desiderative", "intv.": "verb intensive", "vb.": "verb", "ps.": "pass", "act.": "", "P.": "verb", "Ā.": "verb",
         "spv.": "adj", "cpv.": "adj", "gd.": "ger", "abs.": "ger", "inf.": "inf", "indecl.": "indecl", "indec.": "indecl", "indc.": "indecl", "ij.": "interj",
         "pcl.": "part", "pcls.": "part", "cj.": "conj", "prp.": "prep", "num.": "num", "nr.": "num", "ord.": "ord", "px.": "prefix", "sx.": "suffix",
         "aor.": "aor", "impf.": "pret", "impv.": "impv", "opt.": "opt", "pot.": "opt", "subj.": "subjunctive", "encl.": "clitic", "enc.": "clitic",
         "interr.": "interr", "inter.": "interr", "indef.": "indef", "rel.": "relative", "poss.": "poss", "pos.": "poss", "cor.": "correlative", "dim.": "diminutive",
         "onom.": "onomatopoeia", "red.": "", "redupl.": "", "imps.": "impersonal", "int.": "intr", "tr.": "tr", "neg.": "neg", "rfl.": "refl", "refl.": "refl", "dem.": "demonstrative"}
NUMBER = {"sg.": "singular", "s.": "singular", "pl.": "plural", "du.": "dual"}
CASE = {"nm.": "nominative", "nom.": "nominative", "ac.": "accusative", "in.": "instrumental", "d.": "dative", "ab.": "ablative", "g.": "genitive", "gen.": "genitive",
        "lc.": "locative", "vc.": "vocative", "voc.": "vocative"}
FOUND = {"RV.": "RV Early-Vedic", "AV.": "AV Early-Vedic", "YV.": "Early-Vedic", "VS.": "VS Early-Vedic", "TS.": "TS Early-Vedic", "SV.": "Early-Vedic", "Br.": "Late-Vedic",
         "ŚB.": "ŚBr Late-Vedic", "TBr.": "Late-Vedic", "U.": "Late-Vedic", "S.": "Late-Vedic", "E.": "Epic", "C.": "Classical", "V.": "Vedic", "P.": "Medieval"}
FIELD = {"gr.": "in grammar", "rh.": "in rhetoric", "rhet.": "in rhetoric", "ph.": "in philosophy", "phil.": "in philosophy", "leg.": "in law", "dr.": "in drama",
         "rit.": "in ritual", "B.": "Buddhist", "fig.": "figuratively", "metr.": "for the metre", "v. r.": "various reading", "v. l.": "various reading",
         "comm.": "according to the commentator", "conj.": "conjecture", "lex.": "lexicographers", "pers.": "person", "coll.": "collectively", "dbl.": "double"}
WRITTEN = {"esp.": "especially", "sts.": "sometimes", "gnly.": "generally", "prob.": "probably", "perh.": "perhaps", "etc.": "etc.", "&c.": "etc.", "i. e.": "i.e.",
           "e. g.": "e.g.", "opp.": "opposite of", "sp.": "specifically", "mg.": "meaning", "mgs.": "meanings", "ord.": "ordinary", "ord. mg.": "ordinary meaning", "sc.": "that is",
           "w.": "with", "fr.": "from", "hvg.": "having", "mtn.": "mountain", "lit.": "literally", "sthg.": "something", "athg.": "anything", "cp.": "compare", "ep.": "epithet",
           "pat.": "patronymic", "met.": "metronymic", "T.": "title", "N.": "name", "Ns.": "names", "incorr.": "incorrectly", "corr.": "correlative", "beg.": "beginning", "bg.": "beginning",
           "viz.": "namely", "exc.": "except", "lang.": "language", "app.": "in apposition", "impl.": "implied", "pred.": "predicatively", "st.": "stem", "str.": "strong", "strg.": "strong",
           "stg.": "strong", "wk.": "weak", "der.": "derivative", "vbl.": "verbal", "vbs.": "verbs", "cpds.": "compounds", "cpd.": "compound", "Cp.": "compare", "orig.": "originally",
           "rep.": "repeated", "s. v.": "under that word", "Jan.": "January", "Feb.": "February", "Sept.": "September", "Nov.": "November", "q. v.": "which see", "A. D.": "A.D.", "B. C.": "B.C.", "K.": "king", "equiv.": "equivalent", "exp.": "explanation",
           "&": "and", "ind.": "indicative", "cond.": "conditional", "emph.": "emphatic", "irr.": "irregular", "irreg.": "irregular", "advs.": "adverbs", "ads.": "adverbs", "prps.": "prepositions",
           "a. m.": "masculine adjective", "vbl. ɴ.": "verbal noun", "abst.": "abstract", "abs. ɴ.": "abstract noun", "nr.": "numeral", "obj.": "object", "sbj.": "subjunctive", "subj.": "subjunctive"}
ABSTRACT = "abst. ɴ."
BESIDE = {**CASE, **NUMBER, **WRITTEN, "m.": "masculine", "f.": "feminine", "n.": "neuter", "a.": "adjective", "ad.": "adverb", "pp.": "past participle", "den.": "denominative",
          "cs.": "causative", "—˚": "at the end of a compound", "˚—": "at the beginning of a compound", "V.": "Vedic", "C.": "Classical", "E.": "Epic", "Br.": "Brāhmaṇas",
          "S.": "Sūtras", "U.": "Upaniṣads", "P.": "Purāṇas", "RV.": "Rigveda", "AV.": "Atharvaveda", "YV.": "Yajurveda", "VS.": "Vājasaneyi-Saṃhitā", "TS.": "Taittirīya-Saṃhitā",
          "SV.": "Sāmaveda", "ŚB.": "Śatapatha-Brāhmaṇa", "v. r.": "various reading", "metr.": "for the metre", "gnly.": "generally", "v.": "see", "id.": "the same", "fp.": "future participle",
          "cpv.": "comparative", "spv.": "superlative", "Ā.": "middle voice", "tr.": "transitive", "int.": "intransitive", "ps.": "passive", "pr.": "present", "pt.": "participle"}
FORM_WORDS = re.compile(r"(?:or|also|rarely|rare|often|only|sometimes|generally|usually|mostly|in|of|and|strong|weak|middle|base|bases|stem|form|before|vowels|less|commonly|correct|once|"
                        r"very|either|after|for|perhaps|probably|incorrect|incorrectly|[&,;:.=±/?\s\d])*")
A_FORM = re.compile(r"(?<![^\s(,;=])(?:[-˚][^\W\d_][^\s,;()=]*|[a-zāīūṛṝḷṅñṭḍṇśṣṃḥ́̀̂̆-]*[āīūṛṝḷṅñṭḍṇśṣṃḥ́̀̂][^\s,;()=]*)")
POINTS = re.compile(r"^(?:or|also|=|v\.|sts\.|rarely|sometimes|often|nm\.|str\.|strg\.|wk\.|f\.|of|incorrect|[-˚])")
CONSTRUED = frozenset("saha prati upari samam sārdham antar sakāśāt -tas -artham -arthāya -nimittena -mitam".split())
DEGREE = {"cpv.": "comparative", "spv.": "superlative"}
COMPOUND = ("—˚", "˚—", "˚—˚")
HEADS = frozenset([*CASE, *NUMBER, *COMPOUND])         # labels that may begin a meaning
GENDER = frozenset(["m.", "f.", "n."])
JOINED = re.compile(r",? *(?:or|and|&) *")
PLACED = re.compile(r"\((at the (?:end|beginning)) of a compound\)[ ,]*(?:also )?$")


LEADS = re.compile(r"(?:^|(?<=[,;:.)]) ?|(?<= ))(?:or|and|&|=)$|(?:^|(?<= ))\(at the (?:beginning|end) of a compound\)$|(?:^|(?<=[,;:.)]))\s*(?:—|(?:also |only |often |sometimes |generally |rarely |usually )?(?:with|only|also|often|sometimes|generally|rarely|usually|especially|only in)"
                   r"(?: (?:following|preceding|relative|rel\.|neg\.|interr\.|correlative|accusative|genitive|locative|instrumental|dative|ablative))?)$")


@dataclass
class Node:
    kind: str                                          # text, label, bold, nagari, round, square
    text: str = ""
    inside: list = field(default_factory=list)
    tag: str = ""                                      # of a label: lex, ab, cl or per


def joined(flat: list[Node]) -> list[Node]:
    """Pieces of text that stand side by side as one: italics are a mark of their own, ‹m. {%or%} n.›."""
    out: list[Node] = []
    for node in flat:
        if node.kind == "text" and out and out[-1].kind == "text":
            out[-1].text += node.text
        else:
            out.append(node)
    return out


def nodes(marks: list[tuple[str, str]]) -> list[Node]:
    """The marked text as a tree: labels, forms in thick type, brackets and the text between them. A number at the end is that of the
    next word: ‹in every way; 1. {@-aṅga@}›."""
    marks = list(marks)
    while marks and (marks[-1][0] == "hom" or marks[-1][0] == "text" and not marks[-1][1].strip()):
        marks.pop()
    flat: list[Node] = []

    def put(text: str) -> None:
        for piece in re.split(r"([()\[\]])", text):
            if piece:
                flat.append(Node(piece if piece in "()[]" else "text", piece))

    def run(text: str) -> None:
        at = 0
        for m in NEST.finditer(text):
            put(text[at:m.start()])
            flat.append(Node("text", m[2]) if m[1] in ("ls", "lang", "bot", "zoo") else Node("label", m[2], tag=m[1]))
            at = m.end()
        put(text[at:])

    for kind, text in marks:
        if kind in ("lex", "ab", "cl"):
            flat.append(Node("label", text, tag=kind))
        elif kind == "bold":
            flat.append(Node("bold", re.sub(r"[,;:. ]+$", "", text)))
            if re.search(r"[,;:.]+ *$", text):
                put(re.search(r"[,;:.]+ *$", text)[0])
        elif kind == "nagari":
            flat.append(Node("nagari", text))
        elif kind == "hom":
            if any(n.kind == "text" and re.search(r"[^\W\d_]|√", n.text) for n in flat):      # ‹-vāpaṇa, n. 1. scattering›: there it tells two words apart
                put(text)
        else:
            run(text)
    stack: list[list[Node]] = [[]]
    for node in joined(flat):
        if node.kind in ("(", "["):
            stack.append([])
        elif node.kind in (")", "]"):
            if len(stack) > 1:
                inside = stack.pop()
                stack[-1].append(Node("round" if node.kind == ")" else "square", "", inside))
        else:
            stack[-1].append(node)
    while len(stack) > 1:                              # a bracket that is not closed
        inside = stack.pop()
        stack[-1].append(Node("text", "("))
        stack[-1].extend(inside)
    return stack[0]


GOVERNMENT = re.compile(r"(?:or|and|&|also|sts|rarely|rare|only|with|of|to|in|for|by|from|on|at|±|saha|prati|upari|samam|sārdham|iva|,|;|very|common|often|generally|especially|"
                        r"both|later|a|the|[.:/=+?]|\d|\s)+")
RARITY = re.compile(r"(?:very |rather )?(?:rare|common)")
LOOSE = "about|after|against|among|as|at|before|between|by|for|from|in|into|of|on|out of|over|regarding|than|through|to|towards|under|upon|with"
GAP = re.compile(rf"(?<![^\s(])(?:{LOOSE})\s*\0\s*(?:{LOOSE})(?![\w-])")     # two prepositions with the case of the first one between them


@dataclass
class Sense:
    text: str                                          # \1 stands for ‹id.›, \2 for ‹N.› alone, \3 for a dash
    classes: str                                       # the grammar that it stands under
    found: tuple[str, ...] = ()                        # the texts and periods in which the book finds it: ‹RV.›, ‹C.›
    star: bool = False                                 # an asterisk: only Indian lexicographers and grammarians have it (preface, p. viii)


@dataclass
class Reading:
    tags: list[str] = field(default_factory=list)
    senses: list[Sense] = field(default_factory=list)
    forms: list[str] = field(default_factory=list)     # feminine and other forms given in round brackets
    derivation: list[str] = field(default_factory=list)
    same: bool = False                                 # ‹id.›: the meaning of the word before it
    abstract: bool = False
    degree: str = ""                                   # comparative or superlative
    rest: str = ""                                     # what stands between the last sense and the next word
    found: list[str] = field(default_factory=list)     # texts and periods of a word without a meaning of its own

    def periods(self) -> list[str]:
        """Tags for where the word is found. ‹RV.› beside one sense shows that the word is in the Rigveda; ‹C.› beside one of several
        senses says nothing about the age of the word."""
        senses = [s.found for s in self.senses] or [tuple(self.found)]
        names = [x for found in senses for x in found]
        if not all(senses):
            names = [x for x in names if "Vedic" in FOUND[x]]
        starred = ["lex"] if self.senses and all(s.star for s in self.senses) else []
        return list(dict.fromkeys([tag for x in names for tag in FOUND[x].split()] + starred))


class Reader:
    def __init__(self, word: Word, inner: bool = False):
        self.word, self.out = word, Reading()
        self.inner = inner                             # the contents of a bracket
        self.opening = False                           # one of ‹V., C.:› has been read
        self.segment: list[str] = []
        self.fresh = True                              # nothing but labels has come since the last semicolon
        self.classes, self.labels = "", False          # the grammar of the sense that is being read
        self.found: list[str] = []                     # where the sense is found, and the senses after it
        self.lasting: list[str] = []

    def tag(self, names: str) -> None:
        for name in names.split():
            if name not in self.out.tags:
                self.out.tags.append(name)

    def say(self, text: str) -> None:
        if text.strip(" *"):
            self.fresh = self.opening = False
        self.segment.append(text)

    def close(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self.segment)).strip(" ,")
        star = bool(re.match(r"(?:\([^()]*\) )*\*", text))
        text = re.sub(r"\* ?", "", text)
        if text.strip(" ,;:."):
            self.out.senses.append(Sense(text, self.classes, tuple(dict.fromkeys(self.found or self.lasting)), star))
            self.found = []
        elif not self.inner:
            self.out.found += [x for x in self.found if x not in self.out.found]
        self.segment, self.fresh, self.labels = [], True, False

    def period(self, name: str, after: list[Node]) -> None:
        """‹RV.› beside a sense belongs to it. With a colon, ‹V., C.: leave; C.: quit›, or before the first sense it holds until the next one."""
        following = ""
        for n in after:
            if n.kind == "label" and n.tag == "ab" and re.sub("[¹²³]$", "", n.text) in FOUND:
                following += ","
            elif n.kind == "text":
                following += n.text
                if n.text.strip(" ,&"):
                    break
            else:
                break
        ahead = self.fresh and not "".join(self.segment).strip(" ,:")
        if ahead and (not self.out.senses or re.match(r"[ ,&]*:", following)):
            if not self.opening:
                self.lasting = []
            self.opening = True
            self.lasting.append(name)
        else:
            self.found.append(name)

    def label(self, node: Node, after: list[Node]) -> None:
        if node.tag != "ab" or re.sub("[¹²³]$", "", node.text) not in FOUND:
            self.opening = False
        name = re.sub(r"[¹²³]$", "", node.text)
        following = "".join(n.text if n.kind == "text" else "\0" for n in after[:2]).lstrip()
        if name == "id.":
            self.say("\1")
            self.out.same = True
        elif name == ABSTRACT:
            self.out.abstract = True
        elif name == "N.":
            if re.match(r"[a-zṛāīūś]", following) and not following.startswith("or "):
                self.say(" name ")
            else:
                self.say(" \2 ")
        elif node.tag == "ab" and name in FOUND:
            if re.search(r"(?<![^\s(])(?:the|of|in|to|by|with|and|for)\s*$", "".join(self.segment)):
                self.say(" " + {"V.": "Vedic", "C.": "Classical Sanskrit", "E.": "Epic Sanskrit", "Br.": "the Brāhmaṇas", "S.": "the Sūtras"}.get(name, BESIDE.get(name, name)))
            else:                                      # not ‹follower of the AV.›, ‹rare in C.›
                self.period(name, after)
            return
        elif self.fresh and self.out.senses and name in ("a.", "ad.") and (m := PLACED.search("".join(self.segment))):
            # ‹vehicle: —˚ a. having — as oneʼs vehicle›: still the noun
            self.segment = ["".join(self.segment)[:m.start()] + (f"({m[1]} of an adjective compound) " if name == "a." else f"({m[1]} of a compound; adverb) ")]
        elif self.fresh and name in CLASS:
            if name in DEGREE:
                self.out.degree = DEGREE[name]
            self.tag(CLASS[name])
            self.classes = f"{self.classes} {CLASS[name]}".strip() if self.labels else CLASS[name]
            self.labels = True
        elif self.fresh and name in NUMBER:
            self.segment.append(f" ({NUMBER[name]}) ")
        elif self.fresh and name in CASE:
            self.segment.append(f" ({CASE[name]}) ")
        elif name in COMPOUND:
            self.segment.append(" (at the end of a compound) " if name == "—˚" else " (at the beginning of a compound) ")
        elif name in FIELD:
            self.segment.append(f" ({FIELD[name]}) ")
        elif name in WRITTEN:
            self.say(f" {WRITTEN[name]} ")
        elif name in CASE:
            self.say(f" {CASE[name]} ")
        elif name in NUMBER:
            self.say(f" {NUMBER[name]} ")
        elif name in CLASS:
            if "".join(self.segment).strip().endswith((".", ":")) or not "".join(self.segment).strip():
                self.tag(CLASS[name])
            else:
                self.say({"m.": " masculine ", "f.": " feminine ", "n.": " neuter ", "a.": " adjective ", "ad.": " adverb ", "pp.": " past participle "}.get(name, f" {name} "))
        else:
            self.say(f" {node.text} ")

    def only_forms(self, inside: list[Node]) -> bool:
        """Whether a bracket holds nothing but other forms of the word, or words that it is construed with: ‹or -yá›, ‹nm. -rāṭ›, ‹= -yajña›."""
        labels = {re.sub(r"[¹²³]$", "", n.text) for n in inside if n.kind == "label"}
        said = nfc("".join(n.text for n in inside if n.kind == "text"))
        if any(n.kind in ("round", "square") for n in inside) or not labels <= set(BESIDE):
            return False
        bold = any(n.kind == "bold" for n in inside)
        whole = "".join(n.text for n in inside).strip()
        return bool((bold or POINTS.match(whole) and A_FORM.search(decomposed(said))) and FORM_WORDS.fullmatch(A_FORM.sub(" ", decomposed(said))))

    def beside(self, inside: list[Node]) -> None:
        """The forms of such a bracket as a note."""
        text = beside(inside)
        bold = [form.strip() for n in inside if n.kind == "bold" for form in n.text.split(",")]
        if bold and all(form in CONSTRUED for form in bold):
            return
        if re.sub("[-˚]", "", text) == re.sub("[-˚]", "", ", ".join(bold)):          # nothing but forms
            kind = "feminine " if all(re.search("[āīū]̆?́?$", decomposed(form)) for form in bold) else "also "
            text = kind + text
        self.out.forms.append(text)

    def round(self, node: Node) -> None:
        inside = node.inside
        labels = [re.sub(r"[¹²³]$", "", n.text) for n in inside if n.kind == "label"]
        said = "".join(n.text for n in inside if n.kind == "text").strip()
        if labels == ["f.", "id."] and not said:       # ‹valg-ú, a. (f. id.) comely›
            self.out.forms.append("feminine of the same form")
            return
        if self.only_forms(inside):
            self.beside(inside)
            return
        said = re.sub(r"(?<![^\s,;(])(?:" + "|".join(sorted(CONSTRUED, key=len, reverse=True)) + r")(?![^\s,;)])", "", said).strip()
        periods = [x for x in labels if x in FOUND]
        if labels and (not said or GOVERNMENT.fullmatch(said)):
            plain = [x for x in labels if x not in FOUND]
            if periods and (not plain or all(x in ("gnly.", "sts.", "esp.") for x in plain)):
                if self.inner or self.out.senses or not self.fresh or "".join(self.segment).strip():
                    self.found += periods
                else:                                  # ‹ukthá (V.), n. praise; hymn›
                    self.lasting += periods
                return
            if plain and all(x in CASE or x in COMPOUND or x in ("gnly.", "sts.", "esp.", "w.", "opp.", "inf.", "pt.", "pr.", "pp.", "ord. mg.", "mg.", "ord.", "P.", "Ā.", "vbl. ɴ.", "ɴ.", "a.", "v. r.") or x in FOUND for x in plain):
                self.found += periods
                return
        if not labels and RARITY.fullmatch(said):
            return
        if said.startswith("√") or re.match(r"nm\.|Pr\.", " ".join(labels)) and not re.search("[a-z]{4}", said):
            if said.startswith("√"):
                self.out.derivation.append(said)
            return
        inner = Reader(self.word, inner=True)
        inner.fresh = False
        inner.walk(inside)
        inner.segment = [t for t in inner.segment]
        text = re.sub(r"\s+", " ", "; ".join([*(s.text for s in inner.out.senses), "".join(inner.segment).strip()])).strip(" ;,")
        text = re.sub(r"^\((.*)\)$", r"\1", text)
        self.found += [*inner.found, *inner.lasting, *(x for s in inner.out.senses for x in s.found)]
        if text:
            self.segment.append(f" ({text}) ")

    def walk(self, tree: list[Node]) -> None:
        for i, node in enumerate(tree):
            if node.kind == "label":
                self.label(node, tree[i + 1:])
            elif node.kind == "round":
                said = len(self.segment)
                self.round(node)
                if len(self.segment) == said and GAP.search("".join(self.segment)[-12:] + "\0" + "".join(n.text for n in tree[i + 1:i + 2] if n.kind == "text")[:12]):
                    self.say(" … ")                    # ‹turn from (ab.) to (ac.)›
            elif node.kind == "square":
                self.out.derivation.append(written(node.inside))
            elif node.kind == "bold":
                self.say(f" {node.text} ")
            elif node.kind == "nagari":
                continue
            else:
                text, apart = node.text, self.apart(node.text, tree[i + 1:i + 9])
                if apart:
                    text = text.rstrip()[:-1]
                for piece in re.split(r"(;|〈\d+\.〉)", text):
                    if piece == ";" or piece.startswith("〈"):
                        self.close()
                    elif self.fresh and self.segment and JOINED.fullmatch(piece) and tree[i + 1:i + 2] and tree[i + 1].text in HEADS:
                        self.segment.append(piece)     # ‹in. or ab. X›
                    elif self.fresh and self.labels and JOINED.fullmatch(piece) and tree[i + 1:i + 2] and tree[i + 1].text in GENDER:
                        continue                       # ‹m. or n. X›
                    elif piece.strip(" ,"):
                        self.say(piece)
                    else:
                        self.segment.append(piece)
                if apart:
                    self.close()

    def apart(self, text: str, after: list[Node]) -> bool:
        """‹delay: ab. so late›, ‹cloth: du. upper and lower garment›: after a colon a case, a number or the place in a compound begins a
        new meaning. ‹give, to: d.› only tells what the word governs."""
        if self.inner or not text.rstrip().endswith(":") or not ("".join(self.segment) + text).strip(" ,:") or not after or after[0].kind != "label" or after[0].text not in HEADS:
            return False
        for node in after[1:]:                         # the first thing after all labels: ‹in., ab. or -tas, by force›
            if node.kind == "label" and node.text in HEADS or node.kind == "text" and re.fullmatch(r"[\s,]*(?:or|and|&)?\s*", node.text):
                continue
            return node.kind != "text" or not re.match(r"\s*[.;:)]", node.text)
        return True

    def read(self) -> Reading:
        tree = nodes(self.word.marks)
        skip = 0
        while (len(tree) > skip + 2 and tree[skip].kind == "text" and re.fullmatch(r"[, ]*(?:or|and|&) *", tree[skip].text)
               and tree[skip + 1].kind == "label" and tree[skip + 1].text in HEADS):
            skip += 2                                  # ‹-m, or ˚—, ad. equally›
        if skip:
            self.tag("adv")
            self.classes, self.labels = "adv", True
        self.walk(tree[skip:])
        self.close()
        return self.out


def unfinished(text: str) -> str:
    """A meaning without what leads over to the next form: ‹downwards: — {@kṛ,@} humble›, ‹exclamation: with {@kṛ,@} utter it›."""
    while (m := LEADS.search(text)) is not None:
        text = text[:m.start()].rstrip(" ,;:")
    return text


def decomposed(text: str) -> str:
    """Accents as characters of their own; the letters of the transliteration stay whole."""
    return re.sub("[áíúéóàìùèòâîûêôẹọ]", lambda m: unicodedata.normalize("NFD", m[0]), nfc(text))


def beside(tree: list[Node]) -> str:
    """Forms in a bracket as plain text, with their labels written out."""
    out = "".join(BESIDE.get(re.sub(r"[¹²³]$", "", n.text), n.text) if n.kind == "label" else n.text for n in tree if n.kind != "nagari")
    return nfc(re.sub(r"\s+", " ", out).strip(" ,;:."))


def written(tree: list[Node]) -> str:
    """A note of the book as plain text."""
    out = []
    for n in tree:
        if n.kind == "round":
            out.append(f"({written(n.inside)})")
        elif n.kind == "square":
            out.append(f"[{written(n.inside)}]")
        elif n.kind == "label":
            name = re.sub(r"[¹²³]$", "", n.text)
            out.append({**CASE, **NUMBER, **WRITTEN}.get(name, {"a.": "adjective", "pp.": "past participle", "den.": "denominative", "cs.": "causative"}.get(name, n.text)))
        elif n.kind != "nagari":
            out.append(n.text)
    return nfc(re.sub(r"\s+", " ", "".join(out)).strip())
