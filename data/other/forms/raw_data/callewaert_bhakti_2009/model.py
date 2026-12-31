"""Turn the parsed entries into Jambu rows and an audit.

Every printed form becomes one row for each early language in whose texts the dictionary quotes it.
Relations are the dictionary's own: forms printed under a headword are its variants, hyphenated
sub-headwords are compounds, ``[see X]`` joins an entry to X, ``[P. …]`` names a donor.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from os.path import commonprefix
from unicodedata import normalize

import origin
import roman
from parse import UNKNOWN

SOURCE = "callewaert2009"
# Whose language a text is in. The Rāmacaritamānasa and the Padmāvata are Awadhi; the Kṛṣṇa poets
# write Braj; four songs of Kevalarāma are Panjabi. Everything else (Kabīr, Dādū, Nāmdev, the Ādi
# Granth, the Sarvāṅgī …) is mixed and goes under Old Hindi, as do words with a count and no citation.
AWADHI, BRAJ, PANJABI, MIXED = "OAw", "Brj", "OP", "OH"
TEXT_LANGUAGE = dict.fromkeys(("T", "P"), AWADHI) | dict.fromkeys(
    ("Su", "N", "G", "Gc", "H", "HA", "HK", "Ke", "V"), BRAJ)
PANJABI_SONGS = {"111", "114", "118", "122"}            # of Kevalarāma
NAMED = {"Padmāvata": AWADHI, "Tulsī": AWADHI, "Tulasī": AWADHI, "Nandadāsa": BRAJ, "Sūra": BRAJ, "Sūr": BRAJ}
ORDER = (AWADHI, BRAJ, PANJABI, MIXED)
POS = {"verb", "noun", "adj", "adv", "pron", "postp", "prep", "conj", "interj", "part", "prefix", "suffix",
       "clitic", "num"}
# first or last members that make a derived word rather than a compound
AFFIXES = set("""अ अन अण अनु कु सु नि निर् निर निः निह दुर दुर् दुः दु बि वि प्र प्रति परि सम सम् सं स सह अप अव अभि
 उप उत बे ना ग़ैर हर अति हारा हारी हार हारे हारौ वाला वाले वाली वारी वारे वारो दार बाज कारी कार रूपी मय वंत वंती ता""".split())


VOWELS = "aāiīuūeoïü"
# a letter that endings do not have: गुरु-deva, भय-ānaka
ENDING = r"[^aāiīuūeoïüṃ\u0303hnṇvylḍṛ]"


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, _skeleton(a), _skeleton(b), autojunk=False).ratio()


def _alike(a: str, b: str) -> float:
    """Similarity of two words; compounds must agree in each member (कल्प-तरु is not कलप-द्रुम)."""
    parts, others = a.strip("-").split("-"), b.strip("-").split("-")
    whole = similarity(a, b)
    if len(parts) != len(others):                             # गो-साँइहि, गोसाँइहि
        return whole if whole >= 0.87 else 0
    return min(whole, *map(similarity, parts, others))


def _bones(word: str) -> str:
    """The consonants, less the spelling differences: भुवन and भुअन, क्षेम and छेम, मूल and मूर, द्वार and
    दुआर, तत्त्व and तत, फांस and पास."""
    for a, b in (("jñ", "g"), ("kṣ", "kh"), ("ch", "kh"), ("ḍ", "ṛ"), ("l", "r")):
        word = word.replace(a, b)
    word = re.sub(r"([bcdgjkptṭḍ])\1", r"\1", word)
    word = re.sub("(?<=.)[yv](?=[aāiīuūeoṛ])", "", word)
    word = re.sub("[aeiouï]", "", re.sub("n(?=[^aeiou])", "", _skeleton(re.sub("(?<=[bcdgjkptṭṛ])h", "", word))))
    return word


def _consonants(a: str, b: str) -> float:
    """Similarity of two words by their consonants, whatever case ending one of them has (एक, एकन्ह)."""
    a, b = sorted((_bones(a), _bones(b)), key=len)
    if b.startswith(a) and re.fullmatch("[nhm]*", b[len(a):]):
        return 1.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _same_members(a: str, b: str) -> bool:
    parts, others = a.strip("-").split("-"), b.strip("-").split("-")
    if len(parts) != len(others):
        return _consonants("".join(parts), "".join(others)) >= 0.85
    return all(_consonants(p, o) >= 0.75 and (p[:1] in VOWELS) == (o[:1] in VOWELS) for p, o in zip(parts, others))


def _whole(word: str, native: str) -> str:
    """The bracket after रन-भूमि says only "रण-": complete it from the headword."""
    given, parts = word.strip("-").split("-"), native.split("-")
    if len(given) < len(parts):
        if word.endswith("-"):
            return "-".join(given + parts[len(given):])
        if word.startswith("-"):
            return "-".join(parts[:-len(given)] + given)
    return word


def _skeleton(word: str) -> str:
    """Spelling differences that the manuscripts make freely do not count."""
    word = re.sub("[\u0303\u0325’-]", "", word)
    for a, b in (("ā", "a"), ("ī", "i"), ("ū", "u"), ("ai", "e"), ("au", "o"), ("ṃ", "n"), ("ṅ", "n"), ("ñ", "n"),
                 ("ṇ", "n"), ("ś", "s"), ("ṣ", "s"), ("v", "b"), ("y", "j"), ("ṛ", "r"), ("ḍ", "d")):
        word = word.replace(a, b)
    return word


def languages(sense: dict) -> set[str]:
    out = set()
    for cite in sense["cites"]:
        siglum, number = re.match(r"([^\d]+)(\d+)", cite).groups()
        if siglum == "Ke" and number in PANJABI_SONGS:
            out.add(PANJABI)
        elif siglum != UNKNOWN:
            out.add(TEXT_LANGUAGE.get(siglum, MIXED))
    for count in sense["counts"]:
        for name in re.findall(r"[A-ZĀ][a-zāīū]*", count.partition(" in ")[2]):
            out.add(TEXT_LANGUAGE.get(name) or NAMED.get(name, MIXED))
    return out


# ---------------------------------------------------------------- meanings


# remarks that belong to a verb wherever it is used: "to raise (up)", "to call (oneself)", "to play (an instrument)"
GENERAL = re.compile(r"\((?:(?:especially|specifically)\b.*"
                     r"|(?:(?:at|away|from|up|in|into|for|or|one|oneself|someone|something|across|along|by|the|within|to|make"
                     r"|with|off|out|on|of|over|down|back)[ ,]*)+"
                     r"|an instrument|a game|food|clothes|grain|flowers|pearls(?:, or flowers)?|animals|a bow|an arrow|arrows"
                     r"|a picture|a garland|plaster|water|a burden)\)")


def _group(pieces: list[dict], tags: list[str], lead: bool = False) -> dict:
    return {"pieces": pieces, "tags": tags, "lead": lead}


def _bare(pieces: list[dict], tags: list[str]) -> list[dict]:
    """A verb's meanings without the remarks that fit one quotation: "to come (of death)", "to utter (the Name)"."""
    if "verb" not in tags and not (pieces and pieces[0]["gloss"].startswith("to ")):
        return pieces
    return [p | {"gloss": re.sub(r" ?(\([^()]*\))(?=$|[,;:])", lambda m: m.group() if GENERAL.fullmatch(m.group(1)) else "",
                                 p["gloss"])} for p in pieces]


def _lexical(tags: list[str]) -> list[str]:
    """Labels that a form without a definition shares with the form whose definition it takes."""
    noun = "noun" in tags
    return [t for t in tags if t != "pl" and (t not in "fm" or noun)]


def resolve(senses: list[dict], inherited: list[dict], headword: bool = False,
            verb: frozenset[str] = frozenset(("verb", "tr", "intr"))) -> list[dict]:
    """Give every sense of a form its meaning: its own, or that of the entry before it.

    ``inherited`` is the meaning of the preceding form, "the same meaning as the previous entry" in the
    book's own words. The result keeps each sense's evidence: [{"groups", "fresh", "langs", "own"}].
    In a headword's "754; f. 1. mind; 2. courage" the number counts the word itself; in a form's
    "43; to question (Rāma!)" it counts the general meaning, and the definition is an extra one.
    A definition "to …" without a label takes the labels in ``verb`` from the form before.
    """
    out: list[dict] = []
    first = next((i for i, s in enumerate(senses) if any(p["gloss"] and not p["cont"] for p in s["pieces"])), 0)
    start = 0
    if not any(s["cites"] for s in senses[:first]):
        start = first if headword else int(any(s["number"] for s in senses[1:]) and first > 0)
    lead = list(dict.fromkeys(t for s in senses[:start] for p in s["pieces"] for t in p["tags"]))
    counted = set().union(*map(languages, senses[:start]))
    for at, sense in enumerate(senses[start:], start):
        labels = list(dict.fromkeys(t for p in sense["pieces"] for t in p["tags"]))
        own = [p for p in sense["pieces"] if p["gloss"]]
        langs = languages(sense)
        numbered = bool(sense["number"])
        if own:
            tags = labels if set(labels) & POS else [*lead, *(t for t in labels if t not in lead)]
            if not set(tags) & POS and inherited and own[0]["gloss"].startswith("to "):
                before = next((g["tags"] for g in inherited if "verb" in g["tags"]), [])
                tags = [*(t for t in before if t in verb), *tags]
            # "without thorns: 1. free; relieved … 2. at ease; secure"
            introduces = not (numbered or langs or sense["counts"]) and [s["number"] for s in senses[at + 1:at + 2]] == ["1"]
            out.append({"groups": [_group(own, tags, introduces)], "fresh": numbered or not out, "langs": langs,
                        "own": True, "numbered": numbered})
        else:
            source = out[-1]["groups"] if out else inherited
            groups = []
            for group in source:
                tags = _lexical(group["tags"])
                if set(labels) & POS:
                    tags = labels
                else:
                    tags = [*tags, *(t for t in labels if t not in tags)]
                groups.append(_group(group["pieces"], tags, group["lead"]))
            if not groups and labels:
                groups = [_group([], labels)]
            out.append({"groups": groups, "fresh": True, "langs": langs, "own": False, "numbered": True})
    if counted and out:
        out.insert(1, out[0] | {"langs": counted})
    return out


def handed_on(resolved: list[dict], inherited: list[dict]) -> list[dict]:
    """The meaning that a following form without a definition takes: contextual meanings stay behind."""
    return _general(resolved, True) or inherited or _general(resolved, False)


def _general(resolved: list[dict], strictly: bool) -> list[dict]:
    """The meanings without "cont." When a remark ties a whole sense to its quotation, ``strictly`` keeps it only
    if it is numbered."""
    out: list[dict] = []
    for sense in resolved:
        for group in sense["groups"]:
            given = [p for p in group["pieces"] if not p["cont"]]
            pieces = _bare(given, group["tags"])
            tied = all(a != b for a, b in zip(given, pieces))
            if not given or (strictly and tied and not sense["numbered"]):
                continue
            entry = _group(pieces, _lexical(group["tags"]), group["lead"])
            if entry not in out:
                if sense["fresh"] or not out:
                    out.append(entry)
                else:
                    out[-1] = _group(out[-1]["pieces"] + [p for p in pieces if p not in out[-1]["pieces"]],
                                     list(dict.fromkeys(out[-1]["tags"] + entry["tags"])), out[-1]["lead"])
    return out


def compose(senses: list[dict]) -> tuple[str, list[str]]:
    """(definition, tags) of the senses that belong to one row."""
    groups: list[tuple[bool, list[dict]]] = []
    tags: list[str] = []
    for sense in senses:
        for group in sense["groups"]:
            tags += [t for t in group["tags"] if t not in tags]
            if sense["fresh"] or not groups or groups[-1][0]:
                groups.append((group["lead"] and not groups, list(group["pieces"])))
            else:
                groups[-1][1].extend(group["pieces"])
    texts, seen, before = [], set(), ""
    for lead, pieces in groups:
        parts, contextual = [], False
        for piece in pieces:
            words = re.sub(r"^(?:an?|the) (?![A-Z])", "", piece["gloss"])      # "the Name" is not "name"
            words = words if words[:4] == "the " else words.lower()
            if words in seen:
                continue
            seen.add(words)
            parts.append(("(contextually) " if piece["cont"] and not contextual else "") + piece["gloss"])
            contextual = piece["cont"]
        if parts and lead:
            before = "; ".join(parts)
        elif parts:
            texts.append("; ".join(parts))
    text = "; ".join(f"{i}. {t}" for i, t in enumerate(texts, 1)) if len(texts) > 1 else "".join(texts)
    return ": ".join(t for t in (before, text) if t), tags


# ---------------------------------------------------------------- forms and lexemes


def rehome(forms: list[dict]) -> list[dict]:
    """Give a numbered sense back to the word whose numbering it continues.

    "अंबर 1. clothes. — अंबर-हरे stealing of the clothes. — 2. the sky": the second sense is printed
    after a compound or an idiom but belongs to अंबर. A number that opens a form belongs to the form.
    """
    out = [form | {"senses": [], "moved": []} for form in forms]
    last = [0] * len(forms)
    for at, form in enumerate(forms):
        owner = at
        for sense in form["senses"]:
            if sense["number"]:
                number = int(sense["number"])
                opens = sense is form["senses"][0] and not is_phrase(form)
                before = [at] if number == 1 or opens else [q for q in range(at, -1, -1) if last[q] == number - 1]
                if not before and is_phrase(form):
                    before = [q for q in range(at - 1, -1, -1) if not is_phrase(forms[q])]
                owner = before[0] if before else at
                last[owner] = number
                if owner != at:
                    out[owner]["moved"].append(f"sense {number} printed after {form['head']}")
            out[owner]["senses"].append(sense)
    return out


def is_reduplicated(native: str) -> bool:
    """करि-करि, तित-तितही"""
    parts = [_skeleton(roman.romanise(p)) for p in native.split("-") if p]
    return len(parts) == 2 and len(commonprefix(parts)) >= 0.6 * max(map(len, parts))


def is_phrase(segment: dict) -> bool:
    """Idioms ("~ करना") and phrases: they illustrate the word before them and are not entries."""
    return segment["kind"] == "~" or bool(re.search(r"[~ ()]", re.sub(r"\s*[/,]\s*", "/", segment["head"].strip())))


def alternatives(head: str) -> list[str]:
    """"धरती-अंबर/अंवर" stands for धरती-अंबर and धरती-अंवर; "नाहिं/ नाहि" for two spellings."""
    out: list[str] = []
    for part in re.split(r"\s*[/,]\s*", head.strip(" ।,;")):
        if part and out and "-" in out[0] and "-" not in part:
            first, _, last = out[0].rpartition("-")
            whole, tail = (similarity(roman.romanise(part), roman.romanise(w)) for w in (out[0], last))
            if tail > whole:
                part = f"{first}-{part}"
        if part and part not in out:
            out.append(part)
    return out


class Entry:
    """One dictionary entry on its way to becoming rows."""

    def __init__(self, record: dict, reader: roman.Reader, inherited: dict[int, list[dict]] | None = None,
                 decided: dict[int, tuple[int | None, int | None, str]] | None = None, said: dict[str, str] | None = None):
        self.id, self.record, self.reader = record["id"], record, reader
        self.inherited = inherited or {}                      # definitions printed elsewhere, by segment
        self.decided = decided or {}                          # what each form is, by segment
        self.said = dict(said or {})                          # what it is by relations.tsv, by printed form
        self.homonym = record["homonym"]
        self.segments = rehome(record["forms"])
        self.forms: list[dict] = []
        self.lexemes: list[dict] = []
        self.phrases: list[dict] = []
        main = self.segments[0]
        labels = {t for sense in main["senses"][:2] for piece in sense["pieces"] for t in piece["tags"]}
        self.affix = main["head"].startswith("-") or main["head"].strip().endswith("-") or "prefix" in labels \
            or "suffix" in labels
        self.equivalents = _words(main)
        printed = {t for f in self.segments if not is_phrase(f) for s in f["senses"] for p in s["pieces"] for t in p["tags"]}
        # with both "vt." and "vi." in the entry, an unlabelled "to …" could be either
        self.verb = frozenset(("verb",) if {"tr", "intr"} <= printed else ("verb", "tr", "intr"))
        self.bundle = False
        self._read_main(main)
        for number, segment in enumerate(self.segments[1:], 1):
            self._read_sub(number, segment)
        self._borrow_from_next()

    # -- headword

    def _read_main(self, main: dict) -> None:
        first, _, last = self.homonym.partition("-")
        parts = _bundle(main["senses"], int(last) - int(first) + 1) if last else [main["senses"]]
        self.bundle = len(parts) > 1
        for at, senses in enumerate(parts, 1):
            suffix = f":l{at}" if self.bundle else ""
            self.lexemes.append({"parent": None, "origin": _origin(senses), "forms": []})
            self._add(alternatives(main["head"]), suffix, 0, senses, self.inherited.get(1 - at, []),
                      len(self.lexemes) - 1, "headword")

    def _add(self, natives, suffix, segment, senses, inherited, lexeme, relation) -> None:
        resolved = resolve(senses, inherited, relation == "headword", self.verb)
        brackets = _origin(senses)
        meaning = handed_on(resolved, inherited)
        for at, native in enumerate(natives, 1):
            text, basis = self._sound(native, brackets)
            form = {"segment": segment or -lexeme, "suffix": suffix + (f":a{at}" if len(natives) > 1 else ""),
                    "native": native, "roman": text, "basis": basis, "senses": resolved, "meaning": meaning,
                    "lexeme": lexeme, "relation": relation, "origin": brackets, "phrase_langs": set(),
                    "empty": not senses}
            self.forms.append(form)
            self.lexemes[lexeme]["forms"].append(form)

    def _sound(self, native: str, brackets: dict) -> tuple[str, str]:
        """The romanisation, and how doubtful letters were settled."""
        words = brackets.get("words", []) + brackets.get("sanskrit", [])
        words += [w for w in self.equivalents if w not in words]
        return self.reader.read(native, words, not words, self.id)

    # -- sub-headwords

    def _read_sub(self, number: int, segment: dict) -> None:
        head = segment["head"].strip(" ।")
        if is_phrase(segment) or (head.startswith("-") and not self.affix):
            langs = {lang for s in segment["senses"] for lang in languages(s)}
            self.forms[-1]["phrase_langs"] |= langs
            self.phrases.append({"segment": number, "head": head, "senses": resolve(segment["senses"], []),
                                 "after": self.forms[-1]["native"], "langs": langs,
                                 "why": "phrase" if is_phrase(segment) else "fragment"})
            return
        natives, brackets = alternatives(head), _origin(segment["senses"])
        if number not in self.decided:
            relation = self.said.pop(natives[0], "")
            self.decided[number] = self._as_said(relation) if relation else \
                self._relate(natives[0], self._sound(natives[0], brackets)[0], brackets, segment["senses"])
        lexeme, parent, relation = self.decided[number]
        inherited = self._handed(relation, lexeme, natives[0], brackets)
        if lexeme is None:
            self.lexemes.append({"parent": parent, "origin": brackets, "forms": []})
            lexeme = len(self.lexemes) - 1
        self._add(natives, f":s{number:02d}", number, segment["senses"], self.inherited.get(number, inherited),
                  lexeme, relation)

    def _as_said(self, relation: str) -> tuple[int | None, int | None, str]:
        """relations.tsv: "own word", "compound" or "derivative" (of the headword), "variant of X" (a form above),
        "form of word 2" (of an entry that lists several)."""
        if relation.startswith("form of word "):
            return int(relation.removeprefix("form of word ")) - 1, None, "variant"
        if relation.startswith("variant of "):
            named = relation.removeprefix("variant of ")
            for form in reversed(self.forms):
                if form["native"] == named:
                    return form["lexeme"], None, "variant"
            raise ValueError(f"relations.tsv: {self.id} has no form {named} above")
        assert relation in ("own word", "compound", "derivative"), relation
        return None, None if relation == "own word" else 0, relation

    def _relate(self, native: str, text: str, brackets: dict,
                senses: list[dict]) -> tuple[int | None, int | None, str]:
        """(the word it is a form of, else None; the word it is built on, if any; name of the relation)"""
        previous = self.forms[-1]
        printed = [p for s in senses for p in s["pieces"] if p["gloss"]]
        content = _content([_group(printed, [])])
        words = brackets.get("words", []) + brackets.get("sanskrit", [])
        if self.bundle:
            return None, None, "form of a bundled entry"
        if self.affix:
            same = self._closest(text, self.lexemes[1:], 0.75, content)
            if same is None and "-" not in native and _bones(text) == _bones(self.forms[0]["roman"].strip("-")):
                same = 0
            return (None, 0, "derivative") if same is None else (same, None, "variant")
        if words:
            return self._by_bracket(brackets, words, native, text, content)
        if is_reduplicated(native):
            return None, 0, "reduplicated"
        if "-" in native:
            named = [word[2] or word[0] for word in brackets.get("see", [])]
            same = next((f["lexeme"] for f in self.forms if f["native"] in named and _same_members(text, f["roman"])), None) \
                if named else self._closest(text, self.lexemes, 0.75, content)
            return (None, 0 if self._is_member(native) else None, "compound") if same is None else (same, None, "variant")
        if self._is_built_on(text, printed, content):
            return None, 0, "derivative"
        return previous["lexeme"] if previous["lexeme"] and self._nearer(text, previous) else 0, None, "variant"

    def _handed(self, relation: str, lexeme: int | None, native: str, brackets: dict) -> list[dict]:
        """The meaning of a form printed without one: "the same as the previous entry", but a compound
        takes that of another compound only (कोसल-नाथ, कोसल-पति), and a plain word that of a plain one."""
        previous = self.forms[-1]
        if lexeme is not None:
            return self._last(lexeme)["meaning"]
        if self.bundle:
            return [g for x in self.lexemes for f in x["forms"][:1] for g in f["meaning"] if f["relation"] == "headword"]
        if relation == "reduplicated":
            return self._last(0)["meaning"] if "-" in previous["native"] else previous["meaning"]
        if "-" in native or self.affix:
            return previous["meaning"] if "-" in previous["native"] and not brackets.get("see") else []
        return previous["meaning"]

    def _last(self, lexeme: int) -> dict:
        return self.lexemes[lexeme]["forms"][-1]

    def _closest(self, text: str, lexemes: list[dict], enough: float, content: set[str]) -> int | None:
        """The compound printed before that this one spells or inflects differently. With a definition of
        its own that shares no word with the other's it is another compound (राज-कुँवर, राज-मराल)."""
        best: tuple[float, int | None] = (0.0, None)
        for lexeme in lexemes:
            meaning = set().union(*(_content(form["meaning"]) for form in lexeme["forms"]))
            for form in lexeme["forms"][-6:]:
                score = similarity(text, form["roman"])
                if text.count("-") != form["roman"].count("-"):          # त्रि-पुर, त्रिपुर
                    alike = score >= 0.87
                else:
                    alike = "-" in text and score >= enough and _same_members(text, form["roman"]) \
                        and (not content or _alike(text, form["roman"]) >= 0.6)
                score += _consonants(text, form["roman"])
                if alike and score > best[0] and self._agrees(content, meaning, text, form["roman"], lexeme):
                    best = (score, self.lexemes.index(lexeme))
        return best[1]

    def _agrees(self, content: set[str], meaning: set[str], a: str, b: str, lexeme: dict) -> bool:
        """Can two compounds be one? Not if both are defined, in different words, and the spelling differs too.
        Words that define the headword do not count: बेद-मंत्र and बेद-मत are both "Vedic"."""
        def bare(word: str) -> str:
            return re.sub(r"[aāiīuūeoṃ\u0303]+$", "", word).replace("\u0303", "ṃ")

        def feminine(word: str) -> bool:
            return word.rstrip("ṃ\u0303")[-1:] in "iī"
        shared = content & meaning
        if lexeme is not self.lexemes[0] and content - (head := _content(self.forms[0]["meaning"])):
            shared = {w for w in shared if not any(len(commonprefix([w, h])) >= max(3, 0.6 * len(h)) for h in head)}
        return not content or bool(shared) or bare(a) == bare(b) and feminine(a) == feminine(b)

    def _is_built_on(self, text: str, printed: list[dict], content: set[str]) -> bool:
        """गुरुदेव under गुरु, भयानक under भय: longer by more than an ending, and with another meaning."""
        head = self.forms[0]
        stem = re.sub(r"[aāiīuūeo\u0303ṃ]+$", "", head["roman"])
        glosses = [p["gloss"] for p in printed] + [p["gloss"] for g in head["meaning"] for p in g["pieces"]]
        return len(stem) > 1 and text.startswith(stem) and similarity(text, head["roman"]) < 0.85 and bool(re.search(ENDING, text[len(stem):])) \
            and bool(content) and not content & _content(head["meaning"]) and not any(g.startswith("to ") for g in glosses)

    def _is_member(self, native: str) -> bool:
        """Does the compound contain the headword (or the headword's modern equivalent)?"""
        targets = {f["roman"] for f in self.lexemes[0]["forms"]} | {roman.witness(w) for w in self.equivalents}
        parts = [roman.romanise(p) for p in native.split("-") if p]
        return any(similarity(p, t) >= 0.7 for p in parts for t in targets if t)

    def _nearer(self, text: str, previous: dict) -> bool:
        """After a compound or a derived word: does a plain form continue it, or the headword?"""
        head = max(similarity(text, f["roman"]) for f in self.lexemes[0]["forms"])
        there = max((similarity(text, f["roman"]), "-" not in f["roman"]) for f in self.lexemes[previous["lexeme"]]["forms"])
        return there[0] > head and (there[1] or there[0] >= 0.88)

    def _by_bracket(self, brackets: dict, words: list[str], native: str, text: str,
                    content: set[str]) -> tuple[int | None, int | None, str]:
        """A sub-headword with an equivalent of its own: same word, a word built on it, or another word."""
        mine = [w for w in (roman.witness(_whole(word, native)) for word in words) if w]
        for at in (0, *range(len(self.lexemes) - 1, 0, -1)):
            lexeme = self.lexemes[at]
            if all(native.count("-") != form["native"].count("-") for form in lexeme["forms"]):
                continue                                      # पाट-महिषी under पाट
            theirs = [roman.witness(w) for w in lexeme["origin"].get("words", []) + lexeme["origin"].get("sanskrit", [])
                      + _referred(lexeme["origin"])]
            theirs += [form["roman"] for form in lexeme["forms"]]
            meaning = set().union(*(_content(form["meaning"]) for form in lexeme["forms"]))
            if "-" in native and not any(_same_members(text, form["roman"]) for form in lexeme["forms"]):
                continue                                      # the same modern equivalent, but as a gloss
            if any(similarity(a, b) >= 0.88 and ("-" not in native or _alike(a, b) >= 0.8 and _same_members(a, b)
                                                 and self._agrees(content, meaning, a, b, lexeme))
                   for a in mine for b in theirs if b):
                return at, None, "variant"
        theirs = [roman.witness(w) for w in self.equivalents] + [self.forms[0]["roman"]]
        contained = any(len(_skeleton(b)) >= 3 and _skeleton(b) in _skeleton(a) for a in mine for b in theirs if a and b)
        if contained or (self._is_member(native) if "-" in native else self._takes_apart(words)):
            return None, 0, "compound" if "-" in native else "derivative"
        return None, None, "own word"

    def _takes_apart(self, words: list[str]) -> bool:
        """"दिनेश [दिन-ईश]" under दिन, "पूरणहार [-हारा]" under पूरण: the bracket shows that the headword is a part."""
        heads = [self.forms[0]["roman"], *map(roman.witness, self.equivalents + _referred(self.lexemes[0]["origin"]))]
        parts = [part for word in words for at in range(1, word.count("-") + 1)
                 for part in ("".join(word.split("-")[:at]), "".join(word.split("-")[at:]))]
        return any(w.startswith("-") for w in words) \
            or any(_consonants(roman.witness(p), h) >= 0.85 for p in parts if p for h in heads if h)

    def _borrow_from_next(self) -> None:
        """"धरती-गगन; धरती-आकास … earth and heaven": words listed together share the last one's meaning, but
        in "आयसु; आयसु-अनुगामी following an order" it is that of the compound only."""
        for at in range(len(self.forms) - 2, -1, -1):
            form, following = self.forms[at], self.forms[at + 1]
            alike = form["lexeme"] == following["lexeme"] or not (form["relation"] == "variant" and form["meaning"]) \
                and ("-" in form["native"].strip("-")) == ("-" in following["native"].strip("-"))
            if form["empty"] and alike and self.inherited.get(form["segment"]) != []:
                form["senses"] = [{"groups": following["meaning"], "fresh": True, "langs": set(), "own": False,
                                   "numbered": True}]
                form["meaning"] = following["meaning"]

    def meaning(self, lexeme: int = 0) -> list[dict]:
        """The first definition printed for a word."""
        return next((f["meaning"] for f in self.lexemes[lexeme]["forms"] if _defines(f["meaning"])), [])

    # -- languages

    def languages_of(self, at: int) -> set[str]:
        form = self.forms[at]
        out = set(form["phrase_langs"]).union(*(s["langs"] for s in form["senses"])) if form["senses"] \
            else set(form["phrase_langs"])
        if not out and form["empty"] and at + 1 < len(self.forms):
            out = self.languages_of(at + 1)
        return out or {MIXED}


def _defines(meaning: list[dict]) -> bool:
    return any(p["gloss"] for group in meaning for p in group["pieces"])


def _begins_defined(form: dict) -> bool:
    first = form["senses"][0] if form["senses"] else {"own": False}
    return first["own"] or (_own(form) and form["segment"] > 0)


def _own(form: dict) -> bool:
    return any(s["own"] for s in form["senses"])


def _content(meaning: list[dict]) -> set[str]:
    words = {w for g in meaning for p in g["pieces"] for w in re.findall(r"[^\W\d]{2,}", p["gloss"].lower())}
    return words - set("the and or of to in on for with by be one name from as at is an its who often kind something "
                       "someone usually see like which that used (n) contextually".split())


def _referred(origin_: dict) -> list[str]:
    return [inner or word for word, _, inner in origin_.get("see", [])]


def _words(segment: dict) -> list[str]:
    found = _origin(segment["senses"])
    return found.get("words", []) + found.get("sanskrit", [])


def _origin(senses: list[dict]) -> dict:
    return origin.read([b for s in senses for b in s["brackets"]])


def _bundle(senses: list[dict], size: int) -> list[list[dict]]:
    """Split an entry headed "1-2" into its words: each bracket opens one, and so do further labels or
    numbers when the brackets are too few."""
    parts: list[list[dict]] = [[]]
    for sense in senses:
        if parts[-1] and sense["brackets"] and any(s["brackets"] or _printed(s) for s in parts[-1]):
            parts.append([])
        parts[-1].append(sense)
    while len(parts) < size:
        for at, part in enumerate(parts):
            cut = next((i for i in range(1, len(part)) if _printed(part[i]) and any(map(_printed, part[:i]))), None)
            if cut:
                parts[at:at + 1] = [part[:cut], part[cut:]]
                break
        else:
            break
    return parts


def _printed(sense: dict) -> bool:
    return any(p["gloss"] for p in sense["pieces"])


# ---------------------------------------------------------------- rows

COLUMNS = ["Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source", "Cognateset",
           "Etymology", "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags"]
AUDIT_COLUMNS = ["Entry", "Homonym", "Segment", "Kind", "Printed", "Romanised", "Reading_Basis", "Outcome",
                 "Relation", "Languages", "Entry_Keys", "Linked_To", "Bracket", "Citations", "Counts", "Note"]
BY_HAND = "definition from the bracket or a remark"
NEIGHBOURS = 60                                     # entries to look through for the same word
# the one place where the dictionary cites an entry number of Turner's Comparative Dictionary
CDIAL = re.compile(r"\bTurner (\d+)")


def locator(entry: str) -> str:
    page, column, _ = re.fullmatch(r"p(\d+):c(\d):e(\d+)", entry).groups()
    return f"{SOURCE}[PDF p. {int(page)}, col. {column}]"


def tag_text(tags: list[str], form: dict, entry: Entry) -> str:
    tags = [t for t in dict.fromkeys(tags) if t]
    parts = [p for p in form["native"].strip("-").split("-") if p]
    if entry.affix and form["segment"] <= 0:
        kind = "suffix" if form["native"].startswith("-") else "prefix" if form["native"].endswith("-") \
            else next(t for t in ("suffix", "prefix") if t in tags or t == "prefix")
        tags = [t for t in tags if t not in ("prefix", "suffix")] + [kind]
    elif is_reduplicated(form["native"]):
        tags.append("reduplicated")
    elif len(parts) > 1 and not set(parts) & AFFIXES and "compound" not in tags and not entry.affix:
        tags.append("compound")
    return " ".join(tags)


class Dictionary:
    def __init__(self, records: list[dict], readings: dict[tuple[str, str], str],
                 references: dict[tuple[str, str], tuple[str, str]], definitions: dict[tuple[str, str], str],
                 relations: dict[tuple[str, str], str], not_donors: dict[tuple[str, str], str]):
        self.reader = roman.Reader(readings)
        self.definitions = definitions                        # (entry, printed form) -> text, "=entry" or "-"
        self.unused_definitions = set(definitions)
        self.references = references                          # (entry, word referred to) -> (entry[:lN], yes/no/"")
        self.used_references: set[tuple[str, str]] = set()
        self.not_donors = not_donors                          # (entry, foreign word in its bracket) -> reason
        self.unused_donors = set(not_donors)
        by_hand: dict[str, dict[str, str]] = defaultdict(dict)
        for (entry, native), text in definitions.items():
            if text[0] not in "=-":
                by_hand[entry][native] = text
        records = [self._defined(record, by_hand[record["id"]]) if record["id"] in by_hand else record for record in records]
        for record in records:
            shared = _words(record["forms"][0])
            for segment in record["forms"]:
                if not is_phrase(segment):
                    words = _words(segment)
                    for native in alternatives(segment["head"]):
                        self.reader.learn(native, words + [w for w in shared if w not in words])
        decided: dict[str, dict[str, str]] = defaultdict(dict)
        for (entry, native), relation in relations.items():
            decided[entry][native] = relation
        self.entries = [Entry(record, self.reader, said=decided.get(record["id"])) for record in records]
        self.by_id = {entry.id: at for at, entry in enumerate(self.entries)}
        self.unused_relations = {(entry.id, native) for entry in self.entries for native in entry.said}
        self.notes: dict[tuple[int, int], list[str]] = defaultdict(list)
        self.anchors: dict[tuple[int, int, str], str] = {}
        self.rows: list[list[str]] = []
        self.audit: list[list[str]] = []
        self.links: Counter = Counter()
        self._refer()
        self._define()

    def _defined(self, record: dict, given: dict[str, str]) -> dict:
        """The record with the definitions that were taken by hand from a bracket, a remark or a sentence.
        Each stands for the first sense of its form."""
        forms = []
        for form in record["forms"]:
            native = "" if is_phrase(form) else next((n for n in alternatives(form["head"]) if n in given), "")
            if native:
                first, *rest = form["senses"] or [{"number": "", "brackets": [], "cites": [], "counts": []}]
                tags = [t for piece in first["pieces"] for t in piece["tags"]] if "pieces" in first else []
                form = form | {"senses": [first | {"pieces": [{"tags": tags, "gloss": given[native], "cont": False}]}, *rest]}
                self.unused_definitions.discard((record["id"], native))
            forms.append(form)
        return record | {"forms": forms}

    # -- cross-references

    def _refer(self) -> None:
        """Find the word that each "[see X]" names, and link to it when it is the same word."""
        self.by_head: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        self.by_sound: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        for at, entry in enumerate(self.entries):
            for form in entry.forms:
                place = (at, form["lexeme"], form["segment"])
                self.by_head[form["native"]].append(place)
                self.by_sound[_skeleton(form["roman"])].append(place)
        self.targets: dict[tuple[int, int], tuple[int, int]] = {}    # (entry, segment) -> (entry, lexeme)
        self.see: dict[tuple[int, int], tuple[int, int]] = {}        # (entry, lexeme) -> (entry, lexeme)
        self.within: dict[tuple[int, int], int] = {}                 # (entry, segment) -> segment of the entry
        group: dict[tuple[int, int], tuple[int, int]] = {}

        def root(x: tuple[int, int]) -> tuple[int, int]:
            while group.get(x, x) != x:
                x = group[x]
            return x

        for at, entry in enumerate(self.entries):
            for form in entry.forms:
                wanted = form["origin"].get("see") or ([] if _own(form) else form["origin"].get("also", []))
                if not wanted:
                    continue
                target, note = None, ""
                for word in wanted:
                    target, why = self._resolve(at, form, *word)
                    note = note or (f"see {word[2] or word[0]}: {why}" if why else "")
                    if target:
                        note = ""
                        break
                    if not why:
                        self.within[at, form["segment"]] = next(
                            f["segment"] for alike in (lambda f: f["native"] == (word[2] or word[0]), lambda f: True)
                            for f in entry.forms if f is not form and alike(f))
                here = (at, form["lexeme"])
                if target:
                    same = {"yes": True, "no": False}.get(self._listed(entry, word)[1], self._same_word(form, target))
                    if form["segment"] <= 0 or same or ("-" in form["native"] and "-" in self._head(target)["native"]):
                        self.targets[at, form["segment"]] = target
                    if entry.lexemes[form["lexeme"]]["forms"][0] is not form or form["origin"].get("see") is None:
                        pass                                  # a further form: linked to its own headword
                    elif not same:
                        note = f"see {word[2] or word[0]}: a different word, not linked"
                    elif root(here) == root(target):
                        note = f"see {word[2] or word[0]}: already covered by another link"
                    else:
                        group[root(here)] = root(target)
                        self.see[here] = target
                if note:
                    self.notes[at, form["segment"]].append(note)

    def _head(self, target: tuple[int, int]) -> dict:
        return self.entries[target[0]].lexemes[target[1]]["forms"][0]

    def _same_word(self, form: dict, target: tuple[int, int]) -> bool:
        """The book also refers to synonyms, so the two must look alike, and mean the same unless they
        look very much alike."""
        there = self.entries[target[0]].lexemes[target[1]]["forms"]
        score = max(_alike(form["roman"], f["roman"]) for f in there)
        if _own(form):
            meaning = _content(form["meaning"] or form["senses"][0]["groups"])
            return score >= (0.5 if meaning & _content(self.entries[target[0]].meaning(target[1])) else 0.8)
        return score >= 0.5

    def _listed(self, entry: Entry, word: list[str]) -> tuple[str, str]:
        """The decision taken by hand (references.tsv), if any: (entry, whether it is the same word)."""
        key = (entry.id, word[2] or word[0])
        if key in self.references:
            self.used_references.add(key)
            return self.references[key]
        return "auto", ""

    def _resolve(self, at: int, form: dict, word: str, number: str, inner: str) -> tuple[tuple[int, int] | None, str]:
        chosen, same = self._listed(self.entries[at], [word, number, inner])
        if not chosen and not same:
            return None, "settled by hand: no entry to link"
        if chosen and chosen != "auto":
            address, _, lexeme = chosen.partition(":l")
            return (self.by_id[address], int(lexeme or 1) - 1), ""
        here = (at, form["lexeme"])
        found = self.by_head.get(word, [])
        heads = [f for f in found if f[2] <= 0 and (not number or self._has_number(f, number))]
        if inner:
            owners = {f[0] for f in heads}
            inside = self.by_head.get(inner, [])
            pool = [f for f in inside if f[0] in owners] or inside \
                or [f for f in self.by_sound.get(_skeleton(roman.romanise(inner)), []) if f[0] in owners]
        else:
            pool = [f for f in heads if f[:2] != here] or ([] if number else found)
        if not pool and not number:
            pool = self.by_sound.get(_skeleton(roman.romanise(inner or word)), [])
        if any(f[:2] == here for f in pool + found) and not any(f[:2] != here for f in pool):
            return None, ""                                   # another form of the same entry
        targets = list(dict.fromkeys(f[:2] for f in pool if f[:2] != here))
        if len(targets) > 1:                                  # homonyms: the one with the same meaning
            own = _content(form["meaning"]) if _own(form) else set()
            shared = [len(own & _content(self.entries[t].meaning(x))) for t, x in targets]
            if max(shared) and shared.count(max(shared)) == 1:
                targets = [targets[shared.index(max(shared))]]
        if len(targets) == 1:
            return targets[0], ""
        return None, "no such headword" if not targets else "several entries have this headword"

    def _has_number(self, place: tuple[int, int, int], number: str) -> bool:
        first, _, last = self.entries[place[0]].homonym.partition("-")
        if last and self.entries[place[0]].bundle:
            return int(first) + place[1] == int(number)
        return bool(first) and int(first) <= int(number) <= int(last or first)

    # -- forms printed without a definition

    def _define(self) -> None:
        """Take the missing definition from the entry referred to; for a headword also from the entry before
        ("no meaning given: the meaning of the previous entry", says the book), a later form or a neighbour."""
        for _ in range(3):                                    # references to words that refer on
            for at, entry in enumerate(self.entries):
                found: dict[int, list[dict]] = {}
                for form in entry.forms:
                    segment = form["segment"]
                    meaning, source = [], ""
                    given = self.definitions.get((entry.id, form["native"]))
                    if given == "-":
                        self.unused_definitions.discard((entry.id, form["native"]))
                        if entry.inherited.get(segment) != []:
                            found[segment] = []
                            self.notes[at, segment].append("no definition printed")
                        continue
                    if given and given.startswith("="):
                        self.unused_definitions.discard((entry.id, form["native"]))
                        source, _, word = given.removeprefix("=").partition(":l")      # "=p0001:c1:e01:l2"
                        meaning = self.entries[self.by_id[source]].meaning(int(word or 1) - 1)
                    elif given:
                        self.notes[at, segment] = [*(n for n in self.notes[at, segment] if n != BY_HAND), BY_HAND]
                        continue
                    elif _begins_defined(form):
                        continue
                    elif (at, segment) in self.within:
                        named = next(f for f in entry.forms if f["segment"] == self.within[at, segment])
                        if _own(named):
                            meaning, source = named["meaning"], f"{named['native']} in the same entry"
                    elif (at, segment) in self.targets:
                        target, lexeme = self.targets[at, segment]
                        meaning, source = self.entries[target].meaning(lexeme), self.entries[target].id
                    elif segment == 0 and not entry.bundle:
                        meaning, source = self._neighbour(at, entry)
                    if _defines(meaning) and entry.inherited.get(segment) != meaning:
                        found[segment] = meaning
                        self.notes[at, segment] = [n for n in self.notes[at, segment] if "definition from" not in n]
                        self.notes[at, segment].append(f"definition from {source}")
                if found:
                    self.entries[at] = Entry(entry.record, self.reader, entry.inherited | found, entry.decided)

    def _neighbour(self, at: int, entry: Entry) -> tuple[list[dict], str]:
        words, head = set(entry.equivalents), entry.forms[0]["roman"]

        def alike(other: Entry) -> bool:
            if words and other.equivalents:
                return bool(words & set(other.equivalents))
            wanted = [roman.witness(w) for w in words] or [head]          # कहइ [कहना] is no form of कहँ
            return any(similarity(w, other.forms[0]["roman"]) >= 0.8 for w in wanted if w)

        before = self.entries[at - 1] if at else None
        if before and not entry.forms[0]["origin"].get("see") and alike(before) and before.meaning():
            return before.meaning(), before.id
        if 0 in entry.inherited:
            return [], ""
        if found := entry.meaning():
            return found, "a later form of the entry"
        near = [i for d in range(1, NEIGHBOURS) for i in (at - d, at + d) if 0 <= i < len(self.entries)]
        for i in near:
            other = self.entries[i]
            if words & set(other.equivalents) and not other.bundle and other.meaning() \
                    and similarity(head, other.forms[0]["roman"]) >= 0.5:
                return other.meaning(), f"{other.id} (same equivalent)"
        return [], ""

    # -- output

    def build(self) -> None:
        for at, entry in enumerate(self.entries):
            for index, form in enumerate(entry.forms):
                form["languages"] = [x for x in ORDER if x in entry.languages_of(index)]
                for lang in form["languages"]:
                    form.setdefault("keys", {})[lang] = f"{SOURCE}:{entry.id}{form['suffix']}:{lang.lower()}"
                    self.anchors.setdefault((at, form["lexeme"], lang), form["keys"][lang])
        donors: dict[tuple[str, str], list[str]] = {}
        for at, entry in enumerate(self.entries):
            for form in entry.forms:
                self._form_rows(at, entry, form, donors)
            for phrase in entry.phrases:
                self._audit(entry, phrase["segment"], "phrase", phrase["head"], "", "", "audit only", phrase["why"],
                            sorted(phrase["langs"]), [], "", f"under {phrase['after']}")
        self.rows += donors.values()
        self.rows = [[normalize("NFC", value) for value in row] for row in self.rows]
        self.audit = [[normalize("NFC", value) for value in row] for row in self.audit]

    def _form_rows(self, at: int, entry: Entry, form: dict, donors: dict) -> None:
        lexeme = entry.lexemes[form["lexeme"]]
        bracket = form["origin"].get("text", "")
        linked = []
        for lang in form["languages"]:
            key = form["keys"][lang]
            chosen = [s for s in form["senses"] if not s["langs"] or lang in s["langs"]]
            gloss, tags = compose(chosen)
            if not gloss:
                gloss, tags = compose([{"groups": form["meaning"], "fresh": True}])
            if not gloss:
                gloss, tags = compose(form["senses"])
            anchor = self.anchors[at, form["lexeme"], lang]
            variant = borrowed = parents = parameter = ""
            etymology = bracket
            if anchor != key:
                variant = anchor
            else:
                etymology = bracket or lexeme["origin"].get("text", "")
                source = _donor(lexeme["origin"])
                if source and (entry.id, source["form"]) in self.not_donors:
                    self.unused_donors.discard((entry.id, source["form"]))
                    note = f"not linked to {source['form']}: {self.not_donors[entry.id, source['form']]}"
                    if note not in self.notes[at, form["segment"]]:
                        self.notes[at, form["segment"]].append(note)
                    source = None
                if source:
                    borrowed = self._donor_key(source, entry, donors)
                    tags = [*tags, "loanword"]
                elif (at, form["lexeme"]) in self.see:
                    variant = self.anchors.get((*self.see[at, form["lexeme"]], lang), "")
                elif lexeme["parent"] is not None:
                    parents = self._parent(entry, entry.lexemes[lexeme["parent"]], form, lang)
                if form["segment"] <= 0 and (match := CDIAL.search(entry.record["note"])):
                    parameter = match.group(1)
            linked += [x for x in (variant, borrowed, parents) if x]
            self.links[form["relation"], bool(variant), bool(borrowed), bool(parents)] += 1
            self.rows.append([lang, parameter, form["roman"], gloss, form["native"], "", "", locator(entry.id), "",
                              etymology, key, variant, borrowed, parents, tag_text(tags, form, entry)])
        note = "; ".join(entry.segments[max(0, form["segment"])]["moved"] + self.notes.get((at, form["segment"]), []))
        self._audit(entry, max(0, form["segment"]), "headword" if form["segment"] <= 0 else "form", form["native"],
                    form["roman"], form["basis"], "installed", form["relation"], form["languages"],
                    list(form["keys"].values()), "|".join(dict.fromkeys(linked)), note)

    @staticmethod
    def _parent(entry: Entry, lexeme: dict, form: dict, lang: str) -> str:
        """The key of the headword, or of another form of it that the compound clearly has (मंगल in मंगल-कारी,
        under मंगर)."""
        parts = form["roman"].strip("-").split("-")
        there = [f for f in lexeme["forms"] if lang in f["languages"]]
        if not there or entry.affix:
            return there[0]["keys"][lang] if there else ""
        first = there[0]
        return max(there, key=lambda f: max(similarity(p, f["roman"]) for p in parts) + 0.1 * (f is first))["keys"][lang]

    def _donor_key(self, source: dict, entry: Entry, donors: dict) -> str:
        name = (source["language"], source["form"])
        if name not in donors:
            used = sum(row[10].startswith(f"{SOURCE}:{entry.id}:donor:") for row in donors.values())
            donors[name] = [name[0], "", name[1], source["gloss"], "", "", "", locator(entry.id), "",
                            "Donor form named by Callewaert", f"{SOURCE}:{entry.id}:donor:{used + 1}", "", "", "", ""]
        elif source["gloss"] and not donors[name][3]:
            donors[name][3] = source["gloss"]
        return donors[name][10]

    def _audit(self, entry, segment, kind, printed, text, basis, outcome, relation, langs, keys, linked, note):
        senses = entry.segments[segment]["senses"]
        self.audit.append([
            entry.id, entry.homonym, str(segment), kind, printed, text, basis, outcome, relation, " ".join(langs),
            "|".join(keys), linked, " | ".join(origin.visible(b) for s in senses for b in s["brackets"]),
            " ".join(c for s in senses for c in s["cites"]), "; ".join(c for s in senses for c in s["counts"]), note])


def _donor(brackets: dict) -> dict | None:
    """The immediate donor: Persian or Turkish if the bracket names one, else Arabic."""
    found = brackets.get("donors", [])
    return next((d for d in found if d["language"] != "Ar"), found[0] if found else None)
