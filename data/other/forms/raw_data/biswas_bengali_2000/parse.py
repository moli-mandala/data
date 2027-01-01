"""One article cut into its words, their word classes, meanings, references, inflected forms and examples.

An article looks like this in DSAL's text (``~`` stands for the headword, ``☐`` for the box between word classes)::

    <hw>অংশ</hw> <b>aṃśa</b></hw> <i>n</i>. a portion or part; … (<d>দেশের উত্তর অংশ</d> = the northern region of the
    country). <d><b>~হারী</b></d> <i>a</i>. sharing. <i>n</i>. a sharer. <i>fem</i>. <d><b>~হারিণী ।</b></d>

``read_article`` gives an ``Article`` with one ``Item`` for the headword and one for each word or phrase inside the
article. An item has a ``Section`` for each word class. Which part a Bengali word plays is told by the type (words with
an article text of their own are bold), by the label or the words in front of it, and by what comes after it.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

BENGALI = "\u0980-\u09ff"
DANDA = "।"


# ---------------------------------------------------------------- what an article is made of

@dataclass
class Form:
    text: str
    homonym: str = ""                                          # the raised number
    label: str = ""                                            # "rare" in "(rare) X"


@dataclass
class Part:
    kind: str                                                  # text, example, inline, reference, inflected
    text: str                                                  # English text, or the Bengali words
    label: str = ""                                            # the relation, or the label of the inflected form; "+" = as before


@dataclass
class Reference:
    relation: str                                              # "var. of", "same as", "see" …
    forms: list[Form]
    word_class: str = ""                                       # the word class in brackets after it: "same as X (n.)"


@dataclass
class Section:
    word_class: str = ""
    before: str = ""                                           # what stands before the word class: "(poet.) n."
    parts: list[Part] = field(default_factory=list)
    references: list[Reference] = field(default_factory=list)
    inflected: list[tuple[str, list[Form]]] = field(default_factory=list)       # (label, forms)

    def text(self) -> str:
        return "".join(part.text for part in self.parts if part.kind == "text")


@dataclass
class Item:
    forms: list[Form]
    sections: list[Section] = field(default_factory=list)
    inflects: bool = False                                     # "fem. X the hen": the word is a form of the one before it


@dataclass(eq=False)
class Article:
    page: int
    number: int
    items: list[Item]
    pronounced: str = ""                                       # "(pronun.: X)"
    stem: str = ""                                             # "(-X)", the form in compounds


# ---------------------------------------------------------------- tokens

@dataclass
class Token:
    kind: str                                                  # text, label, italic, bengali, danda, box; "end" after the last
    text: str = ""
    bold: bool = False


LABELS = set("fut n a v adv int sfx pro prep pfx con conj fem masc mas pl sing compar super neut accus dat nom poss comp imp imperat "
             "imper imperf inf infi pr pt p per 1st 2nd 3rd pron refl relat rel aux sl for pop rej alt var post adj maya voc t i "
             "interro High inc exclam ind pos part def art sc hon in".split())
CLASS = r"(?:n|a|v|adv|int|sfx|pfx|pro|pron|prep|con|conj)"
UNSET_LABEL = re.compile(rf"^\s*({CLASS}\.(?:\s*(?:&|,)\s*{CLASS}\.)*(?:\s*(?:fem|masc|pl)\.)?)\s*(?=[A-Za-z(])")
LEADING_LABEL = re.compile(rf"^({CLASS}\.(?:\s*&\s*{CLASS}\.)*)\s*(.+)$")


def is_label(text: str) -> bool:
    names = [name.strip(" .") for name in re.split(r"\s*&\s*|\.\s*|,\s*|\s+", text.strip().strip(".")) if name.strip(" .")]
    return bool(names) and all(name in LABELS for name in names)


def split_bengali(text: str, begins: bool = False) -> list[Token]:
    """DSAL's tag for Bengali letters sometimes holds the brackets and stops around them too."""
    out: list[Token] = []
    piece, depth = "", 0
    if begins and (found := re.match(rf"\([^()]*\)\s+(?=[{BENGALI}])", text)):      # a phrase that begins "(কারও) ভিটায়"
        piece, text = found[0], text[found.end():]

    def flush() -> None:
        nonlocal piece
        if piece.strip():
            out.append(Token("bengali", piece.strip()))
        elif piece:
            out.append(Token("text", piece))
        piece = ""

    for i, sign in enumerate(text):
        if sign == DANDA:
            flush()
            out.append(Token("danda", sign))
        elif sign == "(" and (not piece.strip() or text.count("(") != text.count(")") and ")" not in text[i:]):
            flush()
            out.append(Token("text", " ("))
            depth += 1
        elif sign == ")" and (depth or "(" not in piece):
            flush()
            out.append(Token("text", sign))
            depth = max(0, depth - 1)
        elif sign in ".;," and out and out[-1].kind == "text" and not piece.strip():
            piece = ""
            out.append(Token("text", sign + " "))
        else:
            piece += sign
    flush()
    return out


def tokenize(body: str) -> list[Token]:
    out: list[Token] = []

    def add_text(text: str) -> None:
        if out and out[-1].kind == "text":
            out[-1].text += text
        else:
            out.append(Token("text", text))

    for match in re.finditer(r"<i>(.*?)</i>|<d>(.*?)</d>|☐|[^<☐]+|<", body):
        italic, bengali = match.groups()
        if italic is not None:
            out.append(Token("label" if is_label(italic) else "italic", italic.strip()))
        elif bengali is not None:
            text = re.sub(r"</?b>", "", re.sub(r"<sup>\s*(.*?)\s*</sup>", r"^\1^", bengali))
            begins = "<b>" in bengali and out and out[-1].kind == "text" and out[-1].text.rstrip().endswith(".")
            for token in split_bengali(text, begins):
                if token.kind == "text":
                    add_text(token.text)
                else:
                    token.bold = token.kind == "bengali" and "<b>" in bengali
                    out.append(token)
        elif match[0] == "☐":
            out.append(Token("box"))
        else:
            add_text(match[0])
    return out


def ends_sentence(tokens: list[Token]) -> bool:
    return not tokens or tokens[-1].kind in ("bengali", "danda", "box") or tokens[-1].kind == "text" and bool(
        re.search(r"[.;।]\s*$", tokens[-1].text))


def polish(tokens: list[Token]) -> list[Token]:
    """Repair the types: a word class is not always set in italics, and italics sometimes run on into the meaning."""
    joined: list[Token] = []
    for i, token in enumerate(tokens):
        if token.kind == "text" and not token.text.strip() and (i == 0 or tokens[i - 1].kind in ("bengali", "danda", "box")):
            continue
        if token.kind == "bengali" and joined and joined[-1].kind == "bengali" and (token.bold or joined[-1].bold):
            joined[-1] = Token("bengali", f"{joined[-1].text} {token.text}", True)              # two tags of one phrase
        else:
            joined.append(token)

    out: list[Token] = []
    for i, token in enumerate(joined):
        text, last = token.text, out[-1] if out else None
        if token.kind == "text" and (last is None or last.kind in ("bengali", "danda", "box")):
            found = UNSET_LABEL.match(text)
            if found and is_label(found[1]) and (last is None or last.kind != "bengali" or last.bold):
                out += [Token("label", found[1].rstrip(".")), Token("text", ". " + text[found.end():])]
                continue
        if token.kind == "italic" and ends_sentence(out):
            found = LEADING_LABEL.match(text)
            if found and is_label(found[1]):
                rest = found[2].strip()
                if re.fullmatch(r"(?:fig|poet|coll|dial|obs|vul|sl|pop)", rest.strip(".")):
                    rest = f"({rest.strip('.')}.) "
                out += [Token("label", found[1].rstrip(".")), Token("text", f". {rest} ")]
                continue
        if token.kind == "text" and last and last.kind == "text":
            last.text += text[1:] if text.startswith(".") and last.text.endswith(".) ") else text
            continue
        if token.kind == "label" and len(out) > 1 and last.kind == "text" and out[-2].kind == "label":
            before = out[-2]
            after = joined[i + 1].text if joined[i + 1:] and joined[i + 1].kind == "text" else ""
            if (re.fullmatch(r"(?:fem|masc|mas)\.?", text) and re.fullmatch(r"\.\s*", last.text)
                    and re.fullmatch(rf"{CLASS}(?:\. & {CLASS})*", before.text)
                    and re.match(r"\.?\s*(?!(?:of|or|and)\b)[A-Za-z(]", after)):                 # "n. fem." in two pieces
                out.pop()
                before.text += ". " + text.rstrip(".")
                continue
            if re.fullmatch(r"\.?\s*(?:&|,|and)\s*", last.text):                               # "a. & n."
                out.pop()
                before.text = before.text.rstrip(".") + (", " if "," in last.text else ". & ") + text
                continue
        out.append(Token(token.kind, text, token.bold))
    return out


# ---------------------------------------------------------------- references

RELATION_LABEL = "|".join("""
    var variation variant variants (?:1st|2nd|3rd)\\sper\\.(?:\\s\\([a-z.&\\s]+\\))? spell spelling spellings speil form forms from
    corrup corrups currup corruption corruptions contr abbr dim fem masc pl correl correlative compar super pt imp alt voc poss
    imperf neg pr\\.\\spt
""".split())
BEFORE_RELATION = "|".join("""
    the an? and & or but ori poss nom accus obj pl sing fem masc imp imper imperat imperf inf infi pr pt fut t per pers 1st 2nd 3rd collec
    collect older old now rarely used rare more proper less rather harsher falsely pseudo-elegant illogical pedantic correct
    affectionate emphatic elegant milder lighter sweeter stronger respectful honorific obsolete obsoelete rejected Vedic coll poet
    poetic dial obs arch pop inc rej ref for vul lit erron affec alt loos a n v adv int pro con prep sfx obsolete
    \\([a-z.,&\\s]*\\) [,.]
""".split())
REFERENCE = re.compile(
    rf"(?<![A-Za-z])(?P<relation>(?:(?:{BEFORE_RELATION})[ .,]*)*(?:{RELATION_LABEL})\.? *(?:of|or|for)\.?|p\. of the verb-root"
    r"|(?:almost |\([a-z., &]+\) *)?[Ss]ame as|(?:also )?[Ss]ee(?: also)?(?: under)?(?: the older form)?\.?|cp\.|also)\s*$", re.I)


def reference(text: str) -> re.Match | None:
    """The words of reference at the end of a text: "fem. of", "same as", "see"."""
    found = REFERENCE.search(text)
    if found and re.match(r"see\b", found["relation"].strip(" .,"), re.I) and re.search(r"\bto\s*$", text[:found.start("relation")]):
        return None                                            # "… to see."
    return found


# ---------------------------------------------------------------- forms

SAYINGS = {unicodedata.normalize("NFC", text) for text in (    # with a comma of their own
    "ঘুঘু দেখেছ, ফাঁদ দেখনি", "ডুবে ডুবে জল খায়, শিবের বাবাও টের পায় না", "যেমন দেবা, তেমনি দেবী",
    "যত ছিল নাড়াবুনে, হল সব কেত্তুনে", "বাপকা বেটা সেপাইকা ঘোড়া, কুছ নেহী তো থোড়া থোড়া", "আয়, খেলি")}


def read_forms(text: str, label: str = "") -> list[Form]:
    """``X¹, (rare) Y`` → the forms with their homonym numbers and labels"""
    text = re.sub(r"\s*\.{3,}\s*", " … ", text)                                        # "either … or"
    text = re.sub(r"\s*\^\s*([0-9](?:\s*,\s*[0-9])+)\s*\^", lambda m: f"^{'+'.join(re.findall('[0-9]', m[1]))}^", text)      # X¹,² = both homonyms
    if text.strip(" .'‘’") in SAYINGS:
        return [Form(text.strip(" .'‘’"), "", label)]
    text = re.sub(r"(?<=\S)\s+(?=~)", lambda m: ", " if re.search(r"(?:^|[\s,;])~[^\s,;]+$", text[:m.start()]) else m[0], text)      # a lost comma
    out = []
    for piece in re.split(r"\s*[,;]\s*", text):
        piece = piece.strip(" .।")
        if not piece:
            continue
        if found := re.fullmatch(r"(~[^\s()]+)\s*\([^()]*\)", piece):                      # "~মেধ (যজ্ঞ)"
            piece = found[1]
        own = label
        if found := re.match(r"\(([a-z., &]+)\)\s*(.+)$", piece):
            own, piece = found.groups()
        if found := re.match(r"^(.*?)\s*\^([^^]*)\^$", piece):
            out += [Form(found[1].strip(), number.strip(), own) for number in found[2].split("+")]
        else:
            out.append(Form(piece, "", own))
    return out


def read_headword(headword: str) -> list[Form]:
    return read_forms(re.sub(r"<sup>\s*(.*?)\s*</sup>", r"^\1^", headword))


def consonants(word: str) -> str:
    """The letters of a word without vowel signs and marks."""
    word = unicodedata.normalize("NFC", re.sub(r"[-\s’'‘()]", "", word))
    return re.sub("[\u09be-\u09cc\u09d7\u0981\u09cd]", "", word)


def beginnings(forms: list[Form]) -> set[str]:
    return {consonants(form.text)[:2] for form in forms}


# ---------------------------------------------------------------- which part a Bengali word plays

_GENDER = (r"(?:n\. ?|a\. ?|a\. & n\. ?|pro\. ?|v\. ?|sfx\. ?|also\. ?|& )*(?:fem|masc|mas|pl|sing|neut|compar|super|imperf|imper|"
           r"imperat|imp|inf|accus|dat|poss|nom)(?:\. ?(?:a|n|pl))?")
_PERSON = r"(?:pr|pt|fut|imp|per|1st|2nd|3rd|t|p|sing|pl|[. &,]|or)+"
INFLECTION = re.compile(rf"(?:{_GENDER}|(?=.*per){_PERSON})$")                            # "n. fem", "pr. & 3rd per"
_REGISTER = r"(?:coll|pop|poet|obs|dial|rej|arch|loos|inc|rare|vul)"
OTHER_LABEL = re.compile(                                                             # "coll. corrup.", "obs.", "pt. 1st per."
    rf"(?:^\s*|[.;।)]\s*)((?:{_REGISTER}\.\s*(?:&|and|,|or|but)?\s*)*(?:(?:corrup|var|alt\. spell|spell|form)\.?|{_REGISTER}\.)"
    r"|(?:pr\. |pt\. |fut\. )?(?:1st|2nd|3rd)\.? per\.)\s*$")
SENTENCE_END = re.compile(r"(?:^|[.;:!?)’'\"”])\s*$")
AFTER_SENTENCE = re.compile(r"(?:[A-Za-z)]{3}|\betc|\bit|^\s*\)?\s*)[.!?]\s*$")
PRONOUNCED = re.compile(r"^\s*\((?:pronoun|pronun|pron)\s*\.?\s*:?\s*(?:<d>)(?:<b>)?(.*?)(?:</b>)?</d>\s*\)?")
STEM = re.compile(r"^\s*\((?:<d>)(-[^<]*)</d>\)")
# words before a Bengali word that is part of the English text: "the sound of X", "beginning with X"
FUNCTION_WORDS = set("vowel-sound of the a an with by to than like as from on in for and or called upholds practising letter letters vowel "
                     "sound practise used into at between who which that is are namely including etc her his its one another case repeated "
                     "repeatedly beginning adding containing against under over upon versed form person".split())
NOT_A_MEANING = re.compile(r"\s*\(?(?:or|and|etc|sound|sounds|sect|which|who|that|is|are|respectively|alternatingly|in|to|the|system|season|"
                           r"noise|festival|symbol|affixed|person)\b")


def drop_label(section: Section) -> None:
    """Take the label of the next word off the end of a section."""
    if not section.parts or section.parts[-1].kind != "text":
        return
    text = re.sub(r"\{[^{}]*\}\s*[.;,]?\s*(?:\([^()]*\)[.,]?)?\s*$", "", section.parts[-1].text)
    text = OTHER_LABEL.sub(lambda m: m[0][:m[0].index(m[1])], text)
    if len(section.parts) > 1 and section.parts[-2].kind == "inflected" and re.fullmatch(r"[\s,;.।]*\([^()]*\)[\s,.]*", text):
        text = " "
    section.parts[-1] = Part("text", text)


def is_phrase(text: str, heads: list[Form], before: str, after: Token) -> bool:
    """Whether Bengali words in plain type are a phrase with a translation of its own."""
    several, sentence = bool(re.search(r"\s", text.strip())), bool(AFTER_SENTENCE.search(before))
    related = beginnings(heads)
    akin = any(consonants(word)[:2] in related for word in re.split(r"[\s,]+", text) if word)
    if after.kind != "text":
        return False
    if several and sentence and akin and re.match(r"\s*(?:\([^()]*\) *)?(?:to|the|in) [a-z]", after.text):
        return True
    if not re.match(r"\s*(?:\([^()]*\)\s*)?\(?[A-Za-z'’]", after.text) or NOT_A_MEANING.match(after.text):
        return False
    if sentence and not re.search(r"\b(?:esp|usu|also|used|or|cp|fig|lit|spell|var|corrup|see|same)\.\s*$", before):
        return True
    return several and akin


class Reader:
    """Reads the tokens of one article from left to right.

    ``since`` is the text since the last Bengali word, with the labels in it between braces. ``last`` says what that
    word was: head, alt (another spelling of the head), sub (a word with a text of its own), ref, infl, example, inline;
    or what has come since: label, inner label, italic, box. ``fresh`` is true while an item has nothing but forms.
    """

    def __init__(self, page: int, number: int, headword: str, body: str):
        self.article = Article(page, number, [Item(read_headword(headword))])
        if found := PRONOUNCED.match(body):
            self.article.pronounced, body = found[1].strip(), body[found.end():]
        if found := STEM.match(body):
            self.article.stem, body = found[1].strip(), body[found.end():]
        self.tokens = polish(tokenize(body))
        self.item = self.article.items[0]
        self.new_section()
        self.brackets, self.since, self.last, self.fresh = 0, "", "head", True

    # ------------------------------------------------------------ building

    def new_section(self, word_class: str = "") -> None:
        self.section = Section(word_class)
        self.item.sections.append(self.section)

    def new_item(self, text: str, word_class: str = "", fresh: bool = True) -> None:
        self.item = Item(read_forms(text))
        self.article.items.append(self.item)
        self.new_section(word_class)
        self.brackets, self.since, self.last, self.fresh = 0, "", "sub", fresh

    def add_text(self, text: str) -> None:
        parts = self.section.parts
        if parts and parts[-1].kind == "text":
            parts[-1] = Part("text", parts[-1].text + text)
        else:
            parts.append(Part("text", text))

    def drop_text(self) -> None:
        self.section.parts = [part for part in self.section.parts if part.kind != "text"]

    # ------------------------------------------------------------ reading

    def read(self) -> Article:
        i, tokens = 0, self.tokens
        while i < len(tokens):
            token = tokens[i]
            following = [*tokens[i + 1:i + 3], Token("end"), Token("end")]
            after = following[0]
            if after.kind == "text" and not after.text.strip() and i + 2 < len(tokens):
                after = following[1]
            i += 1
            if token.kind == "bengali" and not re.search(f"[{BENGALI}]", token.text):          # a dash
                continue
            if token.kind == "text":
                if self.last == "ref" and not self.since.strip():
                    if re.fullmatch(r"\s*\(", token.text) and after.kind == "label" and following[1].kind == "text" and (
                            closing := re.match(r"\.?\s*\)", following[1].text)):            # "same as X (n.)"
                        self.section.references[-1].word_class = after.text
                        following[1].text = following[1].text[closing.end():]
                        i += 1
                        continue
                    if found := re.match(r"\s*\((n|a|v|adv)\.\)", token.text):
                        self.section.references[-1].word_class = found[1]
                        token.text = token.text[found.end():]
                for sign in token.text:
                    self.brackets = max(0, self.brackets + (sign == "(") - (sign == ")"))
                self.since += token.text
                self.add_text(token.text)
                if re.search(r"[A-Za-z]{2}", re.sub(r"\([^)]*\)|\b(?:or|and)\b", "", token.text)):
                    self.fresh = False
            elif token.kind == "box":
                section = self.section
                if section.word_class and not section.references and not section.inflected and all(
                        part.kind == "text" and not part.text.strip(" .") for part in section.parts):
                    continue
                self.new_section()
                self.since, self.brackets, self.last, self.fresh = "", 0, "box", False
            elif token.kind == "danda":
                self.add_text(f" {DANDA} ")
                self.since, self.brackets = ".", 0
            elif token.kind == "label":
                self.read_label(token.text, after, following[1])
                self.fresh &= self.brackets > 0
            elif token.kind == "italic":
                self.add_text(f"_{token.text}_")
                self.since += "_"
                self.last, self.fresh = "italic", False
            else:
                self.read_bengali(token, after)
        self.give_meanings_to_inflected_forms()
        self.move_remarks_to_inflected_forms()
        for item in self.article.items:                        # sections with nothing in them
            item.sections = [s for s in item.sections if s.references or s.inflected or s.before.strip() or any(
                part.kind != "text" or re.search(r"\w", part.text) for part in s.parts)] or item.sections[:1]
        return self.article

    def read_label(self, label: str, after: Token, next_but_one: Token) -> None:
        section, outside = self.section, self.brackets == 0
        only_gender = re.fullmatch(r"\s*(?:fem|masc|mas|n\. fem|pl)\s*", label)
        nothing_yet = not re.search(r"[A-Za-z]{3}", re.sub(r"\([^)]*\)", "", section.text()))
        in_reference = (
            after.kind == "text" and next_but_one.kind == "bengali"
            and re.fullmatch(r"\.?\s*(?:of the verb-root\s*|(?:forms? )?of\s*(?:the\s*)?\(?)", after.text)
            and re.search(r"^p$|\b(?:fem|masc|mas|neut|pl|sing|compar|super|imp|imper|imperat|imperf|pr|pt|voc|rej|alt|var|pop|inc|obs)\b", label))
        if in_reference:                                       # "a. fem. of X"
            self.add_text(f"{{{label}}}")
            self.since += f"{{{label}}}"
            self.last = "inner label"
        elif outside and not section.word_class and nothing_yet and not section.references and not only_gender:
            section.word_class = label
            section.before += section.text()
            self.drop_text()
            self.since, self.last = "", "label"
            if after.kind == "text":
                after.text = after.text.removeprefix(".")
        elif (outside and not section.word_class and not section.references and only_gender and label == label.strip()
              and after.kind == "text" and re.match(r"\.?\s*(?!(?:forms? )?of\b)[A-Za-z(]", after.text)):
            section.word_class = label
            self.since, self.last = "", "label"
            after.text = after.text.removeprefix(".")
        elif (outside and (section.word_class or section.references)
              and (re.search(r"[.;।]\s*$", self.since) or self.last == "ref" and not self.since.strip())
              and re.fullmatch(rf"{CLASS}(?:\. & {CLASS})*(?:\. (?:fem|masc|pl))?", label)
              and after.kind == "text" and re.match(r"\.\s*[A-Za-z(]", after.text)):               # a word class without a box
            self.new_section(label)
            after.text = after.text[1:]
            self.since, self.last = "", "label"
        else:
            self.add_text(f"{{{label}}}")
            self.since += f"{{{label}}}"
            if outside or self.last not in ("head", "alt", "sub"):
                self.last = "inner label"

    def read_bengali(self, token: Token, after: Token) -> None:
        text, bold, section, heads = token.text, token.bold, self.section, self.article.items[0].forms
        clean = re.sub(r"\{([^{}]*)\}", r"\1", self.since)
        relation = reference(clean)
        label = re.search(r"\{([^{}]*)\}\s*\.?\s*$", self.since)                             # "fem. X"
        bracketed = re.search(r"\{([^{}]*)\}\s*[.;]?\s*\(([^()]*)\)[.\s]*$", self.since)       # "fem. (rare) X"
        inflects = bool(label and INFLECTION.match(label[1].strip()))
        next_text = after.text if after.kind == "text" else ""
        closed = after.kind in ("danda", "end", "box")
        if (self.brackets and bold and re.search(r"[.।;)]\s*$", clean) and not relation
                and (after.kind == "label" or text.startswith("~") and re.match(r"\s*[a-z(]", next_text))):
            self.brackets = 0                                                                # a bracket that was not closed
        only_labels = not section.word_class and not section.references and not section.inflected and not re.search(
            r"[A-Za-z]{2}", OTHER_LABEL.sub("", re.sub(r"\{[^{}]*\}", "", section.text())))
        no_meaning = closed or bool(re.match(r"\s*(?:[.,;]|\((?:in|a\b))", next_text))             # nothing follows that could be one
        other = OTHER_LABEL.search(clean) if bold or after.kind == "danda" else None
        referring = re.match(r"\s*(?:\([a-z., &]+\)\s*)?(?:[Ss]ame as|see|(?:[a-z.&, ]+ )?(?:var|variants?|spell|spellings|corrup|form|forms|"
                             r"corruptions|contr|fem)\.? of)\s*$", next_text)                      # "X same as Y"
        between_heads = re.fullmatch(r"\s*,?\s*\([^()]*\)\s*,?\s*", clean)

        def is_head_like() -> bool:
            return consonants(text)[:2] in beginnings(heads)

        if self.brackets:
            inner = clean[clean.rfind("(") + 1:]
            if relation and re.fullmatch(r"\s*" + REFERENCE.pattern, inner, re.I):
                role = "bracketed ref"
            elif self.last == "bracketed ref" and re.fullmatch(r"\s*(?:and|&|,|or)\s*", clean):
                role = "ref+"
            else:
                role = "example"
        elif relation:
            role = "ref"
        elif self.last == "ref" and re.fullmatch(r"\s*(?:,\s*(?:and|&|or)?|and|&|or|amd|aud)\s*", clean):
            role = "ref+"
        elif only_labels and no_meaning and not between_heads and (
                other or inflects and not section.before and self.fresh and self.last in ("head", "sub", "alt")):
            role = "label as ref"                                                            # "X fem. Y" for "fem. of"
        elif inflects and re.match(r"\s*(?!(?:or|and|but|etc)\b)[a-z]", next_text) and not REFERENCE.match(next_text.strip()[:12]):
            drop_label(section)                                                              # "fem. X the hen"
            self.new_item(text, label[1].strip(), fresh=False)
            self.item.inflects = True
            return
        elif inflects:
            role = "infl"
        elif referring and self.last == "infl" and re.search(r"\.\s*$", clean) and "(" not in clean:
            role = "sub"
        elif bracketed and INFLECTION.match(bracketed[1].strip()):
            role = "infl"
        elif self.fresh and self.last in ("head", "alt", "sub") and re.fullmatch(
                r"\s*,?\s*(?:\((?P<l>[^()]*)\))?\s*[,.]?\s*(?:or)?\s*", clean):
            role = "alt"
        elif self.last == "infl" and re.fullmatch(r"\s*,\s*(?:\([^()]*\))?\s*", clean):
            role = "infl+"
        elif self.last == "infl" and no_meaning and re.fullmatch(r"[\s.]*(?:\([^()]*\))?[\s.]*", clean):
            role = "infl+"
        elif other and no_meaning:
            role, label = "infl", None
        elif re.search(r"\bopp\.\s*(?:of\s*)?$", clean):
            role = "opposite"
        elif bold and re.search(r",\s*$", clean) and (after.kind == "label" or REFERENCE.match(next_text.strip()[:12])):
            role = "sub"
        elif text.startswith("~") and re.search(r"[A-Za-z][’']?s?,?\s*$", clean) and after.kind in ("danda", "end"):
            role = "inline"
        elif referring and (self.last != "infl" or re.search(r"\.\s*$", clean)):
            role = "sub"
        elif text.startswith("~") or SENTENCE_END.search(clean) and (bold or after.kind == "label"):
            role = "sub"
        elif bold and self.last in ("sub", "alt") and re.fullmatch(r"\s*(?:,|or|and|&)\s*", clean):
            role = "alt"
        elif self.last == "infl" and re.fullmatch(r"\s*,?\s*(?:\([^()]*\))?\s*,?\s*(?:or|and|&)?\s*", clean):
            role = "infl+"
        elif after.kind == "label" and re.fullmatch(rf"{CLASS}(?:\. & {CLASS})*", after.text) and (bold or is_head_like()):
            role = "sub"                                                                     # the stop before the word is lost
        elif is_phrase(text, heads, clean, after):
            role = "sub"
        elif after.kind in ("danda", "end") or re.match(r"\s*[.;,)]", next_text):               # an example that lost its brackets
            word = re.search(r"([A-Za-z'’-]+)\)?\s*$", clean)
            first = beginnings(heads)
            akin = (word and (word[1][0].isupper() or " " in text.strip())
                    or any(consonants(piece)[:2] in first for piece in [text, *re.split(r"[\s,;-]+", text)])
                    or any(len(start) > 1 and start in consonants(text) for start in first))
            role = "example" if word and word[1].lower() not in FUNCTION_WORDS and akin else "inline"
        else:
            role = "inline"
        self.place(role, text, after, clean, relation, label, bracketed, other)
        self.since = ""

    def place(self, role: str, text: str, after: Token, clean: str, relation: re.Match | None, label: re.Match | None,
              bracketed: re.Match | None, other: re.Match | None) -> None:
        """Put a Bengali word where its role says."""
        section = self.section
        remark = re.search(r"\(([^()]*)\)", clean)
        if role in ("ref", "bracketed ref", "label as ref", "opposite"):
            if role == "opposite":
                name = "opp."
            elif role == "label as ref":
                name = (other[1].strip() if other else label[1].strip() + ".") + " of"
                self.drop_text()
            else:
                name = relation["relation"].strip()
            section.references.append(Reference(name, read_forms(text)))
            section.parts.append(Part("reference", text, name))
            self.last = "bracketed ref" if role == "bracketed ref" else "ref"
        elif role == "ref+":
            section.references[-1].forms += read_forms(text)
            section.parts.append(Part("reference", text, "+"))
        elif role == "infl":
            drop_label(section)
            if label:
                name, own = label[1].strip(), ""
            elif bracketed and not other:
                name, own = bracketed[1].strip(), bracketed[2]
            else:
                name, own = other[1].strip(), ""
            section.inflected.append((name, read_forms(text, own)))
            section.parts.append(Part("inflected", text, name))
            self.last = "infl"
        elif role == "infl+":
            drop_label(section)
            section.inflected[-1][1].extend(read_forms(text, remark[1] if remark else ""))
            section.parts.append(Part("inflected", text, "+"))
            self.last = "infl"
        elif role == "alt":
            self.item.forms += read_forms(text, remark[1] if remark else "")
            self.drop_text()
            self.last = "alt"
        elif role == "sub":
            leading = re.search(r"((?:\{(?:fem|n|a|v|adv)\}\s*\.?\s*)+)$", self.since)               # "of long standing. n. X eternity"
            word_class = ""
            if leading:
                if section.parts and section.parts[-1].kind == "text" and section.parts[-1].text.endswith(leading[1]):
                    section.parts[-1] = Part("text", section.parts[-1].text.removesuffix(leading[1]))
                if after.kind != "label":
                    word_class = ". ".join(sorted(re.findall(r"[a-z]+", leading[1]), reverse=True))
            self.new_item(text, word_class)
        else:
            section.parts.append(Part(role, text))
            self.last = role

    # ------------------------------------------------------------ after the last token

    def give_meanings_to_inflected_forms(self) -> None:
        """"fem. X, (rare) Y a washerwoman": the meaning after the inflected forms is theirs, so they become an item."""
        out = []
        for item in self.article.items:
            out.append(item)
            found = []
            for section in item.sections:
                while (new := self.own_meaning(section)) is not None:
                    found.append(new)
            out += found
        self.article.items = out

    @staticmethod
    def own_meaning(section: Section) -> Item | None:
        parts = section.parts
        start = next((i for i, part in enumerate(parts) if part.kind == "inflected" and part.label != "+"), None)
        if start is None:
            return None

        def continues(i: int) -> bool:                         # "X, (rare) Y"
            return i < len(parts) and parts[i].kind == "inflected" and parts[i].label == "+"

        end = start + 1
        while continues(end) or end < len(parts) and parts[end].kind == "text" and continues(end + 1) and not re.sub(
                r"\([^()]*\)|[\s,.;।]|\b(?:or|and)\b", "", parts[end].text):
            end += 1
        rest = parts[end:]
        if not rest or rest[0].kind != "text" or not re.match(
                r"\s*(?:\{(?:n|a|adv|v)\}\s*\.?\s*)?(?:\{fem\}\.?\s*)?(?:\([^()]*\)\s*)?(?:an? )?[A-Za-z]{2,}", rest[0].text):
            return None
        length = next((i for i, part in enumerate(rest) if part.kind == "inflected" and part.label != "+"), len(rest))
        mine, later = rest[:length], rest[length:]
        label, forms = section.inflected.pop(next(i for i, (name, _) in enumerate(section.inflected) if name == parts[start].label))
        if found := re.match(r"\s*\{(n|a|adv|v)\}\s*\.?", mine[0].text):
            label = f"{found[1]}. {label}"
            mine[0] = Part("text", mine[0].text[found.end():])
        mine[0] = Part("text", re.sub(r"^\s*\{fem\}\.?", "", mine[0].text))
        named = sum(part.kind == "reference" and part.label != "+" for part in mine)
        references = section.references[len(section.references) - named:]
        section.references = section.references[:len(section.references) - named]
        section.parts = parts[:start] + later
        if section.parts and section.parts[-1].kind == "text":
            section.parts[-1] = Part("text", re.sub(r"\{[^{}]*\}[\s.]*$", "", section.parts[-1].text))
        return Item(forms, [Section(label, "", mine, references)], inflects=True)

    def move_remarks_to_inflected_forms(self) -> None:
        """"fem. X (not in the musical sense)" """
        for section in (section for item in self.article.items for section in item.sections):
            for i, part in enumerate(section.parts[:-1]):
                following = section.parts[i + 1]
                if part.kind != "inflected" or following.kind != "text" or not section.inflected:
                    continue
                remark = re.fullmatch(r"\s*\(([^()]*[a-z]{4}[^()]*)\)[\s.]*", following.text)
                form = next((form for _, forms in section.inflected for form in forms
                             if form.text and part.text.strip(" .").endswith(form.text)), None)
                if remark and form and not form.label:
                    form.label = remark[1]
                    section.parts[i + 1] = Part("text", ". ")


def read_article(page: int, number: int, headword: str, body: str) -> Article:
    return Reader(page, number, headword, body).read()
