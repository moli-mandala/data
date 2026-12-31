"""Split a marked entry into headwords, sub-headwords, senses, brackets, counts and citations.

An entry reads ``headword [equivalent; origin] labels gloss. — T1;97;4 quotation । sub-headword …``.
Quotations are recognised only so that they can be left out: nothing below keeps their text.
"""

from __future__ import annotations

import re

from layout import BOLD, BOLD_END, HEAD, HEAD_END, ITAL, ITAL_END, SUB, SUB_END, SUP, SUP_END

# The book's sigla for the quoted texts (front matter, PDF pp. 9-13).
WORKS = ("AB ABh AD AK AN AP APh APi ARa AR ASū ASa Asad AT Dp Ds G Gc Gp Gs H HA HK Hp J KBp KBr KBs "
         "Kp Ks Ke N Np P PA PD PK PN PP PR PT R S Su Sup Sus T V").split()
# printed otherwise -> siglum. GD (22 times) is not in the book's list and stays as printed.
SIGLA = {w: w for w in WORKS} | {"ASad": "Asad", "DP": "Dp", "GD": "GD", "AKp": "Kp"}
LOST_A = {"B": "AB", "K": "AK", "Bh": "ABh", "Sū": "ASū", "Pi": "APi"}   # the A came out as a danda
UNKNOWN = "?"                                 # a citation whose siglum is not printed or not identified
DEVA = "\u0900-\u0963\u0966-\u097f"          # without the danda
LATIN = "A-Za-z\u00c0-\u024f\u1e00-\u1eff"
# T7;13;छ4 and S108स;1 have a verse letter in the locator, Su111a;2 a poem letter. "G41;21एक" is a
# locator with the quotation's first word run on, so a verse letter must stand alone.
_VERSE = rf"[क-ह](?![{DEVA}])\d*"
_LOCATOR = (rf"\d+[a-f]?\d?(?:{_VERSE})?(?:(?:;|\.(?=\d))(?:\d+[a-f]?(?:{_VERSE})?|{_VERSE}))*"
            r"(?:-\d+|–\d+|\(–\d+\))?")
CITE = re.compile(rf"(?<![{LATIN}])({'|'.join(sorted(SIGLA, key=len, reverse=True))}|\?(?=\d)) ?({_LOCATOR})")
CITE_LOST_A = re.compile(rf"।\s*({'|'.join(sorted(LOST_A, key=len, reverse=True))})({_LOCATOR})")
HEADS = ("H", "B", "~")


def repair(text: str) -> tuple[str, list[str]]:
    """Balance brackets that the typesetter mixed up: ``[…)``, ``(…]`` and brackets within brackets."""
    notes, out, i, parens = [], "", 0, 0
    while i < len(text):
        char = text[i]
        if char == "]":
            if parens:
                out, parens = out + ")", parens - 1
                notes.append("] read as )")
            else:
                notes.append("stray ] dropped")
            i += 1
            continue
        if char != "[":
            parens = {"(": parens + 1, ")": max(0, parens - 1), "।": 0}.get(char, parens)
            out, i = out + char, i + 1
            continue
        depth, inner, end, round_end = 1, 0, None, None
        for j in range(i + 1, len(text)):
            if text[j] == "[":
                depth += 1
            elif text[j] == "]":
                depth -= 1
                if not depth:
                    end = j
                    break
            elif text[j] == "(":
                inner += 1
            elif text[j] == ")":
                if inner:
                    inner -= 1
                elif round_end is None:
                    round_end = j
            elif text[j] == "—":
                break
        if end is not None:
            body = text[i + 1:end]
            if "[" in body:
                body = body.replace("[", "(").replace("]", ")")
                notes.append("bracket inside a bracket read as ( )")
            out, i = f"{out}[{body}]", end + 1
        elif round_end is not None:
            out, i = f"{out}{text[i:round_end]}]", round_end + 1
            notes.append(") read as ]")
        else:
            raise ValueError(f"bracket never closed: {text[i:i + 60]!r}")
    # "रोसु [रोष] ~ to be angry" is the idiom रोसु ~
    whole = re.sub(rf"({SUB}[^{SUB_END}]*){SUB_END} (\[[^\]]*\]) *{BOLD}~{BOLD_END}", rf"\1 ~{SUB_END} \2", out)
    return whole, notes + ["~ read before the bracket"] * (whole != out)


def lex(text: str) -> list[tuple]:
    """Tokens: H, B, ~ (head material), br (bracket), num, sup, dash, cite (siglum, locator), txt."""
    tokens: list[tuple] = []
    text = re.sub(f"।({SUB_END}|{HEAD_END})", r"\1।", text)
    text = re.sub(f"{BOLD}([A-Z]+){BOLD_END}(?=\\d|{BOLD})", r"\1", text)      # a siglum set in bold
    for piece in re.split(r"(\[[^\]]*\])", text):
        if piece.startswith("["):
            tokens.append(("br", piece[1:-1]))
            continue
        buffer, i = "", 0

        def flush() -> None:
            nonlocal buffer
            if buffer:
                tokens.append(("txt", buffer))
                buffer = ""

        while i < len(piece):
            char = piece[i]
            if char in (HEAD, SUB, BOLD, SUP):
                end = piece.index({HEAD: HEAD_END, SUB: SUB_END, BOLD: BOLD_END, SUP: SUP_END}[char], i)
                word = piece[i + 1:end]
                number = re.fullmatch(r"\s*(\d+)\.?\s*", word)
                if char in (HEAD, SUB):
                    flush()
                    tokens.append(("H" if char == HEAD else "B", word))
                elif char == SUP:
                    flush()
                    tokens.append(("sup", word.strip(" .")))
                elif word.strip() == "~":
                    flush()
                    tokens.append(("~", "~"))
                elif number:
                    flush()
                    tokens.append(("num", number.group(1)))
                elif word.strip(" .") == "—":
                    flush()
                    tokens.append(("dash", "—"))
                else:
                    buffer += word
                i = end + 1
                continue
            if char == "—":
                flush()
                tokens.append(("dash", "—"))
                i += 1
                continue
            cite = CITE.match(piece, i)
            lost = CITE_LOST_A.match(piece, i)
            if cite or lost:
                flush()
                siglum = SIGLA.get(cite.group(1), UNKNOWN) if cite else LOST_A[lost.group(1)]
                locator = (cite or lost).group(2)
                if siglum == "T" and re.match(r"(526|695);", locator):
                    siglum = "AT"                             # pages of the Ādi Granth, not a kāṇḍa
                tokens.append(("cite", siglum, locator))
                i = (cite or lost).end()
                continue
            buffer += char
            i += 1
        flush()
    return [("txt", re.sub(rf"(?<=[{DEVA}~] )A(?= |$)", "।", t[1])) if t[0] == "txt" else t
            for t in tokens]


def _in_quotation(tokens: list[tuple], i: int, content: list[tuple]) -> bool:
    """True when head material at ``i`` is only a bold word of a quotation that is still running."""
    tail = ""
    for token in reversed(content):
        if token[0] == "cite":
            break
        if token[0] != "txt":
            return False
        tail = token[1] + tail
    else:
        return False
    j, words = i, 0
    while j < len(tokens) and (tokens[j][0] in HEADS or
                               (tokens[j][0] == "txt" and re.fullmatch(r"[ \-/(),]*", tokens[j][1]))):
        words += tokens[j][0] in "HB"
        j += 1
    if words and (not re.search(rf"[{DEVA}~]", tail) or tail.rstrip().endswith("।")):
        return False
    return j < len(tokens) and tokens[j][0] == "txt" and bool(
        re.match(rf"\s*[{DEVA}।~,]", tokens[j][1]))


def segments(tokens: list[tuple]) -> list[tuple[list[tuple], list[tuple]]]:
    """Pair each run of head material with the tokens that follow it."""
    out: list[tuple[list[tuple], list[tuple]]] = [([], [])]
    i, parens = 0, 0
    while i < len(tokens):
        token = tokens[i]
        content = out[-1][1]
        if token[0] in HEADS and not parens and not _in_quotation(tokens, i, content):
            head = [token]
            if token[0] == "B" and content and content[-1][0] == "txt":
                plain = re.fullmatch(r"(|.*[।;)\d])\s*~\s*", content[-1][1], re.S)
                if plain:                                     # the ~ of an idiom set in plain type
                    content[-1] = ("txt", plain.group(1))
                    head = [("~", "~"), ("sep", " "), token]
            i += 1
            while i < len(tokens):
                if tokens[i][0] in HEADS:
                    head.append(tokens[i])
                elif (tokens[i][0] == "txt" and re.fullmatch(r"[ \-/(),]*", tokens[i][1])
                      and i + 1 < len(tokens) and tokens[i + 1][0] in HEADS):
                    head.append(("sep", tokens[i][1]))
                else:
                    break
                i += 1
            if i < len(tokens) and tokens[i][0] == "txt" and re.match(r"\s*~\s*(?:$|\s[a-z(])", tokens[i][1]):
                head += [("sep", " "), ("~", "~")]            # an idiom whose final ~ is in plain type
                tokens = [*tokens[:i], ("txt", tokens[i][1].replace("~", "", 1)), *tokens[i + 1:]]
            out.append((head, []))
            continue
        content.append(token if token[0] not in HEADS else ("txt", token[1]))
        if token[0] == "txt":
            parens = 0 if "।" in token[1] else max(0, parens + token[1].count("(") - token[1].count(")"))
        i += 1
    return out


def new_sense(number: str = "", implicit: bool = False) -> dict:
    """``implicit`` marks a further meaning that follows quotations without a number of its own."""
    return {"number": number, "brackets": [], "text": "", "cites": [], "counts": [], "quotes": 0,
            "implicit": implicit}


COUNT = re.compile(r"\s*[;,.]?\s*(\d+)(?=\s*(?:[;.,:)]|in\b|\(|$|–|adj\b|adv\b|conj\b|pron\b))")
IN_WORK = re.compile(rf"\s*\(?in (?:the )?{ITAL}?(?P<work>[A-ZĀ][A-Za-zāīūĀ\-, ]*?){ITAL_END}?\)?"
                     r"(?=[.;:)]|,(?! [A-Z][a-z]{0,2}\b)|\s*$|\s+(?!and [A-Z])(?=[a-z(]))")
QUOTATION = re.compile(rf"(?:[{DEVA} ~,;:?!\-–…'‘’“”/.()]|\d)+?(?:।|$)|[{DEVA} ~\-,:…]+")
# a quotation may open with, or be interrupted by, a remark: "T3;41;3 (संत मिलाहिं) ~ …"
REMARK = re.compile(rf"\([^()।]*\)[ ,]*(?=[{DEVA}~])")
UNCITED = re.compile(rf"\s*[{DEVA}~][{DEVA}~ ,;:?!\-–…'‘’“”()]*।")
# "GD 76, 79" and "Sus20; 2 ~ …": the second number belongs to the citation, it is not a count
CARRIED = re.compile(rf"\s*(?:(,)\s*(\d+)(?=\s*[.;,]|\s+[{DEVA}~])|;\s+(\d+)(?=\s+[{DEVA}~]))")
LEFTOVER = re.compile(r"[)।?!\-–:/”’*]+(?=\s|$)|\($")
BRACKET_AT = "\uffff{}\uffff"                 # marks where a bracket interrupts the running text


def _within_remark(before: str, parens: int, after: list[tuple]) -> bool:
    """True for the dash in "(the metaphor of the moth—or of the caterpillar—and …)": the parenthesis or
    quotation closes before a verse is quoted."""
    if parens:
        close = ")"
    elif before.count("“") > before.count("”"):
        close = "”"
    else:
        return False
    later = ""
    for token in after:
        if not later.strip() and (token[0] == "cite" or COUNT.match(token[1])):
            return False
        later += token[1] if token[0] in ("txt", "br") else ""
        if close in later:
            return "।" not in later[:later.find(close)]
    return False


def senses(content: list[tuple]) -> list[dict]:
    """Read the tokens after a head: bracket, labels and gloss, then counts, citations, quotations."""
    out: list[dict] = []
    sense, citing, parens = new_sense(), False, 0
    running = False                                           # inside a quotation, or right before it

    def filled() -> bool:
        return bool(sense["text"].strip(" .;,।"))

    def push(**kwargs) -> None:
        nonlocal sense, citing, running
        if (sense["number"] or sense["brackets"] or filled() or sense["cites"] or sense["counts"]
                or sense["quotes"]):
            out.append(sense)
        sense, citing, running = new_sense(**kwargs), False, False

    for at, token in enumerate(content):
        kind = token[0]
        if kind == "br":
            after = content[at + 1] if at + 1 < len(content) else ("", "")
            if citing and running and after[0] == "txt" and re.match(rf"\s*[{DEVA}~]", after[1]):
                continue                                      # a word supplied by the editors
            if citing:
                push()
            elif filled():
                sense["text"] += BRACKET_AT.format(len(sense["brackets"]))
            sense["brackets"].append(token[1])
        elif kind == "num":
            if citing or filled() or sense["number"]:
                push()
            sense["number"], citing = token[1], False
        elif kind == "dash":
            if not citing and _within_remark(sense["text"], parens, content[at + 1:]):
                sense["text"] += " — "
                continue
            citing, parens = True, 0
        elif kind == "cite":
            if parens and not citing:                         # a reference inside the definition
                sense["text"] += f"{token[1]}{token[2]}"
                continue
            citing = running = True
            sense["cites"].append(f"{token[1]}{token[2]}")
        elif kind == "sup":
            if not citing:                                    # homonym number of a cross-reference
                sense["text"] += f"^{token[1]}^"
        elif kind == "txt":
            rest = token[1]
            if not citing:
                count, uncited = COUNT.match(rest), UNCITED.match(rest)
                if filled() or not (count or uncited):
                    sense["text"] += rest
                    parens = max(0, parens + rest.count("(") - rest.count(")"))
                    continue
                citing = True
                if count:
                    sense["counts"].append(count.group(1))
                    rest = rest[count.end():]
            elif content[at - 1][0] == "cite" and (match := CARRIED.match(rest)):
                if match.group(1):
                    sense["cites"].append(f"{content[at - 1][1]}{match.group(2)}")
                else:
                    sense["cites"][-1] += f";{match.group(3)}"
                rest = rest[match.end():]
            while rest := rest.lstrip(" ;.,"):
                if match := COUNT.match(rest):
                    sense["counts"].append(match.group(1))
                elif sense["counts"] and " in " not in sense["counts"][-1] and (match := IN_WORK.match(rest)):
                    sense["counts"][-1] += " in " + match.group("work")
                elif running and (match := REMARK.match(rest)):
                    pass
                elif rest[0] == "~" or re.match(rf"[{DEVA}]", rest):
                    match = QUOTATION.match(rest)
                    sense["quotes"] += 1
                    running = not match.group().endswith("।")
                elif not (match := LEFTOVER.match(rest)):
                    push(implicit=True)
                    sense["text"] = rest
                    parens = max(0, rest.count("(") - rest.count(")"))
                    break
                rest = rest[match.end():]
    push()
    return out
