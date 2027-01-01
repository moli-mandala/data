"""The transliteration of the words that McGregor prints in Devanagari only: his phrases, compounds and derivatives.

His headwords show how he writes them. A word is put together from the headwords in it: badhavāsī from bad and havāsī,
where the bare rule for the inherent a would give badahvāsī.
"""
from __future__ import annotations

import re
import unicodedata as U

import roman

VOWEL = "[aāiīuūeo]|r̥"
LETTER = re.compile(r"ḵẖ|[kgcjṭḍṛtdpb]h|ai|au|r̥̄|r̥|.[\u0300-\u036f]*")
# Persian and Arabic phrases in one word, and two words of Sanskrit under Hindi ones
SAID = {"जदोजहद": "jadojahad", "शराबुनतहूरा": "śarābuntahūrā", "फनींद्र": "phanīndră", "बालेंदु": "bālendu"}
# the vowel at the joint of two words, and the vowels with which the second can begin
SANDHI = {"ा": "अआ", "े": "इई", "ो": "उऊ"}
# second members and endings that make a Hindi or Persian word of a Sanskrit one: nothing stands at the joint
PLAIN = re.compile("(?:पन|पना|वाल|वाला|वाली|वाले|हार|हारा|हारी|दार|दारी|दान|दानी|बाज़|बाज़ी|बंद|बंदी|मंद|मंदी|गीर|गीरी|गर|गरी|ख़ोर|ख़ोरी|साज़|साज़ी|"
                   "ज़ादा|ज़ादी|ख़ाना|गाह|नाक|नाकी|नामा|पोश|पोशी|ना|नी|नहार|ला|ली|ड़ा|ड़ी|टा|टी|रा|री|सा|सी|से|भर|घर|मार|मारी|काट|तोड़|फोड़|चोर|कटा|कटी|मुँहा)$")


def plain(tran: str) -> str:
    return re.sub("[-·]", "", tran)


def origin(bracket: str) -> str:
    """S for a word from Sanskrit, P for one from Persian or Arabic."""
    m = re.match(r"\W*(?:ad\. )?([SPA])\.", re.sub("<[^>]*>", "", bracket))
    return m[1].replace("A", "P") if m else ""


def apart(deva: str, tran: str) -> str:
    """‹ekʾhatthā›: McGregor's sign between a stop and an h that are two letters, where ‹kh› would be read as one."""
    out, sounds = "", [x[0] for x in roman.letters(deva) if x[0] != "a"]
    for token in LETTER.findall(tran):
        at = len([x for x in LETTER.findall(out) if x not in ("a", "ă", "ʾ", "-", "·")])
        if token[-1] == "h" and len(token) > 1 and sounds[at:at + 2] == [token[:-1], "h"]:
            token = token[:-1] + "ʾh"
        out += token
    return out


def letters(deva: str) -> int:
    return len(re.findall("[क-हअ-औ]", deva))


def with_suffix(tran: str, suffix: str, origin: str) -> str:
    """‹word + vowel suffix›: camar + ī is camrī, but jīvan + ī is jīvănī (Sanskrit) and adālat + ī adālătī (Arabic)."""
    word = U.normalize("NFC", tran).strip("-")
    if word[-1:] in "aă":
        return word[:-1] + suffix
    m = re.search(rf"(.*(?:{VOWEL}|[ăâêôîû])(?:ṁ|ṃ)?(?:ḵẖ|[^\WaāiīuūeoăâêôîûhH·-]h?|h))a((?:ḵẖ|\w)h?)$", word)
    if not m or suffix in ("ik", "it"):
        return word + suffix
    long = len(re.findall(VOWEL + "|[ăâêôîû]", word)) > 2
    return m[1] + ("ă" if origin == "S" or origin and long else "") + m[2] + suffix


class Latin:
    def __init__(self, lexicon):
        self.lexicon = lexicon
        self.known = {U.normalize("NFD", deva): found for deva, found in lexicon.exact.items() if deva and " " not in deva}

    def headword(self, word: str, but=None) -> str:
        """The transliteration of a word that is a headword, if all the headwords with this spelling have the same."""
        found = {plain(a.tran) for a in self.known.get(word, []) if a is not but}
        return found.pop() if len(found) == 1 else ""

    def origin(self, word: str) -> str:
        return next(filter(None, (origin(a.head.origin) for a in self.known.get(word, []))), "")

    def join(self, first: str, first_tran: str, rest: str, origin: str, but=None) -> str:
        """‹first + rest› as one word."""
        if re.fullmatch("(?:[क-ह]\u093c?\u094d)*[क-ह]\u093c?", rest):                                    # jalad, dravyatvă, manuj
            silent = re.search("[क-ह]\u093c?$", first)
            return (re.sub("[aă]$", "", first_tran) + "a" if silent else first_tran) + roman.roman("का" + rest, True)[2:]
        if re.match("[क-ह]", rest):
            if PLAIN.match(U.normalize("NFC", rest)) or rest in self.known and self.origin(rest) != "S":
                origin = origin.replace("S", "")
            second = self.word(rest, origin=origin, but=but)
            silent = re.search("[क-ह]\u093c?$", first) and first_tran[-1:] not in "aă"
            cluster = re.match("[क-ह]\u093c?\u094d", rest)
            return first_tran + ("" if not silent or origin == "P" else "a" if cluster else "ă" if origin == "S" else "") + second
        if re.match("[ा-ौ]", rest) and re.search("[क-ह]\u093c?$", first):
            suffix = roman.roman("क" + rest, origin == "S")[1:]
            for vowel in SANDHI.get(rest[0], "") if letters(rest) > 1 else "":
                second = self.headword(vowel + rest[1:], but)
                if second:
                    suffix = roman.SIGNS[rest[0]] + re.sub("^[aāiīuūâ]", "", second)
            return re.sub("[aă]$", "", first_tran) + suffix if origin == "S" and letters(rest) > 1 else with_suffix(first_tran, suffix, origin)
        return ""

    def word(self, deva: str, first: str = "", first_tran: str = "", origin: str = "", but=None) -> str:
        """One word without a blank or hyphen; ``first`` is the word that the book has it under."""
        word = U.normalize("NFD", deva)
        found = self.headword(word, but) or SAID.get(deva, "")
        if found:
            return found
        first = U.normalize("NFD", first).strip("- ")
        if first and word == first:
            return first_tran
        if first and word.startswith(first) and len(word) > len(first) and letters(first) and not re.match("\u093c|\u094d", word[len(first):]):
            made = self.join(first, first_tran, word[len(first):], origin, but)
            if made:
                return made
        if letters(word) > 2 and not re.search("ना$|ने$", word):
            for i in range(len(word) - 1, 1, -1):
                a, b = word[:i], word[i:]
                if letters(a) < 2 or re.match("\u093c|\u094d|[ंँः]", b) or (letters(b) < 2 and re.match("[क-ह]", b)):
                    continue
                tran = self.headword(a, but)
                if tran and (re.match("[क-ह]", b) and self.headword(b, but) or re.match("[ा-ौ]", b)):
                    made = self.join(a, tran, b, origin, but)
                    if made:
                        return made
        return roman.roman(U.normalize("NFC", word), origin == "S")

    def inflected(self, deva: str) -> str:
        """‹cahcahe›, from the headword cahcahā."""
        word = U.normalize("NFD", deva)
        ending = re.search("[ेी]$|ों$", word)
        noun = self.headword(word[:ending.start()] + "ा") if ending and not self.headword(word) else ""
        return noun and noun[:-1] + roman.SIGNS[ending[0][0]] + "ṁ" * (len(ending[0]) > 1)

    def phrase(self, deva: str, first: str = "", first_tran: str = "", origin: str = "") -> str:
        """A word or phrase, with the blanks, hyphens and signs that it has."""
        parts = re.split(r"([\s,()/!?.;:=+‘’“”\"']+|-)", U.normalize("NFC", re.sub(r"\s+", " ", re.sub("<[^>]*>", "", deva))).strip())
        own = "" if re.search(r"\s", deva.strip()) else origin                                         # not for the other words of a phrase
        first_tran = plain(first_tran)

        def said(part: str) -> str:
            under = first and part.startswith(first.strip("-"))
            return (part != first and self.inflected(part)) or self.word(part, first, first_tran, origin if under else own)
        return "".join(apart(part, said(part)) if re.search("[ऀ-ॿ]", part) else part for part in parts)
