"""Forms of a word that Grierson prints without its beginning.

* ‹yiwawunᵘ› (f. ‹-wüñᵘ̈›): the hyphen stands for the beginning of the word itself, so the form is ‹yiwawüñᵘ̈›;
* ‹bāg-wān› (f. ‹-wān-bāy›): it stands for the members before the one that is repeated, ‹bāg-wān-bāy›;
* ‹hȧstⁱ-dö̃th› (sg. dat. ‹dö̃tas›): the last member alone, without a hyphen, ‹hȧstⁱ-dö̃tas›.

Which of them it is shows in the consonants, which a case form shares with the word: t may become ʦ in it and l j,
but a vowel changes freely.
"""
from __future__ import annotations

import re
import unicodedata as ud

from lemmas import Form
from nagari import native_letters, roman_letters

KIND = {letter: kind for kind, letters in {"T": "k c ṭ t ʦ", "D": "g j ḍ d z l", "S": "s sh h"}.items() for letter in letters.split()}
GAP = re.compile("([ -])")


def sounds(word: str, every_v: bool = False) -> list[tuple[str, int]]:
    """Each consonant of a word in either script and its place in the decomposed text; "" for a vowel that begins a member.

    An aspirate counts as the plain stop and ñ as n; a y after another consonant is part of the vowel.
    So is व in {क्व॑}, but in {छ़र्व॑रु॒} it is a consonant: ``every_v`` counts it.
    """
    word = ud.normalize("NFD", word)
    if re.search("[\u0900-\u097f]", word):
        letters = native_letters(word)
        found = [({"N": "n", "v~": "v"}.get(letter, letter), start) for (letter, _, start, _), before in zip(letters, (("", ""),) + letters)
                 if letter not in ("y~", "g~", "ḥ") and (letter != "v~" or every_v) and (letter != "y" or before[1][-1:] != "\u094d")]
    else:
        found = [(letter, start) for letter, start, _ in roman_letters(word)
                 if letter != "y" or not re.match(r"[^\W\d_aeiouᵃᵉⁱᵒᵘ\u0300-\u036f]", word[start - 1:start])]
    plain = [("n" if letter == "ñ" else letter[:-1] if letter[1:] == "h" and letter != "sh" else letter, start) for letter, start in found]
    return [(letter, start) for letter, start in plain if letter not in (" ", "-")]


def agree(left: list[tuple[str, int]], right: list[tuple[str, int]]) -> int:
    """How many sounds two words share from their beginning: the first the same, later ones of the same kind."""
    count = 0
    for (a, _), (b, _) in zip(left, right):
        if a != b and not (count and KIND.get(a, a) == KIND.get(b, b)):
            break
        count += 1
    return count


def joint(word: str, end: str) -> int | None:
    """Where in ``word`` a form begins of which only the end is printed: before ‹wunᵘ› of ‹yiwawunᵘ› for ‹-wüñᵘ̈›."""
    for every_v in (False, True):
        whole, part = sounds(word, every_v), sounds(end, every_v)
        places = [(agree(whole[i:], part), place) for i, (_, place) in enumerate(whole)
                  if agree(whole[i:], part) == min(len(whole) - i, len(part))]
        count, place = max(places, default=(0, 0))
        if count > 1:
            return place
    return None


def follow(word: str, end: str) -> str:
    """Write out a form whose beginning is only a hyphen: ``end`` takes the place of the last members, or of the end of the last."""
    end = end.strip("-")
    parts = GAP.split(word)
    kept = parts[:-len(GAP.split(end))]
    replaced = "".join(parts[len(kept):])
    if not kept or agree(sounds(replaced), sounds(end)) == 0:
        place = joint(word, end)
        if place is not None:
            return ud.normalize("NFC", ud.normalize("NFD", word)[:place] + ud.normalize("NFD", end))
    return "".join(kept) + end


def restore_members(form: Form, word: Form) -> str:
    """‹dö̃tas› as the dative of ‹hȧstⁱ-dö̃th›: put the first members before a form that repeats only the last ones."""
    parts, printed = GAP.split(word.roman), GAP.split(form.roman)
    if form.mark or len(parts) <= len(printed):
        return ""
    kept, last = "".join(parts[:-len(printed)]), "".join(parts[-len(printed):])
    if form.roman == last or agree(sounds(form.roman), sounds(last)) <= agree(sounds(form.roman), sounds(word.roman)):
        return ""
    note = f"{form.roman} = {kept}{form.roman}"
    script, native = GAP.split(word.native), GAP.split(form.native.strip(" -"))
    alike = form.native and len(script) == len(parts) and len(native) == len(printed)
    form.roman, form.native = kept + form.roman, "".join(script[:-len(native)] + native) if alike else ""
    return note
