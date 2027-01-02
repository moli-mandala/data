"""Put preverbs and verb together as the book would print them: ud and hṛ are ud-dhṛ, abhi and sic abhi-ṣic, pra and nam pra-ṇam.

Macdonell prints only the preverbs, `` {ud,} take out``, and leaves it to the reader to join them to the root."""
from __future__ import annotations

import re

from spelling import bare, sounds, together, vowel

VOICED = frozenset("g gh j jh ḍ ḍh d dh b bh y r l v h ṅ ñ ṇ n m".split())
# roots whose s becomes ṣ after i, u and the lost s of nis, and the preverbs after which it stays
LINGUAL_S = {"sac": "", "sañj": "", "sad": "prati", "san": "", "sah": "", "sā": "", "sic": "", "sidh": "", "siv": "", "su": "", "sū": "", "sūd": "", "sev": "anu prati", "skad": "", "skabh": "",
             "stabh": "", "stigh": "", "stu": "", "stubh": "", "sthā": "", "snā": "", "spaś": "anu", "syad": "", "svaj": "", "svan": "", "svap": ""}
# roots whose n becomes ṇ after pra, pari, parā, nis and antar
LINGUAL_N = {"nad": "", "nam": "", "naś": "nis", "nah": "", "nij": "", "nī": "", "nu": "", "nud": ""}


def lingual(preverb: str, root: str) -> str:
    """The first sound of the root after the preverb: ṣ after i and u, ṇ after r, in the roots that change it."""
    if root in LINGUAL_S and preverb not in LINGUAL_S[root].split() and (preverb[-1] in "iu" or preverb in ("nis", "dus")):
        return "ṣ"
    if root in LINGUAL_N and preverb not in LINGUAL_N[root].split() and preverb in ("pra", "pari", "parā", "nis", "antar"):
        return "ṇ"
    return ""


def one(preverb: str, rest: str) -> str:
    """One preverb before a verb or before another preverb, with a hyphen or a hook between them."""
    first = sounds(re.sub(r"^[-‿]", "", rest))
    start = bare(first[0])
    word = "".join(first)
    if preverb in ("ud",):
        if start == "h":
            return "ud-dh" + word[1:]
        if re.match("s[tṭ]h?", bare(word)) and not re.match("st[ṛr]", bare(word)):           # ut-thā, ut-tambh
            return "ut-" + word[1:]
        if start == "ś":
            return "uc-ch" + word[1:]
        end = {"c": "c", "ch": "c", "j": "j", "jh": "j", "ṭ": "ṭ", "ḍ": "ḍ", "l": "l", "n": "n", "ṇ": "ṇ", "m": "n"}.get(start, "d" if vowel(start) or start in VOICED else "t")
        return f"u{end}-{word}"
    if preverb in ("nis", "dus"):
        i = preverb[:-1]
        if start == "r":
            return f"{'nī' if i == 'ni' else 'dū'}-{word}"
        end = ("r" if vowel(start) or start in VOICED else "ṣ" if start in ("k", "kh", "p", "ph", "ṭ") else "ś" if start in ("c", "ch") else "ḥ" if start in ("s", "ś", "ṣ") else "s")
        return f"{i}{end}-{word}"
    if preverb in ("puras", "tiras", "bahis", "āvis", "prādus"):
        stem = preverb[:-1]
        if stem.endswith("a"):
            return f"{preverb}-{word}" if start in ("k", "kh", "p", "ph", "t") else f"{stem[:-1]}o-{word}" if start in VOICED else f"{stem}-{word}"
        return f"{stem}ṣ-{word}" if start in ("k", "kh", "p", "ph") else f"{stem}r-{word}"
    if preverb in ("sam", "alam", "aram"):
        return f"{preverb}-{word}" if vowel(start) else f"{preverb[:-1]}ṃ-{word}"
    if vowel(start):
        if preverb in ("pra", "upa", "ā", "apa", "ava", "parā") and start in ("ṛ",):
            return f"{preverb[:-1] if preverb != 'ā' else ''}ār{word[len(first[0]):]}"
        if preverb[-1] in "aā" and start in ("e", "o"):
            return f"{preverb[:-1]}{word}"
        return f"{preverb}‿{word}"
    if start == "ch":
        return f"{preverb}-c{word}"
    return f"{preverb}-{word}"


def joined(pre: tuple[str, ...], stem: str, root: str = "") -> str:
    """The preverbs before a stem of the root: ‹abhi›, ‹sicya›, ‹sic› are abhi-ṣicya."""
    word = re.sub(r"^[-‿]", "", stem)
    if pre and (sound := lingual(pre[-1], root or re.sub("[-‿]", "", bare(stem)))) and bare(word)[:1] in ("s", "n") and not re.match("s[ṛr]", bare(word)):
        word = sound + (re.sub("^t", "ṭ", re.sub("^th", "ṭh", re.sub("^n", "ṇ", word[1:]))) if sound == "ṣ" else word[1:])
    for i, preverb in reversed(list(enumerate(pre))):
        word = one(preverb, word)
        if preverb == "ni" and i and pre[i - 1] == "pra":             # pra-ṇi-dhā
            word = "ṇ" + word[1:]
    return word
