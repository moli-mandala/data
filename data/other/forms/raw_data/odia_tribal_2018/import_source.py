#!/usr/bin/env python3
"""Install the Government of Odisha's dictionaries of its tribal languages (2018–2019), twenty volumes.

``records/<citation key>.csv`` has one line for every printed entry: its page and its place on that page,
the Odia headword, the cell beside it as printed, the single words of that cell where it holds more than
one or a remark, an English meaning made for Jambu, and the reason if the entry gives no row.  The files
were made once from the PDFs (see README.md) and are now edited by hand; everything else follows from them.

    uv run python data/other/forms/raw_data/odia_tribal_2018/import_source.py --install
"""

from __future__ import annotations

import csv
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import arguments, finish, row, sha256  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20261231-odia-tribal"
SEED = 20180902
RECORD = ["page", "item", "odia", "word", "forms", "gloss", "left_out", "remark"]

# citation key: (archive.org item in.gov.tribals.<number>, SHA-256 of its PDF, language, dialect ID, dialect name).
# Bhunjia is a language of its own here, and this volume is all that Jambu has of it.
VOLUMES = {
    "hikaka2018kuvi": (74050, "4a5382ff4240c651325801c7da4fda69dcca09f6fa691296655f29bd07ed9072", "Kuwi", "odisha2018-kuvi", "Kuvi (Rayagada 2018)"),
    "naik2018kui": (74051, "3b4d526f90f029cb23225c210858911bbe0ce0c6411a009b2af039280079bba4", "Kui", "odisha2018-kui", "Kui (Kandhamal 2018)"),
    "madkami2018koya": (74052, "a4002c92f3f9ae72d7630ce3927f8a6dc0b1bbe9f2f6dd48f45dc0ba1769bd74", "Koya", "odisha2018-koya", "Koya (Malkangiri 2018)"),
    "tappo2018kisan": (74053, "b9b77771829870c3f565b07294abfad8ac4b051c824098a4001b777f36595561", "Kurux", "odisha2018-kisan", "Kisan (Sundargarh 2018)"),
    "juanga2018juang": (74054, "d10f465acf950755290bb7437891844ab8554dbb898e21461b489686f5d9b3e5", "ju", "odisha2018-juang", "Juang (Keonjhar 2018)"),
    "naik2018khadia": (74055, "d6d15275bdc805e7c907acfa356a4482ea4270f5bfb2c70ee344f873fd8f48ab", "kh", "odisha2018-kharia", "Kharia (Sundargarh 2018)"),
    "muduli2018didayi": (74056, "c2985d33d1f56601c07d95448d9adddb97e29eb7bf499cdbffc1a68c59112634", "gt", "odisha2018-didayi", "Didayi (Malkangiri 2018)"),
    "bandia2018ho": (74057, "c38f35ed233195baf459c41b2c5433b6b604554991c72573490830f24f0af7a6", "ho", "odisha2018-ho", "Ho (Mayurbhanj 2018)"),
    "gond2018gondi": (74058, "306d92627071507ae9fdca83230e2b0f152b75ff6c2c7547292e3317017ed9b1", "Gondi", "odisha2018-gondi", "Gondi (Nabarangpur 2018)"),
    "majhi2018bonda": (74059, "32d8a6020eb4dbd2b2561e1c985d137c203975d7fa02cff206d5ff65d805a364", "re", "odisha2018-bonda", "Bonda (Malkangiri 2018)"),
    "bariha2018binjhal": (74061, "086a2f19353ccd0e96e1cfc25b7818f1800f8fb4446a67fd040f55b872427cf3", "NDu", "odisha2018-binjhal", "Binjhal (Sundargarh 2018)"),
    "naik2018bhuyan": (74062, "91ab554adacfa390410b0b2ede71da7f0fe317b134d06ff278559603cea3ce33", "Or", "odisha2018-bhuyan", "Bhuyan (Keonjhar 2018)"),
    "jagat2018bhunjia": (74063, "554294d9225710eff959f86dd9270b4a5c7ec91d2f813595244d17395fb40c01", "Bhunjia", "", ""),
    "sardar2018bhumij": (74064, "a20c3b6f109cd4f0cc2debd48dc5f51039492615a190882870a5dfd0b939a8eb", "mu", "odisha2018-bhumij", "Bhumij (Mayurbhanj 2018)"),
    "muduli2018gadaba": (74071, "2c77b12579b0b5cc3d47227556b8daf978413b5af3d66b7a93f4d26738071c5c", "gu", "odisha2018-gutob", "Gutob (Koraput 2018)"),
    "gamango2018saora": (74072, "abb68330456b997fbe8daefc6c75021ba89dd3f2995d91bc81881ed12a5f76fe", "so", "odisha2018-saora", "Saora (Gajapati 2018)"),
    "panda2019desia": (74073, "b2f9df7b6af638c158803de4eb1c95a999858418c64a8b60bcfd93684fa00182", "AdivasiOriya", "odisha2018-desia", "Desia (Koraput 2019)"),
    "oram2018sadri": (74074, "7390dc1a3a8807d0db107762807d0febaa5dc8109dbb5f8b304aff0ad5ad9914", "Sadri", "odisha2018-sadri", "Sadri (Sundargarh 2018)"),
    "kispatta2018oraon": (74075, "cfcb4122c36abc133365d4bc7826f15cc33b77fa2531232b2142dda8c8dd0265", "Kurux", "odisha2018-oraon", "Kurukh (Sundargarh 2018)"),
    "munda2018munda": (74076, "8c7f1d01e63391280188d48b2be120ede04e4bb52d33b0bc6bd37ea2f82cbcc3", "mu", "odisha2018-munda", "Mundari (Sundargarh 2018)"),
}
# The Gondi volume prints an Odia headword and two sentences, no word of its own beside the headword.
PICKED = "gond2018gondi"

VOWELS = dict(zip("ଅଆଇଈଉଊଋଏଐଓଔ", ["a", "ā", "i", "ī", "u", "ū", "r̥", "e", "ai", "o", "au"]))
SIGNS = dict(zip("ାିୀୁୂୃେୈୋୌ", ["ā", "i", "ī", "u", "ū", "r̥", "e", "ai", "o", "au"]))
CONSONANTS = dict(zip("କଖଗଘଙଚଛଜଝଞଟଠଡଢଣତଥଦଧନପଫବଭମଯୟରଲଳୱଶଷସହ", [
    "k", "kʰ", "g", "gʰ", "ṅ", "c", "cʰ", "j", "jʰ", "ñ", "ṭ", "ṭʰ", "ḍ", "ḍʰ", "ṇ", "t", "tʰ", "d", "dʰ", "n",
    "p", "pʰ", "b", "bʰ", "m", "j", "y", "r", "l", "ḷ", "w", "ś", "ṣ", "s", "h"]))
HALANT, DOT, CANDRABINDU, ANUSVARA, VISARGA, AVAGRAHA = "୍", "଼", "ଁ", "ଂ", "ଃ", "ଽ"
# A dot below makes ṛ of ḍ, and in the Kurukh volume it writes the x of khañjnā; elsewhere it is a slip.
DOTTED = {"ଡ": "ṛ", "ଢ": "ṛʰ", "ଖ": "x"}
TILDE, GLIDE = "\u0303", "\u032f"


def latin(word: str) -> str:
    """The Odia spelling letter by letter; ``aï`` is ଅଇ and ``ai`` ଐ, and a vowel letter with a halant is a glide."""
    out: list[str] = []
    word = unicodedata.normalize("NFC", word).replace("\u200c", "").replace("ଓ୍ୟ", "ୱ")
    index = 0
    while index < len(word):
        char = word[index]
        index += 1
        if char in CONSONANTS:
            letter = CONSONANTS[char]
            if word[index:index + 1] == DOT:
                letter = DOTTED.get(char, letter)
                index += 1
            follows = word[index:index + 1]
            if follows == HALANT:
                index += 1
                out.append(letter)
            elif follows and follows in SIGNS:
                index += 1
                out += [letter, SIGNS[follows]]
            else:
                out += [letter, "a"]
        elif char in VOWELS:
            vowel = VOWELS[char]
            if word[index:index + 1] == HALANT:
                index += 1
                vowel += GLIDE
            elif char in "ଇଉ" and out and out[-1] == "a":
                vowel = {"i": "ï", "u": "ü"}[vowel]
            out.append(vowel)
        elif char == CANDRABINDU:
            out[-1] += TILDE
        elif char == ANUSVARA:
            out.append("ṁ")
        elif char == VISARGA:
            out.append("ḥ")
        elif char in (AVAGRAHA, "’"):
            out.append("’")
        elif char in " -":
            out.append(char)
        elif char != HALANT:  # a second halant is a slip of the type
            raise ValueError(f"no rule for {char!r} in {word!r}")
    return unicodedata.normalize("NFC", "".join(out))


def split_forms(record: dict[str, str]) -> list[tuple[str, str]]:
    """The words of an entry and their meanings: ``forms`` is ``word | word = its own meaning | …``."""
    pieces = (record["forms"] or record["word"]).split(" | ")
    return [(form, own or record["gloss"]) for form, _, own in (piece.partition(" = ") for piece in pieces)]


def senses(gloss: str) -> frozenset[str]:
    return frozenset(re.sub(r"\W", "", sense.lower()) for sense in re.split(r"[;,]", gloss)) - {""}


def pages(numbers: list[int]) -> str:
    numbers = sorted(set(numbers))
    return f"p{'p' if len(numbers) > 1 else ''}. {', '.join(map(str, numbers))}"


def load(citation: str) -> list[dict[str, str]]:
    with (HERE / "records" / f"{citation}.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != RECORD:
            raise ValueError(f"{citation}: expected the columns {RECORD}")
        records = list(reader)
    places = [(int(item["page"]), int(item["item"])) for item in records]
    if places != sorted(set(places)):
        raise ValueError(f"{citation}: entries out of order or numbered twice")
    return records


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows, audit = [], []
    for citation, (_, _, language, dialect_id, dialect_name) in VOLUMES.items():
        tags = [dialect_tag(language, dialect_id, dialect_name)] if dialect_id else []
        # one row for a word that the volume lists again with the same meaning
        seen: dict[tuple[str, frozenset[str]], dict] = {}
        for record in load(citation):
            place = f"{citation}:p{record['page']}:{record['item']}"
            entry = {"record": place, "raw": {key: value for key, value in record.items()
                                              if value and key not in ("page", "item", "left_out")}, "keys": []}
            audit.append(entry)
            if record["left_out"]:
                entry.update(status="excluded", reason=record["left_out"])
                continue
            for number, (native, gloss) in enumerate(split_forms(record), 1):
                form = latin(native)
                same = seen.get((form, senses(gloss)))
                if same is None:
                    key = place + (f":v{number}" if number > 1 else "")
                    seen[form, senses(gloss)] = {"key": key, "form": form, "gloss": gloss, "native": native,
                                                 "odia": [record["odia"]], "pages": [int(record["page"])],
                                                 "remarks": [record["remark"]]}
                    entry["keys"].append(key)
                    continue
                for column, value in (("odia", record["odia"]), ("pages", int(record["page"])), ("remarks", record["remark"])):
                    if value not in same[column]:
                        same[column].append(value)
                if same["key"] not in entry["keys"]:
                    entry.setdefault("merged_into", []).append(same["key"])
            entry["status"] = "ingested" if entry["keys"] else "merged"
            if not entry["keys"]:
                entry["reason"] = "same word and meaning as an earlier entry of this volume"
        for item in seen.values():
            headwords = ", ".join(filter(None, item["odia"]))
            remarks = list(filter(None, item["remarks"]))
            if citation == PICKED:
                remarks.insert(0, "picked from the example sentence")
            rows.append(row(language, item["form"], item["gloss"], f"{citation}[{pages(item['pages'])}]", item["key"],
                            native=item["native"], notes="; ".join([f"Odia {headwords}"] * bool(headwords) + remarks),
                            tags=tags))
    return rows, audit


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {f"in.gov.tribals.{number}": {"pdf_sha256": digest, "records": sha256(HERE / "records" / f"{citation}.csv")}
              for citation, (number, digest, *_) in VOLUMES.items()}
    summary = finish(STEM, HERE, "odia-tribal", rows, audit, seed=SEED, inputs=inputs, install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
