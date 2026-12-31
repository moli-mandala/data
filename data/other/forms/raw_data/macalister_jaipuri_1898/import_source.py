"""Build the source files of Macalister's 1898 dictionary of the dialects of Jaipur State.

    uv run python data/other/forms/raw_data/macalister_jaipuri_1898/import_source.py --install

Offline.  ``entries.tsv`` is DSAL's text of the 1,905 printed entries (see extract.py).  The files
beside it were written by hand while the text was compared with the page images:

corrections.csv  what DSAL mistyped or the print misspells, and what is read instead
readings.csv     entries with two meanings, examples or remarks, which no pattern reads safely
                 (a hyphen among the tags: the meaning does not show the word class)
compounds.csv    where a word consists of two parts, which changes how it is spoken
links.csv        entries of Turner's Comparative Dictionary (CDIAL) that hold the same word, with the
                 word that shows it, and for a loan the lender ("?" if only probable) and the reason;
                 find_links.py lists what was considered in link_candidates.csv

The other entries follow one pattern: labels, then the meaning, or "vide" and another headword.
README.md explains the choices.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT)]

from dialects import dialect_tag  # noqa: E402
from roman import letters, romanise  # noqa: E402

STEM = "20261231-macalister-jaipuri"
SOURCE = "macalister1898"
SEED = 1898
FIELDS = [
    "Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source",
    "Cognateset", "Etymology", "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key",
    "Derivation_Parent_Keys", "Tags",
]
AUDIT = ["Entry", "Status", "Text", "Corrections", "Headword", "Letters", "Forms", "Dialects",
         "Glosses", "Tags", "Entry_Keys", "Link", "Other_Candidates", "Remark"]

# The print's label, the language in Jambu, and the dialect's name and registry ID.
# "All words unmarked belong to the Jeypore dialect" (list of abbreviations).
LECTS = {
    "": ("dhundari_bamore", "Jaipur"),
    "Torá": ("dhundari_bamore", "Torawati"),
    "Káth": ("dhundari_bamore", "Kathaira"),
    "Chaur": ("dhundari_bamore", "Chaurasi"),
    "Nágar": ("dhundari_bamore", "Nagarchal"),
    "Rájá": ("dhundari_bamore", "Rajawati"),
    "Shekh": ("dhundari_badagaon", "Shekhawati"),
    "Bigho": ("mewati_akera", "Bighota"),
    "Khair": ("mewari_dholpura", "Khairari"),
    "Dáng": ("Brj", "Dangi"),
    "Dúng": ("Brj", "Dungarwara"),
    "k. m.": ("Brj", "Kalimal"),
    "D. B.": ("Brj", "Dangbhang"),
}
LECT = re.compile(r"\(?(Bigho|Chaur|Dáng|D\. B|D[uú]ng|k\. ?m|Káth|Khair|Nágar|Rájá|Shekh|Torá)[.,]?\) ?")
GRAMMAR = re.compile(r"(c\. g|e\. g|m|f|adj|adv|conj|plu|Trans\. and Intrans|\(?Intrans|Exclamation)(?:\.\)|\.,|\.|,| (?=[A-Z])) ?")
TAGS = {"c. g": "mf", "e. g": "mf", "m": "m", "f": "f", "adj": "adj", "adv": "adv", "conj": "conj", "plu": "pl",
        "Trans. and Intrans": "tr intr", "Intrans": "intr", "Exclamation": "interj"}
AFTER = {"(Interro.)": "interr", "(Interro).": "interr", "(Imperative.)": "impv"}
LIGHT = re.compile(r"<d>(क|मा|हो)</d>[.,]*,? ?")
VERBS = {"क": "करबो", "मा": "मारबो", "हो": "होबो"}
VIDE = re.compile(r"vide <d>(.+?)</d>[.,]?")
# Here "vide" leads to another word of the same meaning, not to another form of the same word.
SYNONYMS = {"8:37", "12:10", "12:37", "18:16", "21:15", "23:30", "25:24", "26:20", "27:17", "27:52", "31:52", "31:56"}


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def read(name: str, delimiter: str = ",") -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        lines = list(csv.DictReader(stream, delimiter=delimiter, quoting=csv.QUOTE_NONE if delimiter == "\t" else 0))
    if broken := [item for item in lines if None in item or None in item.values()]:
        raise ValueError(f"{name}: too many or too few columns in {broken[0]}")
    return lines


def grouped(name: str) -> dict[str, list[dict]]:
    found: dict[str, list[dict]] = {}
    for item in read(name):
        found.setdefault(item["Entry"], []).append(item)
    return found


def tidy(text: str) -> str:
    """The printed meaning without its last stop or comma and its capital; two sentences become two meanings."""
    text = text.replace("&c.", "etc.").replace(" ?", "?").replace("'", "’").strip()
    text = text if text.endswith("etc.") else text.rstrip(" .,")
    parts = re.split(r"(?<=[a-z!?])\. (?=[A-Z])", text)
    return re.sub(r"\betc(?!\.)", "etc.", "; ".join(part[0].lower() + part[1:] for part in parts))


def word_class(gloss: str, headword: str) -> list[str]:
    """What the English meaning itself shows: "to …" for a verb in -bo or -bā, an article for a noun."""
    phrase = " " in headword
    if gloss.startswith("to ") and re.search("[बव][ोा]$", headword):
        return ["verb", "conjunct-verb"] if phrase else ["verb"]
    if re.match(r"(?:an?|the) (?!day before|fourth day|fifth day)", gloss):
        return ["noun"]
    return ["multiword-expression"] if phrase else []


def parse(body: str) -> dict:
    """An entry of the ordinary pattern."""
    item = {"lect": "", "tags": [], "light": "", "vide": "", "gloss": ""}
    if match := LIGHT.match(body):
        item["light"], body = VERBS[match[1]], body[match.end():]
    while match := LECT.match(body) or GRAMMAR.match(body):
        label, body = match[1].strip("("), body[match.end():]
        if label in TAGS:
            item["tags"] += TAGS[label].split()
        else:
            item["lect"] = {"Dung": "Dúng", "k.m": "k. m.", "k. m": "k. m.", "D. B": "D. B."}.get(label, label)
    for remark, tag in AFTER.items():
        if remark in body:
            body = body.replace(remark, "").strip(" ,.") + "."
            item["tags"].append(tag)
    if match := VIDE.fullmatch(body):
        item["vide"] = nfc(match[1])
    elif re.search(r"[<>()=]|--|\bvide\b", body) or not body:
        raise ValueError(f"no pattern for {body!r}; it needs a line in readings.csv")
    else:
        item["gloss"] = tidy(body)
    return item


def key_of(entry: str, sense: str = "") -> str:
    page, number = entry.split(":")
    return f"{SOURCE}:p{page}:e{number}" + (f":sense:{sense}" if sense not in ("", "1") else "")


def build() -> tuple[list[list[str]], list[list[str]], list[dict]]:
    corrections, readings = grouped("corrections.csv"), grouped("readings.csv")
    compounds = {item["Entry"]: item for item in read("compounds.csv")}
    links = {item["Entry_Key"]: item for item in read("links.csv")}
    candidates: dict[str, list[dict]] = {}
    for item in read("link_candidates.csv"):
        candidates.setdefault(item["Entry_Key"], []).append(item)
    entries, seen = [], set()
    for raw in read("entries.tsv", "\t"):
        entry, text = f"{raw['Page']}:{raw['Entry']}", nfc(raw["Text"])
        inside, body = re.search(r"<hw>(.*?)</hw> ?,? ?(.*)", text).groups()
        headword = " ".join(re.findall(r"<b>(.*?)</b>", inside)[::2])  # Nagari and DSAL's roman take turns
        for item in corrections.get(entry, []):
            typed, correct = nfc(item["Typed"]), nfc(item["Read"])
            before = headword if item["Part"] == "headword" else body
            if typed not in before:
                raise ValueError(f"{entry}: {typed!r} is not in {before!r}")
            if item["Part"] == "headword":
                headword = before.replace(typed, correct) if correct else ""
            else:
                body = before.replace(typed, correct)
        entries.append({"entry": entry, "text": text, "headword": headword, "body": body,
                        "senses": [], "status": "installed" if headword else "held", "remark": ""})
        seen.add(entry)
    for name in (corrections, readings, compounds):
        if unknown := set(name) - seen:
            raise ValueError(f"no such entries: {sorted(unknown)}")

    # Read every entry, by pattern or by hand.
    for item in entries:
        entry = item["entry"]
        if item["status"] == "held":
            item["remark"] = corrections[entry][0]["Reason"]
            continue
        if entry in readings:
            item["remark"] = "read by hand"
            for reading in readings[entry]:
                see, source = reading["See"], reading["Headword"] or item["headword"]
                item["senses"].append({
                    "sense": reading["Sense"], "lect": reading["Lect"],
                    "tags": reading["Tags"].split(), "gloss": reading["Gloss"], "headword": nfc(source),
                    "notes": reading["Notes"], "etymology": reading["Etymology"], "usage": reading["Usage"],
                    "variant": see if see and see[0] != "<" else "", "parent": see[1:] if see[:1] == "<" else ""})
        else:
            sense = parse(item["body"])
            headword = f"{item['headword']} {sense['light']}".strip()
            item["senses"].append({"sense": "", "lect": sense["lect"], "tags": sense["tags"], "gloss": sense["gloss"],
                                   "headword": headword, "notes": "", "etymology": "", "usage": "", "variant": "",
                                   "parent": "", "vide": sense["vide"]})

    # A cross-reference takes the meaning of its target; it is a variant when both are one language.
    by_word: dict[str, list[dict]] = {}
    for item in entries:
        by_word.setdefault(item["headword"], []).append(item)
    first = {item["entry"]: item["senses"][0] for item in entries if item["senses"]}
    for item in entries:
        for sense in item["senses"]:
            if target := sense.get("vide"):
                found = [other for word in {target, target.replace(" ", "")} for other in by_word.get(word, [])
                         if other["senses"] and not other["senses"][0].get("vide")]
                if len(found) != 1:
                    raise ValueError(f"{item['entry']}: vide {target!r} has {len(found)} targets")
                sense["variant"], other = found[0]["entry"], found[0]["senses"][0]
                sense["gloss"] = other["gloss"]
                sense["notes"] = f"The source says only “vide {target}” ({speak(other['headword'], '')})."
                item["remark"] = "cross-reference"
            if item["entry"] in SYNONYMS or sense["variant"] and LECTS[sense["lect"]][0] != LECTS[first[sense["variant"]]["lect"]][0]:
                sense["variant"] = ""  # a synonym, or a word of another language

    rows, usages, audit = [], [], []
    for item in entries:
        entry, keys, forms = item["entry"], [], []
        page, number = entry.split(":")
        parts = nfc(compounds[entry]["Parts"]) if entry in compounds else item["headword"]
        if parts.replace("|", "") != item["headword"]:
            raise ValueError(f"{entry}: {parts!r} is not {item['headword']!r}")
        for sense in item["senses"]:
            language, name = LECTS[sense["lect"]]
            key, headword = key_of(entry, sense["sense"]), sense["headword"]
            form = speak(headword, parts)
            tags = [tag for tag in sense["tags"] if tag != "-"]
            if not {"-", "adj", "adv", "conjunct-verb"} & set(sense["tags"]):
                tags += word_class(sense["gloss"], headword)
            link = links.get(key, {"Parameter_ID": "", "Borrowed_From": ""})
            etymon, donor = link["Parameter_ID"], ""
            if lender := link["Borrowed_From"]:  # a loan is no reflex: the entry moves to another column
                etymon, donor = "", f"id:{etymon}"
                tags += ["loanword", f"loan:{lender.rstrip('?')}"] + ["uncertain"] * lender.endswith("?")
            tags.append(dialect_tag(language, f"macalister-{name.lower()}", name))
            rows.append([
                language, etymon, form, sense["gloss"], headword, "", sense["notes"],
                f"{SOURCE}[p. {page}, entry {number}]", "", sense["etymology"], key,
                key_of(sense["variant"]) if sense["variant"] else "", donor,
                key_of(sense["parent"]) if sense["parent"] else "", " ".join(dict.fromkeys(tags))])
            if sense["usage"]:
                usages.append(["", key, "1", "usage", "text", sense["usage"], f"{SOURCE}[p. {page}, entry {number}]"])
            keys.append(key)
            forms.append(form)
        audit.append({
            "Entry": entry, "Status": item["status"], "Text": item["text"], "Headword": item["headword"],
            "Corrections": "; ".join(f"{c['Typed'].strip()} → {c['Read'] or '–'} ({c['Reason']})" for c in corrections.get(entry, [])),
            "Letters": letters(item["headword"].replace("-", " ")) if item["headword"] else "",
            "Forms": " | ".join(forms), "Dialects": " | ".join(LECTS[s["lect"]][1] for s in item["senses"]),
            "Glosses": " | ".join(s["gloss"] for s in item["senses"]),
            "Tags": " | ".join(" ".join(tag for tag in row[14].split() if not tag.startswith("dialect:")) for row in rows[len(rows) - len(keys):]),
            "Entry_Keys": " ".join(keys),
            "Link": " | ".join(describe(links[key]) for key in keys if key in links),
            "Other_Candidates": " | ".join(
                f"{found['Parameter_ID']} {found['Headword']}" for key in keys for found in candidates.get(key, [])
                if found["Parameter_ID"] != links.get(key, {}).get("Parameter_ID")),
            "Remark": item["remark"]})
    if unknown := set(links) - {row[10] for row in rows}:
        raise ValueError(f"links to missing rows: {sorted(unknown)}")
    return rows, usages, audit


def describe(link: dict) -> str:
    """The audit's line for a link: the entry, the word that shows it, and why a loan is one."""
    text = f"{link['Parameter_ID']}: {link['Same_Word']}"
    if lender := link["Borrowed_From"]:
        text += f" ({'probably a ' * lender.endswith('?')}loan from {lender.rstrip('?')}: {link['Why_Borrowed']})"
    return text


def speak(headword: str, parts: str) -> str:
    """The romanised form; ``parts`` is the headword with a bar between the parts of a compound."""
    plain = parts.replace("|", "")
    text = parts + headword[len(plain):] if plain and headword.startswith(plain) else headword
    return " ".join(romanise(word) for word in text.replace("-", " ").split())


def check(rows: list[list[str]], audit: list[dict]) -> None:
    keys = [row[10] for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("repeated Entry_Key")
    for row in rows:
        if len(row) != len(FIELDS) or not all(row[i] for i in (0, 2, 3, 4, 7, 10, 14)):
            raise ValueError(f"incomplete row {row}")
        if row[11] and row[11] not in keys or row[13] and row[13] not in keys:
            raise ValueError(f"dangling relation in {row}")
        if sum(map(bool, (row[1], row[11], row[12]))) > 1:
            raise ValueError(f"a word is inherited, borrowed or a variant (which takes the link of its main form): {row}")
        if row[12] and not re.fullmatch(r"id:\d+", row[12]):
            raise ValueError(f"a loan takes the main number of an entry, not a section: {row}")
        if any(value != nfc(value) or value != value.strip() for value in row):
            raise ValueError(f"not normalised: {row}")
    if sorted(keys) != sorted(key for item in audit for key in item["Entry_Keys"].split()):
        raise ValueError("audit and rows differ")


def write(path: Path, header: list[str] | None, lines) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        if header:
            writer.writerow(header)
        writer.writerows(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Import Macalister 1898")
    parser.add_argument("--install", action="store_true", help="write the source files, the audit, the manifest and the sample")
    arguments = parser.parse_args()
    rows, usages, audit = build()
    check(rows, audit)
    names = ("entries.tsv", "corrections.csv", "readings.csv", "compounds.csv", "links.csv", "link_candidates.csv")
    summary = {
        "source": SOURCE, "stem": STEM,
        "inputs": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in names},
        "source_records": len(audit), "installed_rows": len(rows), "usage_texts": len(usages),
        "records_by_status": dict(sorted(Counter(item["Status"] for item in audit).items())),
        "rows_by_language": dict(sorted(Counter(row[0] for row in rows).items())),
        "rows_by_dialect": dict(sorted(Counter(row[14].rsplit(":", 1)[1] for row in rows).items())),
        "corrected_headwords": sum(bool(item["Part"] == "headword" and item["Read"]) for item in read("corrections.csv")),
        "variant_rows": sum(bool(row[11]) for row in rows),
        "linked_rows": sum(bool(row[1] or row[12]) for row in rows), "loans": sum(bool(row[12]) for row in rows),
        "uncertain_rows": sum("uncertain" in row[14].split() for row in rows), "sample_seed": SEED,
    }
    if arguments.install:
        write(ROOT / f"data/other/forms/{STEM}.csv", None, rows)
        write(ROOT / f"data/other/entry_texts/{STEM}.csv",
              ["Form_ID", "Entry_Key", "Position", "Kind", "Format", "Content", "Source"], usages)
        write(HERE / "audit.csv", AUDIT, ([item[name] for name in AUDIT] for item in audit))
        text_of = {key: item["Text"] for item in audit for key in item["Entry_Keys"].split()}
        picked = sorted(random.Random(SEED).sample(range(len(rows)), 40))
        write(HERE / "sample.csv", ["Entry_Key", "Text", "Language_ID", "Form", "Gloss", "Native", "Notes", "Etymology", "Tags"],
              ([rows[i][10], text_of[rows[i][10]], *(rows[i][j] for j in (0, 2, 3, 4, 6, 9, 14))] for i in picked))
        (HERE / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
