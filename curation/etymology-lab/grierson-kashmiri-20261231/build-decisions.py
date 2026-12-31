"""Link Grierson's words to the entries of Turner's Comparative Dictionary that quote them.

Turner took his Kashmiri words from Grierson's dictionary (his "Grierson KD"), so nothing is decided here: the
package's cdial-links.csv says which entry of Grierson each of Turner's words is, and the word gets the parent and the
kind of link that Turner's own word has in the compiled graph.

    uv run python curation/etymology-lab/grierson-kashmiri-20261231/build-decisions.py
    make check-pass DECISIONS=curation/etymology-lab/grierson-kashmiri-20261231/decisions.json PASS=turner
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PACKAGE = ROOT / "data/other/forms/raw_data/grierson_kashmiri_1932"
sys.path.insert(0, str(PACKAGE))

from cdial import spelling  # noqa: E402

RECORD = ("ID", "Language_ID", "Form", "Gloss", "Source", "Tags")
# Turner has the word in several places of one article, and its spelling does not decide between them
CHOSEN = {
    "p94:e1": ("6659-2", "the lunar day is Turner's second form"),
    "p94:e3": ("9223-4", "Turner finds his fourth form the more probable"),
    "p150:e1": ("6680-3", "biyis, which he has beside it, is the dative"),
    "p526:e3": ("10917", "he leaves open whether it belongs to his sixth or his eighth form"),
    "p526:e6": ("10917", "he leaves open whether it belongs to his sixth or his ninth form"),
    "p1022:e7": ("5994", "the nominative; trĕn is an oblique case"),
}


def table(path):
    with path.open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def main():
    linked = defaultdict(list)
    for line in table(PACKAGE / "cdial-links.csv"):
        if line["Status"] == "linked":
            linked[line["Entry_Key"]].append(line)
    ours, turner, form = {}, {}, {}
    for line in table(ROOT / "data/form-identities.csv"):
        if line["Status"] == "active" and line["Language_ID"] == "K":
            if line["Source_Key"] in linked:
                ours[line["Source_Key"]], form[line["Source_Key"]] = line["Form_ID"], line["Original"]
            elif line["Legacy_ID"].startswith("0-"):                          # its line in data/cdial/cdial.csv
                turner[line["Legacy_ID"][2:]] = line["Form_ID"]
    assert set(ours) == set(linked), sorted(set(linked) - set(ours))[:5]
    children = set(turner.values()) | set(ours.values())
    edges = defaultdict(list)
    for edge in table(ROOT / "cldf/edges.csv"):
        if edge["Child_ID"] in children and edge["Rank"] == "1":
            edges[edge["Child_ID"]].append((edge["Kind"], edge["Parent_ID"]))
    wanted = set(ours.values())
    records = {line["ID"]: {name: line[name] for name in RECORD}
               for line in table(ROOT / "cldf/forms.csv") if line["ID"] in wanted}

    accepted, held = [], []
    for key, lines in linked.items():
        same = [line for line in lines if spelling(line["Form"]) == spelling(form[key])] or lines
        origins = {origin for line in same for origin in edges[turner[line["Line"]]]}
        chosen, why = CHOSEN.get(key.split(":", 1)[1], ("", ""))
        if chosen:
            origins = {origin for origin in origins if origin[1] == chosen}
        record = records[ours[key]]
        if len(origins) != 1:
            held.append({"record": record, "reason": "Turner has the word in several places of one article",
                         "origins": [[line["CDIAL"], line["Form"], line["Gloss"], edges[turner[line["Line"]]]] for line in lines]})
            continue
        (kind, parent), = origins
        assert kind in ("reflex", "borrowed"), (key, kind)
        words = "; ".join(dict.fromkeys(f"{line['Form']} “{line['Gloss']}”" if line["Gloss"] else line["Form"] for line in same))
        reasons = "; ".join(dict.fromkeys(line["Reason"] for line in same)) + (f"; {why}" if why else "")
        accepted.append({
            "record": record, "parent": parent, "kind": kind,
            "citation": ";".join(f"CDIAL[{number}]" for number in dict.fromkeys(line["CDIAL"] for line in same)),
            "evidence": f"Turner quotes the word from this dictionary: {words} ({reasons})."})
    (HERE / "decisions.json").write_text(
        json.dumps({"accepted": accepted, "held": held}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(len(accepted), "accepted", Counter(item["kind"] for item in accepted), len(held), "held")


if __name__ == "__main__":
    main()
