#!/usr/bin/env python3
"""Proto-Indo-Iranian parents for the Proto-Iranian layer.

The decisions are the hand-made tables beside this script:

* ``etyma.csv``     one Proto-Indo-Iranian etymon per row: its form, the Proto-Iranian entries and
                    the Indo-Aryan entries that descend from it, and where the form is printed;
* ``doubtful.csv``  Proto-Iranian entries whose Indo-Aryan comparison was not accepted, with the
                    reason, and the etymon under which the link is still kept as a second proposal;
* ``derived.csv``   Proto-Indo-Iranian verbs and nouns already in Jambu that are formed from a root,
                    and the Indo-Aryan entry where that word is what joins the root to it;
* ``pages.csv``     every cited English Wiktionary page with its revision and the printed line.

Usage, from the root of the data repository::

    uv run python data/other/params/raw_data/piir_links_2026/build.py            # check only
    uv run python data/other/params/raw_data/piir_links_2026/build.py --install  # write the files

``--install`` writes the etyma, their entry texts, the audit, and the links in the etymology sidecar
of each child. A second run changes nothing.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
import etymology_assignments as overlay  # noqa: E402

STEM = "20261231-piir-links"
PARAMS = ROOT / "data/other/params"
TEXTS = ROOT / "data/other/entry_texts"
CHEUNG, ESIJA, WIKT = "20261025-cheung-ediv", "20261025-esija", "20260827-wiktionary-piir"
PAGE_KEY = "wiktionary-20261201"
FICK_KEY = "fick1890vwis"
AUDIT = HERE / "audit.csv"

#: Links that equal spelling alone had made. CDIAL 1 ``a-`` is the pronoun ‘this’, not the negative
#: prefix *a- or the verbal augment *Há-; 7030 ``nas²`` is the pronoun ‘us’, not ‘nose’; and 12341
#: *śarva is a horned animal, not the god Śarva.
WRONG = {("1", "wiir-5558423"), ("1", "wiir-5653536"), ("7030", "wiir-6146167"), ("12341", "wiir-6101335")}

BASES = ("existing", "printed", "esija", "cheung", "related", "fick", "editorial")
WORKS = {
    "mayrhofer1992ewaia": "Mayrhofer, EWAia", "lubotsky2011iail": "Lubotsky 2011",
    "rix2001liv": "LIV", "dunkel2014lipp": "Dunkel 2014", "lubotsky1999substratum": "Lubotsky 1999",
    "mallory2006oipiew": "Mallory and Adams 2006",
}


# ------------------------------------------------------------------------------------ input


def table(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def params(stem: str) -> dict[str, dict[str, str]]:
    with (PARAMS / f"{stem}.csv").open(encoding="utf-8", newline="") as handle:
        return {r[0]: dict(zip(("ID", "Language", "Form", "Gloss", "Source"), r)) for r in csv.reader(handle)}


def split(cell: str, sep: str = " ; ") -> list[str]:
    return [part.strip() for part in cell.split(sep) if part.strip()]


def pairs(cell: str) -> list[tuple[str, str]]:
    return [tuple(part.split("|", 1)) for part in split(cell)]  # type: ignore[misc]


class Tables:
    def __init__(self) -> None:
        self.etyma = table(HERE / "etyma.csv")
        self.doubtful = table(HERE / "doubtful.csv")
        self.derived = table(HERE / "derived.csv")
        self.pages = {(p["Title"], p["Etymology"], p["Form"]): p for p in table(HERE / "pages.csv")}
        self.cheung, self.esija, self.wiktionary = params(CHEUNG), params(ESIJA), params(WIKT)
        self.iranian = {**self.cheung, **self.esija}
        self.by_key = {e["Key"]: e for e in self.etyma}
        self.pie = self._cheung_pie()

    def _cheung_pie(self) -> dict[str, str]:
        """Cheung's Proto-Indo-European root, where Cheung prints one without a question mark."""
        found: dict[str, str] = {}
        for row in table(TEXTS / f"{CHEUNG}.csv"):
            match = re.match(r"\*\*PIE:\*\* _\\\*([^_?]+)_(?! ?\?)", row["Content"])
            if match and "?" not in row["Content"][: match.end() + 60].split("◊")[0]:
                found.setdefault(row["Form_ID"], match.group(1).replace("\\*", "*"))
        return found

    def page_citation(self, tag: str, form: str) -> str:
        title, _, section = tag.partition("#")
        page = self.pages[title, section, form]
        middle = f", etymology {section}" if section else ""
        return f"{PAGE_KEY}[{title}{middle}, revision {page['Revision']}]"

    def verb_page(self, node: str) -> str:
        return f"Reconstruction:Proto-Indo-Iranian/{self.wiktionary[node]['Form']}"

    def problems(self) -> list[str]:
        out: list[str] = []
        seen: Counter[str] = Counter()
        for e in self.etyma:
            key = e["Key"]
            if e["Basis"] not in BASES:
                out.append(f"{key}: unknown basis {e['Basis']!r}")
            if e["Basis"] == "existing":
                node = self.wiktionary.get(key)
                if node is None or node["Form"] != e["Form"]:
                    out.append(f"{key}: not the installed node {e['Form']}")
            elif not re.fullmatch(r"piir-\d{3}", key):
                out.append(f"{key}: malformed key")
            if unicodedata.normalize("NFC", e["Form"]) != e["Form"] or "*" in e["Form"]:
                out.append(f"{key}: form not in the notation of the table")
            if not e["Gloss"] or not e["Proto_Iranian"]:
                out.append(f"{key}: no gloss or no Proto-Iranian entry")
            for child in split(e["Proto_Iranian"], ";"):
                seen[child] += 1
                if child not in self.iranian:
                    out.append(f"{key}: unknown Proto-Iranian entry {child}")
            for tag, form in pairs(e["Printed"]) + [p for p in pairs(e["Related"]) if p[0] not in self.wiktionary]:
                title, _, section = tag.partition("#")
                page = self.pages.get((title, section, form))
                if page is None:
                    out.append(f"{key}: no record of page {tag} for {form}")
                elif f"*{form.rstrip('-')}" not in unicodedata.normalize("NFC", page["Excerpt"]):
                    out.append(f"{key}: {form} is not in the recorded line of {tag}")
        for d in self.doubtful:
            seen[d["Proto_Iranian"]] += 1
            if d["Proto_Iranian"] not in self.iranian or not d["Reason"]:
                out.append(f"doubtful {d['Proto_Iranian']}: unknown entry or no reason")
            if d["Also_Proposed"] and d["Also_Proposed"] not in self.by_key and d["Also_Proposed"] not in self.wiktionary:
                out.append(f"doubtful {d['Proto_Iranian']}: unknown etymon {d['Also_Proposed']}")
        out += [f"{child} is decided {n} times" for child, n in seen.items() if n > 1]
        if len(self.by_key) != len(self.etyma):
            out.append("an etymon key is used twice")
        for d in self.derived:
            if d["Child"] not in self.wiktionary or d["Root"] not in self.by_key or d["Child"] == d["Root"]:
                out.append(f"derived {d['Child']} -> {d['Root']}: unknown node")
            elif (self.verb_page(d["Child"]), "", "") not in self.pages:
                out.append(f"derived {d['Child']}: no record of its page")
            elif d["Indo_Aryan"] and self.by_key[d["Root"]]["Indo_Aryan"]:
                out.append(f"derived {d['Child']}: its root has an Indo-Aryan entry of its own")
        return out


# ------------------------------------------------------------------------------------ prose


def star(form: str) -> str:
    return "\\*" + re.sub(r"([_*\[\]])", r"\\\1", form.strip().lstrip("*"))


def dash(text: str) -> str:
    return re.sub(r"(?<=\d)-(?=\d)", "–", text)


def italic(text: str) -> str:
    """``tu, tavás- ‘strong’`` → ``*tu*, *tavás-* ‘strong’``: glosses and brackets stay upright."""
    parts = re.split(r"(‘[^’]*’|\([^)]*\)|, )", text)
    out = []
    for part in parts:
        core = part.strip()
        if not core or part.startswith(("‘", "(")) or part == ", ":
            out.append(part)
        else:
            lead, trail = part[: len(part) - len(part.lstrip())], part[len(part.rstrip()):]
            out.append(f"{lead}*{core.replace('*', chr(92) + '*')}*{trail}")
    return "".join(out)


def listed(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def page_label(tag: str) -> str:
    title, _, section = tag.partition("#")
    match = re.fullmatch(r"Reconstruction:([^/]+)/(.+)", title)
    label = f"{match.group(1)} {star(match.group(2))}" if match else title
    return label + (f", etymology {section}" if section else "")


def work_label(citation: str) -> str:
    key, locator = re.fullmatch(r"([^\[]+)\[(.*)\]", citation).groups()  # type: ignore[union-attr]
    volume = re.match(r"vol\. (\d), (.*)", locator)
    name = WORKS[key]
    return dash(f"{name} {volume.group(1)}, {volume.group(2)}" if volume else f"{name}, {locator}")


def bare(form: str) -> str:
    """Form without accent and final hyphen, to tell an accent difference from a real one."""
    text = unicodedata.normalize("NFD", form.rstrip("-"))
    return unicodedata.normalize("NFC", re.sub(r"(?<=[aiuāīūr\u0304\u0325])\u0301", "", text))


def esija_notation(form: str, printed: list[str]) -> str:
    """What the reader must know to match ESIJa's older notation with the form of the node."""
    plain = unicodedata.normalize("NFD", "".join(printed)).replace("\u0301", "")
    lost = re.match(r"(b|d|g|ǰ|ȷ́)ʰ", form) and not re.match(r"\*?\(?(b|d|g|ǰ|ȷ)\)?\(?h", plain)
    notes = ["without laryngeals"] if "H" in form and "H" not in plain else []
    notes += ["with the first aspirate already lost"] if lost else []
    return f" ({' and '.join(notes)})" if notes else ""


def entry_text(t: Tables, e: dict[str, str]) -> str:
    children = split(e["Proto_Iranian"], ";")
    roots, lemmata = [c for c in children if c in t.cheung], [c for c in children if c in t.esija]
    iranian = [f"{star(t.cheung[c]['Form'])} (Cheung 2007, {locator(t.cheung[c])})" for c in roots]
    iranian += [f"{star(t.esija[c]['Form'])} (ESIJa {re.sub(r'^vol. ', '', locator(t.esija[c]))})" for c in lemmata]
    out = [f"**Proto-Indo-Iranian {star(e['Form'])}** ‘{e['Gloss']}’. "
           f"Joins Proto-Iranian {listed(iranian)} with Sanskrit {italic(e['Sanskrit'])}."]
    if len(roots) == 1 and roots[0] in t.pie:
        out.append(f"From Proto-Indo-European {star(t.pie[roots[0]])} (Cheung).")
    printed, related = pairs(e["Printed"]), pairs(e["Related"])
    esija = [form for _, form in pairs(e["ESIJa"])]
    esija = list(dict.fromkeys(esija))
    if e["Basis"] == "printed":
        tag, form = printed[0]
        how = "Printed" if bare(form) == form.rstrip("-") or form == e["Form"] else "Printed with an accent"
        credit = [work_label(c) for c in split(e["Credits"], ";")]
        out.append(f"{how} as {star(form)} in English Wiktionary (s.v. {page_label(tag)})"
                   + (f", which credits {listed(credit)}" if credit else "") + ".")
        if esija:
            out.append(f"ESIJa writes {listed([star(f) for f in esija])}.")
    elif e["Basis"] == "esija":
        out.append(f"ESIJa reconstructs Aryan {listed([star(f) for f in esija])}{esija_notation(e['Form'], esija)}.")
    elif e["Basis"] == "cheung":
        page, form = pairs(e["Cheung"])[0]
        rewritten = "" if form.rstrip("-") == e["Form"].rstrip("-") else ", rewritten here in Jambu's notation"
        out.append(f"Cheung ({page}) gives Indo-Iranian {star(form)}{rewritten}.")
    elif e["Basis"] == "fick":
        page, form = pairs(e["Fick"])[0]
        out.append(f"Fick (1890, {page}) reconstructs Aryan *{form}*, rewritten here in Jambu's notation.")
    elif e["Basis"] == "editorial":
        out.append("No printed Proto-Indo-Iranian form was found: this one is Jambu's own, built from the "
                   "Iranian and Sanskrit roots named here.")
    if e["Cheung"] and e["Basis"] != "cheung":
        page, form = pairs(e["Cheung"])[0]
        out.append(f"Cheung ({page}) gives Indo-Iranian {star(form)}.")
    installed = [(k, f) for k, f in related if k in t.wiktionary]
    elsewhere = [(k, f) for k, f in related if k not in t.wiktionary]
    if installed and e["Basis"] in ("esija", "cheung", "related"):
        words = [star(f) for _, f in installed[:3]]
        out.append(("The root of " if e["Basis"] == "related" else "Compare ") + listed(words)
                   + (", reconstructed in English Wiktionary." if e["Basis"] == "related" else " (English Wiktionary)."))
    elif elsewhere and e["Basis"] in ("esija", "cheung", "related"):
        tag, form = elsewhere[0]
        if form.endswith("-") and "-" not in form[:-1]:  # the same root in another shape
            out.append(f"English Wiktionary (s.v. {page_label(tag)}) prints {star(form)}.")
        elif e["Basis"] == "related":
            out.append(f"The root of {star(form)}, printed in English Wiktionary (s.v. {page_label(tag)}).")
        else:
            out.append(f"Compare {star(form)} (English Wiktionary, s.v. {page_label(tag)}).")
    if e["Remark"]:
        out.append(e["Remark"])
    return " ".join(out)


# -------------------------------------------------------------------------------- citations


def locator(row: dict[str, str]) -> str:
    return re.search(r"\[(.*)\]", row["Source"]).group(1)  # type: ignore[union-attr]


def comparanda(t: Tables, e: dict[str, str]) -> list[str]:
    """Where the Iranian and the Sanskrit side are compared: Cheung and ESIJa, by page."""
    cheung = [t.cheung[c]["Source"] for c in split(e["Proto_Iranian"], ";") if c in t.cheung]
    esija = [t.esija[c]["Source"] for c in split(e["Proto_Iranian"], ";") if c in t.esija]
    if e["Equation"] == "esija":
        return esija
    if e["Equation"] == "wiktionary":
        return [t.page_citation(*p) for p in pairs(e["Printed"])[:1]]
    return list(dict.fromkeys(cheung + esija))


def form_sources(t: Tables, e: dict[str, str]) -> list[str]:
    """Citations of the reconstruction, the one that gives the form first."""
    esija = [t.esija[i]["Source"] for i, _ in pairs(e["ESIJa"])]
    pages = [t.page_citation(*p) for p in pairs(e["Printed"])]
    pages += [t.page_citation(*p) for p in pairs(e["Related"]) if p[0] not in t.wiktionary]
    titles = {tag for tag, _ in pairs(e["Printed"])}
    installed = [c for i, _ in pairs(e["Related"]) if i in t.wiktionary and t.verb_page(i) not in titles
                 for c in split(t.wiktionary[i]["Source"], ";") if c.startswith("wiktionary-piir[")]
    fick = [f"{FICK_KEY}[vol. 1, {page}]" for page, _ in pairs(e["Fick"])]
    credits = split(e["Credits"], ";")
    cheung = [f"cheung2007ediv[{page}]" for page, _ in pairs(e["Cheung"])]
    first = {"printed": pages[:1], "esija": esija, "cheung": cheung,
             "related": installed + pages, "fick": fick}.get(e["Basis"], [])
    cheung += [t.cheung[c]["Source"] for c in split(e["Proto_Iranian"], ";") if c in t.cheung]
    return list(dict.fromkeys(first + credits + pages + installed + esija + cheung + fick))


# ------------------------------------------------------------------------------------ links


def durable_ids(registry: Path) -> dict[str, str]:
    """Legacy id → durable id, for the nodes that the registry already knows."""
    with registry.open(encoding="utf-8", newline="") as handle:
        first = handle.readline()
        if not first.startswith("Form_ID"):
            raise SystemExit(f"{registry} is not the identity registry (a Git LFS pointer?): fetch it or pass --registry")
        handle.seek(0)
        return {r["Legacy_ID"]: r["Form_ID"] for r in csv.DictReader(handle) if r["Status"] == "active"}


def wanted_links(t: Tables) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    def add(child: str, parent: str, kind: str, rank: str, source: list[str], note: str) -> None:
        rows.append(dict(Form_ID=child, Etymon_ID=parent, Kind=kind, Rank=rank, Status="accepted",
                         Source=";".join(source), Notes=note, Pos=""))

    for e in t.etyma:
        for child in split(e["Proto_Iranian"], ";"):
            own = [] if e["Equation"] else [t.iranian[child]["Source"]]
            add(child, e["Key"], "reflex", "1", own or comparanda(t, e), "Proto-Indo-Iranian parent of a Proto-Iranian form")
        for child in split(e["Indo_Aryan"], ";"):
            add(child.split("=")[0], e["Key"], "reflex", "1", comparanda(t, e), "cognate of a Proto-Iranian form")
    for d in t.doubtful:
        if d["Also_Proposed"]:
            add(d["Proto_Iranian"], d["Also_Proposed"], "reflex", "2", [t.iranian[d["Proto_Iranian"]]["Source"]], d["Reason"])
    for d in t.derived:
        add(d["Child"], d["Root"], "derived", "1", [t.page_citation(t.verb_page(d["Child"]), "")], "")
        for child in split(d["Indo_Aryan"], ";"):
            add(child, d["Child"], "reflex", "1", comparanda(t, t.by_key[d["Root"]]), "cognate of a Proto-Iranian form")
    return rows


def merge_links(t: Tables, registry: Path) -> tuple[list[dict[str, str]], Counter[str]]:
    """The complete overlay with this pass's rows in it. Rows of other sources keep their place."""
    durable = durable_ids(registry)
    legacy = {v: k for k, v in durable.items()}
    name = lambda i: legacy.get(i, i)  # noqa: E731
    rows, count = overlay.read_assignments(), Counter()
    wanted = {(name(r["Form_ID"]), name(r["Etymon_ID"]), r["Kind"]): r for r in wanted_links(t)}
    if len(wanted) != len(wanted_links(t)):
        raise SystemExit("two links of this pass join the same pair")
    parents = {k[0]: k[1] for k, r in wanted.items() if r["Rank"] == "1" and r["Kind"] == "reflex"}
    kept: list[dict[str, str]] = []
    done: set[tuple[str, str]] = set()
    for row in rows:
        child, parent = name(row["Form_ID"]), name(row["Etymon_ID"])
        if (child, parent) in WRONG:
            count["wrong link removed"] += 1
            continue
        if (child, parent) in done:
            count["repeated proposal removed"] += 1
            continue
        new = wanted.pop((child, parent, row["Kind"]), None)
        if new:
            done.add((child, parent))
        if new and row["Status"] == "accepted":
            if row["Rank"] == new["Rank"]:
                count["already linked"] += 1
            else:
                # Keep the works that the proposal cites, but not its page key, which marks the rows that
                # the importer may drop. That layer cites ESIJa without the volume.
                cited = [c.replace("[vol. 1, ", "[").replace("[vol. 2, ", "[").replace("[vol. 3, ", "[")
                         for c in split(new["Source"], ";")]
                works = [c for c in split(row["Source"], ";")
                         if not c.startswith("wiktionary-piir[") and c not in cited]
                row.update(Rank=new["Rank"], Source=";".join(split(new["Source"], ";") + works),
                           Notes=new["Notes"])
                count["second proposal accepted"] += 1
        elif (row["Kind"] != "derived" and row["Kind"] != "component" and row["Rank"] == "1"
              and row["Status"] == "accepted" and child in parents):
            raise SystemExit(f"{child} already has the accepted parent {parent}, not {parents[child]}")
        kept.append(row)
    for (child, parent, _), new in wanted.items():
        new = dict(new, Form_ID=durable.get(child, child), Etymon_ID=durable.get(parent, parent))
        kept.append(overlay.AssignmentRow(new))
        count[f"new {new['Kind']} link, rank {new['Rank']}"] += 1
    return kept, count


# ------------------------------------------------------------------------------------ audit


def audit_rows(t: Tables) -> list[dict[str, str]]:
    linked = {c: e for e in t.etyma for c in split(e["Proto_Iranian"], ";")}
    doubt = {d["Proto_Iranian"]: d for d in t.doubtful}
    out = []
    for key, row in t.iranian.items():
        e, d = linked.get(key), doubt.get(key)
        base = dict(Proto_Iranian=key, Form=row["Form"], Gloss=row["Gloss"], Source=row["Source"])
        if e:
            out.append(dict(base, Decision="linked", Etymon=e["Key"], Etymon_Form=e["Form"], Basis=e["Basis"],
                            Compared_With=e["Sanskrit"], Reason=e["Remark"].replace("*", "").replace("\\", "*")))
        elif d:
            also = d["Also_Proposed"]
            form = (t.by_key.get(also) or t.wiktionary.get(also) or {}).get("Form", "")
            out.append(dict(base, Decision="second proposal" if also else "doubtful", Etymon=also, Etymon_Form=form,
                            Basis="", Compared_With=d["Compared_With"], Reason=d["Reason"]))
        else:
            who = "Cheung" if key in t.cheung else "ESIJa"
            out.append(dict(base, Decision="no cognate", Etymon="", Etymon_Form="", Basis="", Compared_With="",
                            Reason=f"{who} names no Indo-Aryan cognate."))
    return out


# ----------------------------------------------------------------------------------- output


def new_etyma(t: Tables) -> list[dict[str, str]]:
    return [e for e in t.etyma if e["Basis"] != "existing"]


def node_rows(t: Tables) -> list[list[str]]:
    return [[e["Key"], "Indo-ir", e["Form"], e["Gloss"], ";".join(form_sources(t, e))] for e in new_etyma(t)]


def text_rows(t: Tables) -> list[dict[str, str]]:
    return [dict(Form_ID=e["Key"], Position="1", Kind="etymology", Format="markdown", Content=entry_text(t, e),
                 Source=";".join(form_sources(t, e))) for e in new_etyma(t)]


def write_table(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--install", action="store_true", help="write the etyma, texts, links and audit")
    parser.add_argument("--registry", type=Path, default=overlay.REGISTRY, help="identity registry to resolve ids with")
    args = parser.parse_args()
    t = Tables()
    problems = t.problems()
    for problem in problems:
        print(problem)
    if problems:
        return 1
    new = new_etyma(t)
    audit = audit_rows(t)
    links, count = merge_links(t, args.registry)
    print(f"{len(t.etyma)} etyma: {len(new)} new, {len(t.etyma) - len(new)} already in Jambu")
    print("new forms by basis:", dict(Counter(e["Basis"] for e in new)))
    print(f"{len(audit)} Proto-Iranian entries:", dict(Counter(a["Decision"] for a in audit)))
    print("links:", dict(count))
    if not args.install:
        return 0
    with (PARAMS / f"{STEM}.csv").open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(node_rows(t))
    write_table(TEXTS / f"{STEM}.csv", text_rows(t))
    write_table(AUDIT, audit)
    overlay.write_assignments(links, overlay.SidecarResolver(registry_path=args.registry))
    return 0


if __name__ == "__main__":
    sys.exit(main())
