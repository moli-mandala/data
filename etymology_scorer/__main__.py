"""The commands; README.md says more.

    python -m etymology_scorer setup H Or           fetch the model, read the tables, work out the expected forms
    python -m etymology_scorer score words.csv out.csv
    python -m etymology_scorer accuracy             how often the scorer is right on today's tables"""
from __future__ import annotations

import argparse
import csv
import functools
from collections import defaultdict
from pathlib import Path

from . import accuracy, expected, lexicon, loans
from .endings import is_verb
from .meanings import CACHE, Meanings, fetch_model
from .scorer import Result, Scorer, Vote

WANTED = ("Language_ID", "Form", "Gloss")
ANSWER = ("P", "Etymon_ID", "Headword", "Meaning", "Kind", "Sounds", "Others", "Evidence", "Open_Words")


def scorer(tables: Path) -> Scorer:
    words = lexicon.load(tables)
    # One language at a time, because its expected forms take some 300 MB.
    return Scorer(words, Meanings(), functools.lru_cache(maxsize=1)(lambda language: expected.load(language, words)))


def quoted(form: str, gloss: str) -> str:
    return f"{form} '{gloss if len(gloss) <= 60 else gloss[:59] + '…'}'"


def known(votes: list[Vote]) -> str:
    return "; ".join(f"{word.language} {quoted(word.form, word.gloss)} ({word.source})" for *_, word in votes)


def answer(of: Scorer, form: str, verb: bool, result: Result) -> dict[str, str]:
    """The cells that one word gets in the table of answers."""
    entries = of.lexicon.entries
    near = [vote for vote in result.open_words if vote.weight >= .02][:3]
    if not result.families:
        return {"P": "0.00", "Open_Words": known(near)}
    p, (best, *_) = result.families[0]
    if entries[best].language in (lexicon.OLD, "Sk"):
        kind, sounds = loans.judge(entries[best].form, form, verb)
    else:
        kind, sounds = "borrowed", (f"{best} is {entries[best].language}",)
    return {
        "P": f"{p:.2f}", "Etymon_ID": best, "Headword": entries[best].form, "Meaning": entries[best].gloss,
        "Kind": kind, "Sounds": "; ".join(sounds),
        "Others": "; ".join(f"{other} {quoted(entries[other].form, entries[other].gloss)} {p:.2f}"
                            for p, (other, *_) in result.families[1:5] if p >= .02),
        "Evidence": known(result.votes.get(best, [])[:5]), "Open_Words": known(near),
    }


def score(of: Scorer, source: Path, target: Path) -> None:
    with source.open(encoding="utf-8-sig", newline="") as file:
        words = list(csv.DictReader(file))
    if missing := [column for column in WANTED if words and column not in words[0]]:
        raise SystemExit(f"{source} has no column {', '.join(missing)}")
    if unknown := {word["Language_ID"] for word in words} - of.lexicon.clade.keys():
        raise SystemExit(f"{source}: cldf/languages.csv has no language {', '.join(sorted(unknown))}")
    by_language = defaultdict(list)
    for word in words:
        by_language[word["Language_ID"]].append((word, is_verb(word["Gloss"], word.get("Tags") or "")))
    for language, of_language in by_language.items():
        of.prepare([(language, word["Form"], word["Gloss"], verb) for word, verb in of_language])
        for word, verb in of_language:
            itself = word.get("ID")
            result = of.score(language, word["Form"], word["Gloss"], verb, lambda other: other.id == itself)
            word.update(answer(of, word["Form"], verb, result))
        print(f"{language}: {len(of_language):,} words, "
              f"{sum(float(word['P']) >= .75 for word, _ in of_language):,} with P from 0.75", flush=True)
    with target.open("w", encoding="utf-8", newline="") as file:
        columns = list(dict.fromkeys([*(words[0] if words else WANTED), *ANSWER]))
        writer = csv.DictWriter(file, columns, lineterminator="\n", restval="")
        writer.writeheader()
        writer.writerows(words)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m etymology_scorer", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", type=Path, default=lexicon.ROOT / "cldf", help="the folder of the compiled tables")
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("setup", help="fetch the model and fill the cache")
    setup.add_argument("languages", nargs="*", metavar="LANGUAGE_ID")
    scoring = commands.add_parser("score", help="propose origins for a list of words")
    scoring.add_argument("words", type=Path, help="a CSV file with the columns Language_ID, Form, Gloss; ID and Tags may be there")
    scoring.add_argument("answers", type=Path, help="the file to write")
    testing = commands.add_parser("accuracy", help="hide known words and score them again")
    testing.add_argument("--languages", nargs="+", default=accuracy.LANGUAGES, metavar="LANGUAGE_ID")
    testing.add_argument("--size", type=int, default=250, help="words of each kind for each language")
    options = parser.parse_args()

    if options.command == "setup":
        print("model:", fetch_model())
        words = lexicon.load(options.tables)
        print(f"cache: {CACHE}\n{len(words.words):,} words and {len(words.entries):,} origins")
        for language in options.languages:
            print(f"{language}: {len(expected.load(language, words)):,} expected forms", flush=True)
        return
    of = scorer(options.tables)
    if options.command == "score":
        score(of, options.words, options.answers)
    else:
        found = accuracy.answers(of, options.languages, options.size)
        print(accuracy.report(found, accuracy.of_loans(options.tables, of.lexicon)))
    of.meanings.save()


if __name__ == "__main__":
    main()
