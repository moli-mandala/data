"""Correct the typing errors in DSAL's text.

Errors that a rule can name are repaired everywhere (``by_rule``). The others stand in ``corrections.csv``, each with its place,
what is replaced, how many times it stands in the article at that moment, and the reason. They apply in the order of the file,
after the rules. "So in the printing of 1995" means that the scan of the 2nd edition has the corrected reading.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from extract import divide
from letters import compose

HERE = Path(__file__).parent
CORRECTIONS = HERE / "corrections.csv"
NUMBER = 2307

# Words that are not Sanskrit and have ন্ড, ন্ঠ or ন্ট in the book. DSAL types these letters for ণ্ড, ণ্ঠ, ণ্ট too.
DENTAL = set(compose("""
    আন্ডা আন্ডাবাচ্চা আন্ডিল ইংল্যান্ড ইংল্যান্ডীয় ইংল্যান্ডের এজেন্ট এন্ডা এন্ডায় এন্ডি ওয়ারেন্ট কন্ট্রাক্টর
    কন্ট্রাক্টার কন্ট্রোল কম্পাউন্ডার ক্যালেন্ডার খান্ডার খান্ডারনি খান্ডারি গন্ডগোল গন্ডা গন্ডার গন্ডায়
    গন্ডেপিন্ডে গভর্নমেন্ট গুন্ডা গুন্ডামি ঘুন্টি ঝান্ডা ঝাড়লন্ঠন ঝিন্টি টেন্ডাই ট্যান্ডাই ঠান্ডা ঠান্ডায় ডান্ডা
    ডান্ডি পাউন্ড পার্লামেন্ট পিন্ডারি পিন্ডি পেটেন্ট পেন্টলুন পেন্টালুন পেন্ডুলাম প্যান্ট প্যান্টালুন প্যান্ডাল
    প্যান্ডেল প্রিন্টার ফউন্টেন ফাউন্টেন ফোমেন্ট বাউন্ডুলে বান্ডিল ব্যান্ড ব্র্যান্ডি ভেন্ডার মন্ডা মাথামুন্ডু
    মুন্ডু মেন্ডাই ম্যাজেন্টা ম্যান্ডাই রান্ডী লন্ঠন লন্ডভন্ড লিয়েন্ডারের সার্জেন্ট সেকেন্ড সেকেন্ডে হন্টন
    হাফপ্যান্ট হুন্ডি হ্যান্ডনোট
""").split())
RULES = [(compose(old), compose(new)) for old, new in (
    ("পক্ক", "পক্ব"), ("সমম্ব", "সমন্ব"), ("লক্ষী", "লক্ষ্মী"), ("কাঙ্খ", "কাঙ্ক্ষ"), ("গ্রস্হ", "গ্রস্ত"), ("স্হ", "স্থ"), ("ন্হ", "ন্থ"),
    ("ন্ক", "ঙ্ক"), ("সম্ন", "সম্ম"), ("ম্নন্য", "ম্মন্য"), ("চৌর্যোম্নাদ", "চৌর্যোন্মাদ"))]
HISS = "হিস্হিস"                                               # its স্হ is right


def by_rule(text: str) -> str:
    text = compose(text)
    text = re.sub("[\u0980-\u09ff]*ন্[ডঠট][\u0980-\u09ff]*", lambda m: m[0] if m[0] in DENTAL else re.sub("ন্(?=[ডঠট])", "ণ্", m[0]), text)
    for old, new in RULES:
        text = HISS.join(piece.replace(old, new) for piece in text.split(HISS))
    return text


def read_corrections() -> dict[tuple[int, int], list[dict[str, str]]]:
    found = defaultdict(list)
    with CORRECTIONS.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            found[int(row["page"]), int(row["entry"])].append(row)
    if sum(map(len, found.values())) != NUMBER:
        raise SystemExit(f"{CORRECTIONS.name}: expected {NUMBER} corrections")
    return found


def repair(article: str, corrections: Iterable[dict[str, str]] = ()) -> str:
    text = by_rule(article)
    for row in corrections:
        find, replace = compose(row["find"]), compose(row["replace"])
        if text.count(find) != int(row["times"]):
            raise SystemExit(f"{CORRECTIONS.name}: p{row['page']}:e{row['entry']}: {find!r} found {text.count(find)} times")
        text = text.replace(find, replace)
    return text


def repaired(articles: dict[tuple[int, int], str]) -> dict[tuple[int, int], tuple[str, str]]:
    """{(page, entry): (headword, text)} after all corrections"""
    corrections = read_corrections()
    if unknown := corrections.keys() - articles.keys():
        raise SystemExit(f"{CORRECTIONS.name}: no such articles: {sorted(unknown)}")
    return {place: divide(repair(article, corrections.get(place, ()))) for place, article in articles.items()}
