"""What the words of Turner would sound like in a language today, by that language's chain of sound changes.

The chains are those in sound_changes/ (rules/chains.sc; a language without one borrows that of a sister). Every
headword goes through the chain bare and with the endings that later words often have (-aka, -allaka, the verb endings),
so that the scorer can also recognise a word that no known word resembles."""
from __future__ import annotations

import multiprocessing
import pickle
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .lexicon import OLD, ROOT, Lexicon
from .meanings import CACHE
from .sounds import broad

sys.path.insert(0, str(ROOT / "sound_changes"))


def chain(language: str) -> str | None:
    """The name of the chain for this language, or None."""
    import derive

    return derive.chain_map().get(language, (None, None))[1]


def reflexes(task: tuple[str, list[tuple[str, str]]]) -> list[tuple[tuple[str, str], list[tuple[str, str, str]]]]:
    """(headword, its forms) for each headword (form, meaning); a form is (key, form, ending), one for each key."""
    import derive
    import evaluate
    import sca

    name, headwords = task
    path = derive.rules_path(name)
    rules, _ = sca.load_rules_full(path)
    menu = sca.load_meta(path)
    out = []
    for forms, gloss in headwords:
        found: dict[str, tuple[str, str, str]] = {}
        for form in forms.split(","):
            sounds = sca.tokenize(form.strip().lstrip("*"))
            if not sounds:
                continue
            word = sca.Word(sounds, evaluate.word_flags(forms, sounds, [gloss]))
            for ending, longer, its_rules in derive.variants_for(word, rules, menu.get("verb_menu", ()),
                                                                 menu.get("ext_menu", ())):
                for result, _ in sca.apply_rules_multi(its_rules, longer):
                    today = "".join(derive.score_tokens(result))
                    key = broad(today)
                    if key and (key not in found or found[key][2] and not ending):
                        found[key] = (key, today, ending)
        out.append(((forms, gloss), list(found.values())))
    return out


def load(language: str, lexicon: Lexicon, cache: Path = CACHE, workers: int = 3) -> dict[str, dict[str, tuple[str, str]]]:
    """key -> entry -> (expected form, ending).

    The first call for a language takes some four minutes, one after new tables only as long as the new headwords need."""
    import derive

    name = chain(language)
    if name is None:
        return {}
    version = derive.fingerprint(name, Path(__file__).with_name("sounds.py").read_text(encoding="utf-8"))
    saved = cache / f"expected-{name}.pkl"
    done: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
    if saved.exists():
        with saved.open("rb") as file:
            old_version, old = pickle.load(file)
        if old_version == version:
            done = old
    headwords = {entry: (form, gloss) for entry, (form, gloss, lect) in lexicon.entries.items() if lect == OLD}
    if new := sorted(set(headwords.values()) - done.keys()):
        size = max(1, min(1000, len(new) // workers))
        # Started afresh, because a copy of this process could wait for ever for the threads of the language model.
        with ProcessPoolExecutor(workers, multiprocessing.get_context("spawn")) as pool:
            for part in pool.map(reflexes, [(name, new[i:i + size]) for i in range(0, len(new), size)]):
                done.update(part)
        with saved.open("wb") as file:
            pickle.dump((version, done), file, protocol=5)
    table: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    for entry, headword in headwords.items():
        for key, form, ending in done[headword]:
            table[key][entry] = (form, ending)
    return dict(table)
