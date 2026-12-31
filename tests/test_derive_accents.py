"""The alignments keep the Vedic accents of the headword, and the rules' results do not use them."""
import sys
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sound_changes"))
import derive  # noqa: E402
import sca  # noqa: E402


def _word(form):
    return sca.Word(sca.tokenize(form), frozenset())


@pytest.mark.parametrize("form, expected", [
    ("hásta", ["h", "á", "s", "t", "a"]),
    ("agní", ["a", "g", "n", "í"]),
    ("dvā́daśa", ["d", "v", "ā́", "d", "a", "ś", "a"]),
    ("saínya", ["s", "a", "í", "n", "y", "a"]),
])
def test_accented_etymon_matches_the_scored_segments_one_to_one(form, expected):
    word = _word(form)
    accented = derive.accented_etymon(word)
    assert list(accented) == [unicodedata.normalize("NFC", segment) for segment in expected]
    assert sca.deacc_pred(accented) == derive.score_tokens(word)


def test_alignment_shows_the_accent_but_the_derivation_does_not():
    chain, stem, _borrowed, _note = derive.chain_map()["H"]
    items = [("f1", "H", "14024", "hásta", "hand", "hāth", "CDIAL"),
             ("f2", "H", "14024x", "hasta", "hand", "hāth", "CDIAL")]
    _chain, derivations, _rules = derive.derive_chain((chain, stem, items))
    accented, plain = derivations
    assert [cell[0] for cell in accented["cols"] if cell[0]] == ["h", "á", "s", "t", "a"]
    assert accented["etymon"] == ["h", "a", "s", "t", "a"]
    # the same rules apply with or without the accent in this chain; only the shown segment differs
    for key in ("variant", "steps", "pred", "gold", "ned"):
        assert accented[key] == plain[key]
    assert [cell[1:] for cell in accented["cols"]] == [cell[1:] for cell in plain["cols"]]
