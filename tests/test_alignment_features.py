"""Regressions for distinctions used in prosodic correspondence analysis."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sound_changes"))
import align  # noqa: E402
from align import Seg, describe, score, segment_identity  # noqa: E402


def test_accent_is_not_a_segmental_vowel_change():
    for a, b in [('á', 'a'), ('ā́', 'ā'), ('ā̂', 'ā̌'), ('ŕ̩', 'r̩')]:
        assert describe(Seg(a), Seg(b)) == 'kept'
        assert score(Seg(a), Seg(b)) == score(Seg(b), Seg(b))
    assert segment_identity(Seg('ś')) == 'ś'
    assert describe(Seg('ś'), Seg('s')) != 'kept'


def test_nuclei_and_quantity():
    assert Seg('r̩').kind == 'V'
    assert Seg('ŕ̩').kind == 'V'
    assert Seg('r').kind == 'C'
    assert Seg('a̯').kind != 'V'
    assert Seg('ai').long and Seg('au').long
    assert describe(Seg('ā'), Seg('a')) == 'shortening'
    assert describe(Seg('ã'), Seg('a')) == 'denasalization'


def test_a_cited_head_is_not_aligned(tmp_path, monkeypatch):
    """Words under an entry without a reconstruction have no proto-form to be aligned to."""
    (tmp_path / 'cldf').mkdir()
    (tmp_path / 'conversion').symlink_to(ROOT / 'conversion')
    (tmp_path / 'cldf/forms.csv').write_text(
        'ID,Language_ID,Form,Tags,Status\n'
        'm1,PMu,*ab,,entry\n'
        'pinnow-v6,PMu,kaʔ,noun not-reconstructed,entry\n'
        'j1,Indo-Aryan,popaṭ,not-reconstructed,entry\n'
        'x,kh,ab,,\n'
        'y,so,kad,,\n'
        'z,sa,popaṭ,,\n', encoding='utf-8')
    (tmp_path / 'cldf/edges.csv').write_text(
        'Child_ID,Parent_ID,Kind,Rank,Pos,Source,Note\n'
        'x,m1,reflex,1,,,\ny,pinnow-v6,reflex,1,,,\nz,j1,borrowed,1,,,\n', encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sys.argv', ['align.py', '--out', 'out.csv'])
    align.main()
    rows = (tmp_path / 'out.csv').read_text(encoding='utf-8').splitlines()[1:]
    assert {row.split(',')[0] for row in rows} == {'x'}
