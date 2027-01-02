"""The three largest tables are in the repository in pieces (large_tables.py)."""

import csv
import os
import shutil
import subprocess
from pathlib import Path

import assign_form_ids
import large_tables
import pytest

ROOT = Path(__file__).resolve().parents[1]
WORDS, LINKS, REGISTRY = large_tables.TABLES


def word(number, **cells):
    """One of five has a key of its own in its source, one of seven a line break in a cell."""
    return {"ID": f"f_{number}", "Language_ID": "H", "Form": f"gʰar {number}", "Gloss": f'house, "home" {number}',
            "Native": "घर", "Original": f"ghar {number}", "Source": f"platts1884[p. {number}]",
            "Etymology": "" if number % 7 else "two\nlines"} | cells


def identity(number, **cells):
    key = "" if number % 5 else f"platts1884:{number}"
    return dict(zip(assign_form_ids.REGISTRY_FIELDS, large_tables.identity(word(number), key, f"platts-{number}"))) | cells


def write(path, rows):
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_tables(root, numbers):
    """An entry of Turner's, which the registry does not have, and words. One of them has another meaning in the
    registry, and the ID of one more is retired."""
    write(root / WORDS, [word(0, ID="4428", Form="gr̥há"), *map(word, numbers)])
    write(root / LINKS, [{"Child_ID": f"f_{number}", "Parent_ID": parent} for number in numbers for parent in (4428, 1)])
    registry = [identity(number, **{"Gloss": "another meaning"} if number == 1100 else {}) for number in numbers]
    write(root / REGISTRY, sorted([*registry, identity(2000, Status="retired")], key=lambda row: row["Form_ID"]))


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(large_tables, "PIECE", 500)
    write_tables(tmp_path, [*range(1050, 1101), *range(1000, 1050)])
    return tmp_path


def contents(files):
    return {path.name: path.read_bytes() for path in files}


def pieces(root, name):
    return contents(large_tables.pieces_of(root / name))


def make_older(path):
    earlier = path.stat().st_mtime - 60
    os.utime(path, (earlier, earlier))


def test_the_tables_come_out_as_they_went_in(checkout):
    tables = [checkout / name for name in large_tables.TABLES]
    before = contents(tables)
    assert large_tables.pack(checkout) == list(large_tables.TABLES)
    assert min(len(pieces(checkout, name)) for name in large_tables.TABLES) > 2
    for table in tables:
        table.unlink()
    assert large_tables.unpack(checkout) == list(large_tables.TABLES)
    assert contents(tables) == before
    assert not list(checkout.rglob("*.unfinished"))


def test_no_two_tables_have_pieces_of_the_same_name(checkout):
    """Git would compare the new piece of one table with the old piece of the other."""
    large_tables.pack(checkout)
    names = [path.name for name in large_tables.TABLES for path in large_tables.pieces_of(checkout / name)]
    assert len(set(names)) == len(names)


def test_the_registry_keeps_only_what_does_not_follow_from_the_words(checkout):
    large_tables.pack(checkout)
    files = large_tables.pieces_of(checkout / REGISTRY)
    words = [line for path in files if not path.name.startswith("rest-") for line in path.read_text().splitlines()]
    assert words[:4] == ["", "", "platts1884:1050,platts-1050", ",platts-1051"]  # the header, the entry and two words
    assert len(words) == 103 and words[52] == ""  # the word with another meaning
    rest = [line.split(",")[0] for path in files if path.name.startswith("rest-") for line in path.read_text().splitlines()]
    assert rest == ["Form_ID", "f_1100", "f_2000"]


def test_a_new_word_changes_only_the_piece_that_it_is_in(checkout):
    large_tables.pack(checkout)
    before = {name: pieces(checkout, name) for name in (WORDS, LINKS)}
    write_tables(checkout, [*range(1050, 1080), 1200, *range(1080, 1101), *range(1000, 1050)])
    assert large_tables.pack(checkout) == list(large_tables.TABLES)
    for name, old in before.items():
        new = pieces(checkout, name)
        assert len(new.items() - old.items()) in (1, 2)  # two if the new word starts a piece
        assert len(new) >= len(old) > 2


def test_a_piece_starts_with_a_new_id_that_can_be_the_name_of_a_file(monkeypatch):
    monkeypatch.setattr(large_tables, "PIECE", 1)
    rows = [b"Child_ID,Parent_ID\n", b"f_1,12\n", b"f_1,13\n", b"d4896(a),12\n", b"2368-2,12\n"]
    assert list(large_tables.cut(rows)) == [
        ("Child_ID", rows[0]), ("f_1", rows[1] + rows[2] + rows[3]), ("2368-2", rows[4])]


def test_only_missing_and_outdated_tables_are_joined(checkout):
    table = checkout / WORDS
    large_tables.pack(checkout)
    assert large_tables.unpack(checkout) == []
    text = table.read_bytes()
    table.write_text("the words of a build that is not finished yet")
    assert large_tables.unpack(checkout) == []
    make_older(large_tables.order_of(table))
    make_older(table)
    make_older(table)
    assert large_tables.unpack(checkout) == [WORDS]
    assert table.read_bytes() == text


def test_a_build_starts_from_the_pieces(checkout):
    """Otherwise it would take the IDs of a build that has stopped for known ones, and Git shows no difference."""
    large_tables.pack(checkout)
    text = (checkout / REGISTRY).read_bytes()
    (checkout / REGISTRY).write_text("the IDs of a build that is not finished")
    assert large_tables.unpack(checkout) == []
    assert large_tables.restore(checkout) == list(large_tables.TABLES)
    assert (checkout / REGISTRY).read_bytes() == text


def test_pieces_of_two_versions_are_noticed(checkout):
    large_tables.pack(checkout)
    (checkout / WORDS).unlink()
    piece = large_tables.pieces_of(checkout / WORDS)[1]
    piece.write_bytes(piece.read_bytes().replace(b"home", b"hut"))
    with pytest.raises(SystemExit, match="do not belong together"):
        large_tables.unpack(checkout)
    assert not (checkout / WORDS).exists()


def test_a_registry_that_the_pieces_cannot_give_back_is_noticed_while_it_is_still_here(checkout):
    lines = (checkout / REGISTRY).read_text().splitlines(keepends=True)
    (checkout / REGISTRY).write_text("".join([lines[0], *reversed(lines[1:])]))
    with pytest.raises(SystemExit, match="does not come out of its pieces"):
        large_tables.pack(checkout)
    assert not large_tables.order_of(checkout / REGISTRY).exists()


def test_a_checkout_of_cldf_alone_gets_its_two_tables(checkout):
    """The site's build has no more of this repository."""
    large_tables.pack(checkout)
    shutil.rmtree(checkout / "data")
    for name in (WORDS, LINKS):
        (checkout / name).unlink()
    assert large_tables.unpack(checkout) == [WORDS, LINKS]


def test_git_has_the_pieces_and_ignores_the_tables():
    def git(*command):
        return subprocess.run(["git", *command], cwd=ROOT, check=True, capture_output=True, text=True).stdout.splitlines()

    assert git("check-ignore", "--no-index", *large_tables.TABLES) == list(large_tables.TABLES)
    assert git("ls-files", *large_tables.TABLES) == []
    for name in large_tables.TABLES:
        folder = large_tables.order_of(ROOT / name).parent.relative_to(ROOT)
        names = {path.name for path in large_tables.pieces_of(ROOT / name)}
        assert {Path(path).name for path in git("ls-files", str(folder))} == names | {"order.txt"}
