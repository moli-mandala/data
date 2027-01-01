import csv
import importlib.util
import sys
from collections import defaultdict
from pathlib import Path

import pytest

import form_corrections
import make_cldf

ROOT = Path(__file__).resolve().parent.parent
FORMS = ROOT / "data/other/forms"


def _importer(name):
    spec = importlib.util.spec_from_file_location(name, FORMS / "raw_data" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _source_rows():
    found = defaultdict(list)
    for path in FORMS.glob("*.csv"):
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle):
                if len(row) > 10 and row[10]:
                    found[row[10]].append(row)
    return found


def test_every_correction_names_a_source_row_with_the_expected_form():
    assert form_corrections.problems(form_corrections.load()) == []
    assert form_corrections.problems(_correction()) == ["k: expected 'han', found no such entry"]


def test_no_other_word_hangs_on_a_dropped_row():
    corrections = form_corrections.load()
    dropped = {key for key, item in corrections.items() if item.action == "drop"}
    for rows in _source_rows().values():
        for row in rows:
            links = " ".join(row[11:14]).split()
            assert not dropped & set(links), row


def _row():
    values = ["bir", "6423", "han", "house", "", "", "", "src", "", "from dúr- 'door'", "k",
              "head", "", "head", "noun variant dialect-variant loanword loan:Urdu"]
    return make_cldf.Row(values, id="1")


def _correction(**changes):
    values = dict(entry_key="k", form="han", action="separate", new_form="", new_gloss="",
                  reason="equivalent of dur")
    return {"k": form_corrections.Correction(**{**values, **changes})}


def test_separate_removes_everything_that_belonged_to_the_headword():
    row = _row()
    assert form_corrections.apply(row, _correction())
    assert (row.form, row.gloss, row.tags) == ("han", "house", "noun dialect-variant")
    assert not (row.param or row.variant_of_key or row.borrowed_from_key
                or row.derivation_parent_keys)
    assert "door" not in row.etymology and "equivalent of dur" in row.etymology


def test_edit_keeps_the_links_and_drop_leaves_the_row_out():
    row = _row()
    assert form_corrections.apply(row, _correction(action="edit", new_form="hand"))
    assert (row.form, row.old_form, row.variant_of_key, row.param) == ("hand", "hand", "head", "6423")
    assert not form_corrections.apply(_row(), _correction(action="drop"))


def test_changed_source_form_stops_the_build():
    with pytest.raises(ValueError, match="not 'hán'"):
        form_corrections.apply(_row(), _correction(form="hán"))


@pytest.mark.parametrize("head, stem, full", [
    ("tok oːx-", "oːy-", "tok oːy-"),
    ("ïr moy-naṛ-", "naṛθ-", "ïr moy-naṛθ-"),
    ("ic-eṯ-", "eṯy-", "ic-eṯy-"),
    ("muːneɫ-", "eṯ-", "muːneṯ-"),
    ("pekïn-", "ïḏ-", "pekïḏ-"),
    ("peːs-el-", "peːs-eṯ-", "peːs-eṯ-"),
    ("niː-xoy-", "niːxos-", "niːxos-"),
    ("-eṯ-", "-eṯy-", "-eṯy-"),
    ("poːr-", "pa-", "pa-"),
    ("uf-", "ut-", "ut-"),
])
def test_toda_second_stem_is_completed_from_the_compound(head, stem, full):
    assert _importer("bhaskararao_toda").complete_stem(head, stem) == full


@pytest.mark.parametrize("printed, form, variants", [
    ("arg gī- (gic-)", "arg gī-", ["arg gic-"]),
    ("āḷ āg- (āy-/ān-)", "āḷ āg-", ["āḷ āy-", "āḷ ān-"]),
    ("verāḷ/āc", "verāḷ", ["verāc"]),
    ("ēṛ/ōṛ", "ēṛ", ["ōṛ"]),
    ("kidarc- (ōkvo/ō/īko)", "kidarc-", []),
])
def test_kota_second_stem_is_completed_from_the_compound(printed, form, variants):
    assert _importer("kota_wolf")._head_forms(printed)[:2] == (form, variants)


def _toda_forms():
    toda = _importer("bhaskararao_toda")
    entries = {entry.key: entry for entry in toda.entries_from_audit()}

    def forms(row):  # some heads are read by hand, so the printed head alone does not do
        head = toda.read_head(toda.read_entry(entries[row["Entry_Key"]])[0])
        return head.form, list(dict.fromkeys([*head.stems, *head.others]))
    return forms


def _kota_forms():
    return lambda row: _importer("kota_wolf")._head_forms(row["Printed_Head"])[:2]


@pytest.mark.parametrize("stem, reader", [
    ("20260813-bhaskararao-toda", _toda_forms),
    ("20260813-wolf-kota", _kota_forms),
])
def test_installed_variants_match_the_importer(stem, reader):
    read = reader()
    with (FORMS / f"{stem}.csv").open(encoding="utf-8", newline="") as handle:
        installed = {row[10]: row[2] for row in csv.reader(handle)}
    with (FORMS / "raw_data" / f"{stem}-audit.csv").open(encoding="utf-8", newline="") as handle:
        audit = [row for row in csv.DictReader(handle) if row["Status"] == "ingested"]
    for row in audit:
        form, variants = read(row)
        assert (row["Form"], row["Variants"]) == (form, "|".join(variants)), row["Entry_Key"]
        for index, variant in enumerate(variants, 1):
            assert installed[f"{row['Entry_Key']}:variant:{index}"] == variant
