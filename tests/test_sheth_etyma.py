import csv
import importlib.util
import io
from pathlib import Path
import unicodedata
import pytest
from segments.tokenizer import Tokenizer
import make_cldf

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('sheth_etyma', ROOT/'data/other/forms/raw_data/sheth_etyma.py')
S = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(S)

@pytest.mark.parametrize('native,roman', [('अभिध्या','abhidhyā'),('निक्षेपित','nikṣēpita'),('तम्','tam'),('तरीतृ','tarītṛ'),('जितेन्द्रिय','jitēndriya')])
def test_source_transliteration(native,roman):
    assert S.extract(native)['form']==roman

@pytest.mark.parametrize('text,status',[('दे','desya-label'),('दे.','desya-label'),('','absent'),('उत् + कृ','compound-analysis'),('दे. तुलसी','sanskrit-equivalent'),('प्रागल्भिन्, °क','unresolved-expression'),('कृत?','unresolved-expression'),('आ +','compound-analysis')])
def test_labels_and_uncertain_expressions_are_not_ancestors(text,status):
    claim=S.extract(text)
    assert claim['status']==status
    assert claim.get('relation') in (None,'related')
    assert claim.get('direction') in (None,'undetermined')


FORMS = ROOT / "data/other/forms"


def source_rows(path, reader=csv.reader):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(reader(stream))


@pytest.mark.parametrize("stem", ["20260914-sheth", "20261231-sheth-complex"])
def test_installed_equivalents_and_comparisons_are_lossless_and_scoped(stem):
    forms = source_rows(FORMS / f"{stem}-sanskrit.csv")
    by_key = {row[10]: row for row in forms}
    assert len(by_key) == len(forms)
    assert all(row[0] == "Sk" and row[4] and not any(row[i] for i in [1, 3, 5, 8, 11, 12, 13, 14]) for row in forms)
    prakrit = {row[10]: row for row in source_rows(FORMS / f"{stem}.csv")}
    comparisons = source_rows(ROOT / f"data/other/comparisons/{stem}-sanskrit.csv", csv.DictReader)
    for comparison in comparisons:
        row = prakrit[comparison["Entry_ID"]]
        assert S.extract(row[9])["native"] == by_key[comparison["Compared_Entry_ID"]][4]
        assert comparison["Compared_Entry_ID"] == row[10].rsplit(":v", 1)[0] + ":sanskrit"
        assert (comparison["Relation"], comparison["Direction"]) == ("related", "undetermined")
    # every headword with one clear equivalent has its comparison; compounds and verb forms have none
    clear = {key for key, row in prakrit.items() if S.extract(row[9])["status"] == "sanskrit-equivalent"
             and ":sub:" not in key and ":paradigm:" not in key}
    assert clear == {comparison["Entry_ID"] for comparison in comparisons}
    assert set(by_key) == {comparison["Compared_Entry_ID"] for comparison in comparisons}
    errors = io.StringIO()
    compiled, _ = make_cldf.parse_file(str(FORMS / f"{stem}-sanskrit.csv"), errors, file_num="sheth-sanskrit")
    assert not errors.getvalue() and len(compiled) == len(forms)
    # the display form is the CDIAL house transcription (Cʰ, r̩, ŋ, ḣ); Original keeps Sheth's spelling
    tokenizer = Tokenizer(str(ROOT / "conversion/sheth-ddsa.txt"))

    def house(text):
        text = tokenizer(unicodedata.normalize("NFC", text), column="IPA")
        return unicodedata.normalize("NFC", text.replace(" ", "").replace("#", " "))

    assert all(row.old_form == by_key[row.entry_key][2] and row.form == house(row.old_form) for row in compiled)
    assert [house(word) for word in ("abhidhyā", "ativṛtta", "abhitaḥ")] == ["abʰidʰyā", "ativr̩tta", "abʰitaḣ"]


def test_keyed_comparison_resolution_validates_both_endpoints(tmp_path,monkeypatch):
    for name in ['data/cross-family-comparisons.csv','data/manual-cross-family-comparisons.csv','data/dbia/comparisons.csv']:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(','.join(S.COLUMNS)+'\n')
    (tmp_path/'cldf').mkdir()
    (tmp_path/'cldf/forms.csv').write_text('ID,Entry_Key\np,source:s1:v1\ns,source:s1:sanskrit\n')
    p=tmp_path/'data/other/comparisons/test.csv';p.parent.mkdir(parents=True)
    with p.open('w') as f:
        w=csv.writer(f);w.writerow(S.COLUMNS);w.writerow(['c','source:s1:v1','source:s1:sanskrit','related','undetermined','high','sheth1923[p. 1]','Printed Sanskrit equivalent'])
    monkeypatch.chdir(tmp_path)
    make_cldf.write_cross_family_comparisons(set())
    with (tmp_path/'cldf/comparisons.csv').open() as f:r=next(csv.DictReader(f))
    assert (r['Entry_ID'],r['Compared_Entry_ID'])==('p','s')
    p.write_text(p.read_text().replace('source:s1:sanskrit','missing'))
    with pytest.raises(ValueError,match='unresolved comparison source key'):
        make_cldf.write_cross_family_comparisons(set())
