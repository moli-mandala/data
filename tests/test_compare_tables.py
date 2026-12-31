"""compare_tables.py is the only description of a rebuild that its pull request shows."""

from compare_tables import report

FORMS = "ID,Language_ID,Form,Gloss,Source\n"
EDGES = "Child_ID,Parent_ID,Kind,Rank,Pos,Source,Note\n"
ALIASES = "Legacy_ID,Form_ID\n"


def write(folder, forms, edges="", aliases=""):
    folder.mkdir()
    (folder / "forms.csv").write_text(FORMS + forms, encoding="utf-8")
    (folder / "edges.csv").write_text(EDGES + edges, encoding="utf-8")
    (folder / "form-id-aliases.csv").write_text(ALIASES + aliases, encoding="utf-8")
    (folder / "languages.csv").write_text("ID,Name\nH,Hindi\n", encoding="utf-8")
    return folder


def test_report_counts_sources_languages_links_and_lost_ids(tmp_path):
    before = write(
        tmp_path / "before",
        '1,Indo-Aryan,agní,fire,CDIAL\nf_a,H,āg,fire,"CDIAL;BSOAS[12, 365; 7]"\n'
        "f_b,H,old,,gone2001[p. 3]\nf_c,H,merged,,CDIAL\n",
        "f_a,1,reflex,1,,,\nf_c,1,reflex,1,,,\n",
    )
    after = write(
        tmp_path / "after",
        "1,Indo-Aryan,agní,fire,CDIAL\nf_a,H,āg,fire,CDIAL\nf_n,Dhivehi,alifān,fire,maniku2000[p. 9]\n",
        "f_a,1,reflex,1,,,\nf_n,1,borrowed,1,,,\nf_n,2,reflex,2,,,\n",
        "f_c,f_a\n",
    )
    text = report(before, after)
    assert "| Words and entries | 4 | 3 |" in text
    assert "| Cited sources | 3 | 2 |" in text
    assert "| Inherited from an older word | 2 | 1 |" in text
    assert "| Borrowed from another word | 0 | 1 |" in text
    assert "| maniku2000 (new) | 0 | 1 |" in text
    assert "| CDIAL | 3 | 2 |" in text
    assert "| Hindi | 3 | 1 |" in text
    assert "links to them break (1):** Hindi old `f_b`" in text
    assert "belongs to another word" not in text


def test_report_of_identical_tables_lists_no_changes(tmp_path):
    tables = write(tmp_path / "same", "f_a,H,āg,fire,CDIAL\n")
    text = report(tables, tables)
    assert "Words by source" not in text
    assert "Every ID that existed before still leads to a word." in text


def test_report_names_words_whose_id_passed_to_another_word(tmp_path):
    before = write(tmp_path / "before", "f_a,H,vās,scent,CDIAL\nf_b,H,vās,dwelling,CDIAL\nf_c,H,āg,fier,CDIAL\n")
    after = write(tmp_path / "after", "f_a,H,vās,dwelling,CDIAL\nf_b,H,vās,scent,CDIAL\nf_c,H,āg,fire,CDIAL\n")
    text = report(before, after)
    assert "belongs to another word (2):** Hindi vās `f_a`, Hindi vās `f_b`" in text
    assert "Every ID that existed before still leads to a word." in text
