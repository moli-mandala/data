# Sircar's *Indian Epigraphical Glossary* and Sen's Bengali etymological dictionary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed for both sources, with its addenda for dictionaries, OCR
and etymological sources. Details are in the package READMEs of
[Sircar](../data/other/forms/raw_data/sircar_ieg_1966/README.md) and
[Sen](../data/other/forms/raw_data/sen_bengali_1971/README.md); this is the review.

| | Sircar | Sen |
|---|---|---|
| Source | D. C. Sircar, *Indian Epigraphical Glossary*, Delhi 1966; the typed edition of the Cologne Digital Sanskrit Dictionaries (version 2020) | Sukumar Sen, *An Etymological Dictionary of Bengali: c. 1000–1800 A.D.*, 2 vols., Calcutta 1971; read by OCR from two scans of different copies on archive.org |
| Rights | CC BY-NC-SA 3.0; the text file is downloaded by the importer and not redistributed | in copyright; only lexical facts are here, not the quotations, the page text or the scans |
| Citation key | `sircar1966ieg` | `sen1971bengali` |
| Installed | `data/other/forms/20261231-sircar-ieg.csv` (8,340 rows) and `.yaml`, `append_order` 150 | `data/other/forms/20261231-sen-bengali.csv` (17,881 rows) and `.yaml`, `append_order` 151 |
| Package | `data/other/forms/raw_data/sircar_ieg_1966/` | `data/other/forms/raw_data/sen_bengali_1971/` |
| Profiles | `conversion/sircar-ieg.txt`, `sircar-ieg-vernacular.txt` | `conversion/sen-bengali.txt`, `sen-bengali-donors.txt` |
| Tests | `tests/test_sircar_ieg.py` (13) | `tests/test_sen_bengali.py` (23) |

## From entries to rows

**Sircar.** 7,932 records: 7,881 are installed, 264 of them without a meaning because they only refer
to another article. 51 are left out: English, Greek and Roman words and modern names used as headwords,
and three records that repeat another. A record used in two languages gets a row for each, so there are
7,931 headword rows, and 409 rows for other spellings.

**Sen.** 15,198 printed entries: 15,014 are installed, 182 of the Addenda are worked into the entries
that they correct, and 2 of the Addenda repeat another. There are 15,405 headword rows (an entry cited
from Old and Middle Bengali gets one for each), 1,438 other spellings and 1,038 source words of other
languages.

| Sen's installed entries | |
|---|---:|
| inherited, linked to Turner | 3,289 |
| borrowed from Sanskrit, linked to Turner | 1,449 |
| borrowed, linked to a Persian, Arabic, Portuguese … word that Sen names | 1,096 |
| linked to another entry as a variant | 1,235 |
| linked to another entry as a derivation | 405 |
| Sanskrit etymon or label, but no link | 4,077 |
| other statement on the origin (compound of Bengali words, onomatopoeia, "Etym. unknown" …), no link | 1,410 |
| nothing on the origin | 2,053 |

198 of the entries without a link have candidates in the audit. For the others the comparison found no
entry of Turner's. Of the 4,077, 1,955 name a word that Sen reconstructs, and 1,420 are learned words
(Ts. and Sts.), which Turner has only where some language also inherited them.

Entries that show the result: Sen's *ghāṭ(a)* 'path of descent to a tank or river' is in both periods,
stands under Turner's 4414 *ghaṭṭa* and has the verb *ghāṭa-* 'to come to port' derived from it, and
*phirāṅgī* 'a Christian (foreign or Indian born)' is borrowed from Persian *frangī*. Sircar's *dīnāra*
'a gold coin' keeps his remark that the name comes from the Roman denarius.

## Decisions to review

- **Language of Sircar's words.** The book labels a word's language only when it is not Sanskrit, and
  not always then. Unlabelled words are Sanskrit here. For 344 rows the shape of the word speaks
  against that, and the language was decided by hand; they are tagged `uncertain`, and `languages.csv`
  has the reasons. Vernacular terms cited only from the inscriptions of Chamba State are Chambeali.
- **No links for Sircar.** The book names no entry of Turner's or of another dictionary, so its words
  are unlinked. Its statements on the origin of a word are kept in `Etymology`.
- **Period of Sen's words.** Sen marks no language. Rows cited from the Caryā songs and their
  commentary, the Dohākoṣas, Sarvānanda, inscriptions, Dharmadāsa, Vinayaśrī and the
  *Saduktikarṇāmṛta* are Old Bengali, all others Middle Bengali. The few texts of the nineteenth
  century and the undated ones count as Middle Bengali too. `texts.csv` has the period of each of the
  159 texts.
- **Links of Sen's words.** Sen gives Sanskrit etyma but not Turner's numbers. The numbers were
  assigned here for 4,703 entries by comparing the forms, 1,111 of them by hand, and each has its basis
  in the audit. A link says that Turner has an entry for the etymon that Sen names. It does not say
  that Turner derives the Bengali word from it, and in some cases he does not. Tatsamas and
  semi-tatsamas are recorded as borrowed, tadbhavas as inherited, as Sen labels them.
- **Words that Sen labels "Td." and no more.** Fourteen of them (*beṭā*, *bhula-*, *karāt* …) are
  linked to the entry where Turner has the same Bengali word.
- **OCR.** Two independent scans were read, each line twice, with a model trained on lines of the
  book. Lines on which all readings agree were not all read by eye. On 109 lines checked by hand 0.14%
  of the letters were wrong, before the doubtful headwords, etyma and meanings and all Persian and
  Arabic words were compared with the page images. The source is marked as OCR, but single rows carry
  no review marker, and because of the copyright the raw OCR text is not in the repository.
- **References inside Sen.** About 500 of his 4,978 cross-references name a spelling that is not a
  headword. They stay in the notes as printed.
- **Misprints.** 121 corrections to Sircar (`editorial.csv`) and 73 to Sen (`corrections.csv`) are
  listed with the printed reading.

## Languages and dialects

No new language and no new dialect. Sircar's rows belong to 22 languages: 6,903 are Sanskrit, 707
Tamil, 224 Kannada, 133 Telugu, 89 Chambeali, 61 Hindi, 48 each Prakrit and Gujarati, and the rest
fewer than 45 each. Sen's rows are Middle Bengali (15,340) and Old Bengali (1,503), and his source
words are Persian (652), Arabic (345), Portuguese (25), Turkish (7), French (3), English (3), Odia (2)
and Hindi (1).

## Quality

- Seeded samples of 20 records, compared with the page images: four draws for Sircar with 1, 0, 2 and
  0 material errors, and nine for Sen with 1, 1, 2, 1, 1, 1, 1, 2 and 0. After each draw every error of
  the same kind was searched for in the whole book and corrected. The manifests list what was found.
- All Persian and Arabic words of Sen were looked up in Steingass's dictionary, and 64 were corrected.
- Sen's etyma were compared with Turner's headwords, with the Sanskrit words of Monier-Williams, and
  with his other mentions of the same word, and those that none of them has were read on the page.
- Words that break the alphabetical order were read on the page in both books.
- The links were read a second time against all Bengali words of Turner with the same form and
  meaning. That found 617 missing links and one misread etymon (901.5 *siñca-*).
- The first full build led to a last search of the page text: for entries without a statement on the
  origin that have one in prose, and for lines that begin like a new entry inside another. It found
  one entry whose headword is cut off in one of the scans (103.16 *odā*) and eight etyma that had not
  been recognized, six of them because the book prints "v." instead of "Td." before them.

## Build and tests

- A full build, `make_cldf.py` to `make_refs.py`, ended without an error and with an empty
  `errors.txt`. It was compared row by row with a build of main at cfbb9cbc. `forms.csv` grows from
  1,041,285 to 1,067,506 rows, the 26,221 rows of these files, and `edges.csv` from 477,312 to 486,897.
  No row, link, address or permanent ID of another source changes.
- Every link of the source files arrives, and as the only one of its row. A first build had shown a
  second, competing link on 82 rows of Sen that have an etymon of their own and also refer to another
  entry. The importer now writes one origin per row. In 52 rows the reference and the etymon lead to the
  same entry of Turner's, and the build keeps the reference.
- 7,597 of the new words are linked to a concept, and six concepts are new (*emotional*, *fingertip*,
  *May (month)*, *one hundred and eleven*, *seagull*, *town or village*). Ten older words gain a
  concept, and none loses one. Nine of the ten are from Zoller 2005, where 697 meanings contain the
  ligature ﬁ or ﬂ ("a ﬁle"). `concepts.py` looks up one spelling of such a meaning, the one that sorts
  first, and that is now Sen's "a file".
- The sound correspondences of Middle Bengali now rest on 3,671 words instead of 172, and those of Old
  Bengali on 745 instead of 146. That changes the derivation of two older words (*gā̃tʰā-gʰara*
  'library' and *bʰājai* 'is broken').
- Test suite on the built tables: 3,580 tests, of which 176 fail. All 176 fail on main too, most of them
  because they need files outside the repository or assert old counts. The 36 new tests pass; the one
  that makes Sircar's rows again from Cologne's archive is skipped where that file is missing.
- With main's committed tables, as in GitHub's check, 179 tests fail and main has 178 of them. The other
  one is `test_grammar_gate_is_evidence_based_and_only_verified_tagless_units_are_empty`, which looks for
  each source's grammar labels in those tables. It passes once they are rebuilt, and it fails in the same
  way in pull requests 24 and 30 to 32.

## Not done here

- The compiled tables in `cldf/` are left to the next release build, as in pull requests 18, 19 and
  24. Only the hand-edited `sources.bib` is changed.
- The browser database was not refreshed (gate 13). Release v40 is 66.6 MB, and the app refuses a
  database of 70 MB or more until its pull request 6 is merged, so a release with these rows has to
  come after that.
- The links are in the source CSV and not in a sidecar (gate 9). The importer writes them from
  `records.csv`, whose lines have the keys of the source, so they survive a new run.
- The scripts that read the scans and compared the etyma are not in the repository, because they
  contain page text. Their results are `records.csv` and `corrections.csv` (gates 2 and 10).
- `audit_source_ingestions.py` was not run. Its checklists have been out of date on main since
  2026-09-27, and a run rewrites a 62 MB archive.
