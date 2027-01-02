# Sheth's Prakrit dictionary: the other 10,137 articles (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and
etymological sources. The [package README](../data/other/forms/raw_data/sheth_2026/README.md) explains the
files and how an article is read, and the
[review of the links](../curation/etymology-lab/sheth-complex-cdial-20261231/REVIEW.md) how each word got its
origin; this is the review of the import. With it the whole dictionary is in Jambu.

> **Later changes (1 January 2027).** The first part was compared with the book too, and the importer of this part now
> makes both; see [that review](20270101-sheth-comparison-review.md). `sheth_complex.py` is called `sheth_rows.py`,
> `tests/test_sheth_complex.py` is `tests/test_sheth_rows.py`, and `complex-cases.tsv` is `cases.tsv`. That work also
> changed 547 rows of this part, which has 42,207 now. On 2 January its links were read again beside those of the first
> part, and 626 compounds got a link to the entry that Turner has for them. The numbers below are those of 31 December.

| | |
|---|---|
| Source | Hargovind Das T. Sheth, *Pāia-sadda-mahaṇṇavo*, Calcutta 1923–1928; the digital edition of Digital Dictionaries of South Asia (DSAL), copied on 2026-09-11. Its pages are those of the second edition, Varanasi 1963 |
| Permission | via the SARVA project; neither the page copies nor the scans are redistributed |
| Citation key | `sheth1923` |
| Installed | `data/other/forms/20261231-sheth-complex.csv` (42,210 rows) and `20261231-sheth-complex-sanskrit.csv` (12,925 rows), each with its `.yaml`, `append_order` 170 and 171; their etymology sidecars (10,546 and 6,609 links); 13,649 comparisons in `data/other/comparisons/20261231-sheth-complex-sanskrit.csv` |
| Changed | `20260914-sheth.csv`: the tags for cited texts of 13,086 rows, nothing else. 32 links of the two September sidecars |
| Package | `data/other/forms/raw_data/sheth_2026/`, with `sheth_complex.py`, `sheth_segment.py` and `sheth_references.py` beside it |
| Profile | `conversion/sheth-ddsa.txt`, unchanged |
| Tests | `tests/test_sheth_complex.py`, `tests/test_sheth_links.py`, `tests/test_sheth_source_tags.py` |

## Why they were missing

The import of 14 September took an article only when its whole body is one plain definition per sense. It held
back 10,137 of the 41,638: every article that also has verb forms, compounds behind a ring (°), senses that run
on, or loosely punctuated quotations and references. Nothing is wrong with these articles. They are the longer
ones, and nearly all verbs are among them: 203 rows of the first part have the tag `verb`, 10,360 of this one.

## From articles to rows

10,134 articles give rows. The other three are only the end of the article before them (p133:e24, p281:e20,
p636:e41). The audit has a line for each article: its rows, every repair, what was left out and why, and every
cited work.

| Prakrit rows | |
|---|---:|
| headwords and their senses | 20,009 |
| compounds, written out in full | 11,787 |
| verb forms and feminines | 10,414 |
| **all** | **42,210** |

| their origin | |
|---|---:|
| linked to an entry of CDIAL (10,542 accepted, 4 uncertain) | 10,546 |
| hang on another row: compounds, verb forms, feminines | 21,435 |
| other spellings of another row | 1,912 |
| without a link | 8,317 |

26,688 rows lead to an entry of CDIAL in the end. Of the 8,317 without a link, 6,923 have a Sanskrit equivalent
for which CDIAL has no entry, or only one with another meaning; 880 are deśī words, 408 only say "see X", and 106
have neither.

## Decisions to review

- **The printed book decides.** Where DSAL differs from the book, the row follows the book. Where the book
  itself has an odd reading, it stays and is listed. It is changed only if the order of the alphabet, the cited
  forms, the Sanskrit word or the headword prove it (210 readings, kind `emended` in `print-review.tsv`).
- **A label holds until the next one.** In "वसु न. १ … ३ पुं. … ४ …" the fourth sense is masculine too. The first
  part leaves such a sense without a label.
- **Compounds are rows of their own**, derived from the headword for which the ring stands. Their second part is
  not looked up. Verb forms and feminines are rows without a meaning, with the name of the form in `Etymology`.
- **"See X"** gives a row without a meaning and a note, as in the first part.
- **Sanskrit equivalents are comparisons, not ancestors.** They are rows of the language `Sk` with a `related`
  edge, as in September. Only a headword with one clear equivalent has one.
- **Links.** Turner took his Prakrit words from this dictionary, so a word is linked where he cites it with the
  same meaning, or where Sheth's equivalent is his headword. Learned words for which he has no entry stay
  without a link. Four links are marked `uncertain`; the review of the links gives the reason for each.
- **Cited texts are named in both parts.** September's list lacked two of the ten pages of abbreviations. It is
  complete now (277 abbreviations), and the first part was tagged again with it.
- **32 links of September were wrong** and are corrected: *sai* 'once' stood under 'dung', *assattha* 'ill' under
  the fig tree *aśvattha*, *kaccha* 'armpit' under 'undergrowth'. 16 lead to another entry now, 16 to none.

## Languages and dialects

Prakrit has 41,915 rows, Apabhraṃśa 290 and Aśokan Prakrit 5. Of the Prakrit rows 192 are Śaurasenī, 9 Māgadhī,
9 Paiśācī and 5 Cūlikāpaiśācī. The last is a new dialect (`cpais`), without coordinates, because it is a literary
language that Hemacandra describes.

## Quality

- **Against the scans.** Six machine-read texts of three scans were compared with every definition (100,973 Hindi
  words), quotation (13,230 words), part of speech, headword, compound, verb form, sense number, "see" reference
  and bracketed Sanskrit word (25,126). Where they disagreed with DSAL, the page image decided.
- **What this corrected.** 2,201 Hindi words, 955 words in quotations and forms, 1,000 compounds whose first vowel
  DSAL dropped, 753 spellings of cited works, and 2,436 other places, each with its article in the package.
- **What the scans' machine readings share with DSAL** needs other tests. The dot on the i-sign was checked on the
  page images (some 50,000 signs), Prakrit words against their Sanskrit equivalents by the sound changes (15,007
  pairs), and every word against known words that differ in one letter.
- **Samples.** 520 articles were drawn at random in 26 rounds of 20 and read against the page image, verbs,
  compounds and other articles apart. 20 had a material error. Each was corrected, and its kind was searched for in
  all articles before the next round. The last round of each group has none. Before that about 1 in 25 had one, so
  a few will be left, mostly a letter in a definition or a quotation.
- **Links.** All 10,498 decisions were read one by one. A test compares what they say about Turner's dictionary with
  the tables: none is wrong. In a second reading of 126 links drawn at random, 2 were wrong; both kinds were
  searched for and corrected.
- 95 places that were once read wrongly are test cases (`complex-cases.tsv`).

## Build and tests

`make all` was run with this source on main at `ccb948df`, and without it on the same main. Both end without an
error, and `errors.txt` is empty. The two sets of tables were compared row by row:

- **Words and links.** `forms.csv` grows from 1,602,718 to 1,657,853 rows and `edges.csv` from 863,787 to
  904,221. All 55,135 new rows are from this source. Each of the 28,480 links in the four sidecars arrives as it is
  written, and no word has two.
- **Other sources.** None of their words, links or meanings changes. Of September's rows 13,086 get better tags, and
  70 change between linked and unlinked by the 32 corrections.
- **Dates.** 246,210 words are cited from texts now instead of 207,507, and 240,519 of them have a date. Every
  sign that Sheth uses is in `data/texts/sigla.csv`.
- **Sound changes.** 11,015 of the new rows get a derivation from an older form. The Prakrit chain rests on 29,075
  words instead of 18,153, and its mean error goes from 0.113 to 0.115. The derivations of 245 older Prakrit words
  change, because that step prefers the rules that more words follow.
- **Tests.** The whole suite (4,724 tests) was run twice. On the rebuilt tables one test failed, because the entry in
  the bibliography no longer named DDSA; it passes since the name is back. With these sources on the tables that are on
  main now, 4,694 passed and 30 were skipped. After the merge with main at `8731951d` the 265 tests that read this
  source passed again. `make check-sources` and `profile_policy.py check` report nothing.
- **With the newest sources.** A trial build of main at `8731951d` with this source and the Pali dictionary of pull
  request 78 ends without an error too, and all 28,480 links arrive.

## Not done here

- **The first part was not compared with the printed book.** The package README lists what the work on the second part
  showed about it, under "Not done".
- **Origins for the 8,317 rows without a link.** Turner has no entry for them. The Sanskrit equivalent of 6,923
  stands in `Etymology`.
- **English meanings.** The definitions are Hindi, as in the first part, so no row has a concept.
- The compiled tables in `cldf/` are left to the next rebuild, and so are this source's generated checklist, its line
  in `cldf/references.csv` and the manifest in `source_checklists/`.
- The browser database was not refreshed (gate 13).
