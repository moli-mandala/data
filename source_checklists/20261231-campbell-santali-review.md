# Campbell's Santali dictionary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries and scanned books.
Details are in the [package README](../data/other/forms/raw_data/campbell_santali_1899/README.md);
this is the review.

| | |
|---|---|
| Source | Andrew Campbell, *A Santali-English Dictionary*, Pokhuria, Manbhum: Santal Mission Press, 1899, 707 pages; read from two scans on archive.org (Cornell and Harvard) |
| Licence | public domain |
| Citation key | `CSED`, the siglum of Rau 2019, which Jambu had already for 33 words |
| Installed | `data/other/forms/20261231-campbell-santali.csv` (24,198 rows) and `.yaml`, `append_order` 175; its etymology sidecar (2,362 links) |
| Package | `data/other/forms/raw_data/campbell_santali_1899/` |
| Profile | `conversion/campbell-santali.txt`, new |
| Tests | `tests/test_munda_batch_2026.py`, with the other Munda sources of the same day |

## From entries to rows

19,497 printed entries give 24,198 rows. 18,901 entries are installed, 190 repeat another one, 331 only
refer to an entry that lists the word already, 58 refer to a word with several entries, 16 to a word
that the book does not have, and one has no meaning in print. The audit has every entry with its text,
its status and its rows.

| rows | |
|---|---:|
| under a Proto-Munda etymon that Rau 2019 cites the word for | 47 |
| linked through Stampe's cognate sets | 579 |
| borrowed from a CDIAL headword | 1,783 |
| other spellings and forms of another row | 5,816 |
| derived from another word | 157 |
| called English by Campbell, without a link | 36 |
| without a link or a loan mark | 15,780 |

## Decisions to review

- **Loans that the book does not mark.** Campbell says on purpose nothing of the origin of words. The
  1,783 links to CDIAL are Jambu's own, and the note of each begins "No origin in the dictionary".
  A program proposed 2,400 by sound and meaning, and each was read. A link names the entry from which
  the word comes in the end, and not the language that gave it to Santali. It has kind `borrowed`, so
  none of these words counts as inherited.
- **Words left without a link on purpose.** They may as well be native (`kaḍa` 'buffalo', `gaḍa` 'pit',
  `gola` 'granary'), imitate a sound, are compounds, or fit two entries equally well.
- **Loans that CDIAL lacks.** Words from Persian, Arabic and English have no link yet, nor have learned
  Sanskrit words that are no headwords of CDIAL.
- **"Cf." alone.** 773 rows take their meaning from the word that the entry names, and a note says so.
- **Misprints stay**, in Santali and in English. Put right are only a small word printed twice, letters
  that did not print, a gap inside a word, one wrong gender label and commas without a tail.
- **33 excerpts are replaced.** Jambu had them from Rau, who cites this book. The full entries take their
  place under the same etyma. Three keep their public ID, and the IDs of the other 30 redirect to the
  full entries (`data/other/form_aliases/20261231-munda.csv`). `data/munda/forms.csv` keeps two words,
  `pe̠ṛen` 'burn' and `par` 'cross', because the entries do not fit what Rau says of them.
- **Bibliography.** Rau's `CDES` is Campbell's *English-Santali Dictionary* of 1905 and not this book.
  Twice he writes `CDSE`, with pages that fit neither; both words are in this book, and the key stays in
  `sources.bib` until the next rebuild, because the tables still cite it.

## Languages and dialects

No new language or dialect.

## Quality

- The text of both scans on archive.org lacks the accents, so a reading model was trained on lines of
  the book. On lines that it had not seen it got 0.2 to 0.3% of the letters wrong.
- Every entry of unusual form was then looked at on the page, and so was every headword that stands out
  of the alphabet or that one scan alone supports. The meanings were compared with the text of both
  scans, and all 1,012 differences settled on the page. 505 cells were put right by hand
  (`corrections.csv`).
- The last search of the finished rows found 38 slips. After it, 20 rows drawn afresh were compared with
  both scans, and all are right.
- **Loans.** After the first reading, every link was compared with Turner's words of the neighbouring
  languages and then with all his words and headwords. 44 links went to a better entry, mostly from a verb
  to its noun or from a word to its neighbour, and 48 were taken out.

## Build and tests

The stages of `make all` were run up to `align.py`, with the real files of Git LFS, and end without an
error. The one after it, `derive.py`, reads only Indo-Aryan words. The tables were compared row by row
with those of a build of main at `3ce26882`:

- **Words and links.** `forms.csv` grows from 1,298,875 to 1,323,040 rows and `edges.csv` from 580,742 to
  589,106. All new rows are from this source, and the 30 that go are the replaced excerpts. All 2,362
  links of the sidecar arrive. No word, meaning or link of another source changes, apart from 15 words
  that gain an etymon, because `munda_etyma_1985/link.py` now also reads the words that Rau himself lists
  (14, twelve of them Kharia) and takes *ye* for *you* (Korku `ape`).
- **Meanings.** 14,668 links to concepts are new, and two concepts, JOB'S TEARS and FISHING SPEAR.
- **Tests.** On the committed tables the whole suite has one failure, which main has too: the snapshot test
  of Carter's Sinhala dictionary. On the new tables, 885 tests of the files that read Munda sources or whole
  tables pass, and one fails only because `derive.py` was not run for it
  (`test_nuristani_group_heads_and_attestations_align_to_cdial`). `tests/test_cldf.py` lists the sources that
  were read by OCR and now allows for this one.

Afterwards the branch was put on main at `c65c0aab`, which has five more pull requests. None of them touches
the same words, and the tests of this source, of the sound profiles and of the checklists pass there too.

`source_meta.py` passes, and `profile_policy.py check` reports no violation.

## Not done here

- The compiled tables in `cldf/`, the generated checklist of this source and `cldf/references.csv` are left
  to the next rebuild. Only the hand-edited `sources.bib` is changed, and the checklist of
  `data/munda/forms.csv`, which has lost the 33 excerpts.
- The browser database was not refreshed.
- The Indo-Aryan loans of the other Munda sources have no links yet.
