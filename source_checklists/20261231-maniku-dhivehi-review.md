# Maniku's Dhivehi vocabulary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and
etymological sources. Details are in the
[package README](../data/other/forms/raw_data/maniku_dhivehi_2000/README.md); this is the review.

| | |
|---|---|
| Source | Hassan Ahmed Maniku, *A Concise Etymological Vocabulary of Dhivehi Language*, Colombo 2000; the digital edition of Digital Dictionaries of South Asia (DSAL), 261 pages fetched on 2026-12-31 |
| Permission | via the SARVA project; page copies are not redistributed |
| Citation key | `maniku2000` |
| Installed | `data/other/forms/20261231-maniku-dhivehi.csv` (3,137 rows) and `.yaml`, `append_order` 141 |
| Package | `data/other/forms/raw_data/maniku_dhivehi_2000/` |
| Profiles | `conversion/maniku-dhivehi.txt`, `conversion/maniku-donors.txt` |
| Tests | `tests/test_maniku_dhivehi_2000.py` |

## From entries to rows

2,231 entries give 2,231 headwords, 602 variants, 202 other words, 25 forms of 1194 and 77 donor
words. 31 more forms are not installed, because they have a row at another entry. Nothing else is
left out: the importer stops if a word of the source text is in none of the rows of its entry.

| headwords | |
|---|---:|
| inherited, linked to CDIAL | 826 |
| borrowed, linked to CDIAL | 359 |
| borrowed, linked to a donor word that the author names | 77 |
| compounds, linked to their parts | 57 |
| marked as loanwords, without a link | 403 |
| without a link or a loan mark | 509 |

284 of the words without a link have candidates in the audit.

## Decisions to review

- **Links.** The author compares words and does not say which were inherited. `links.csv` gives the
  reason for each link that was made here. A Dhivehi speaker or a specialist may want to look at the
  191 words with the basis `learned`. They count as borrowed because their form does not show the
  sound changes, so a wrong decision there turns an old word into a loan or the other way round.
- **Turner's arrow.** CDIAL marks some Dhivehi words with "←" as loans. 64 of them are in this source
  and are recorded as borrowed. Pull request 29 does the same for the Dhivehi words that Jambu has
  from CDIAL itself, and the two agree on every word that is in both. *Kotharu* 'pigeon' has no link,
  because Turner's donor is Iranian.
- **Transcription.** The phonemes are derived from the Thaana spelling. ށ is written *r̆*, as in the
  Dhivehi words of CDIAL; the rows from Fritz 2002 have *ṣ* for the same letter.
- **Words named inside an entry.** 202 of them have a row, because the author gives them a meaning of
  their own or calls them another name of the thing. Inflected forms and phrases stay in the notes.
- **Unverified readings.** DSAL has no page images. Three doubtful spellings are left as they are
  (*genasfi*, *vihanne*, *kadu-mas*), and 267 corrections are listed with their reasons.

## Languages and dialects

No new language. Eight dialects are new in `cldf/dialects.csv`: Minicoy, Thiladhunmathi, Lhaviyani,
South Maalhosmadulu, Felidhu, Mulaku, Kolhumadulu and Hadhdhunmathi. Their coordinates are points for
a whole atoll or its capital (quality `C`). Two rows that were there before are corrected: Addu and
Fuvahmulah had positive latitudes, but both lie south of the equator.

## Quality

- Three random samples of 20 entries, compared field by field with the source text: no errors
  (`sample-review.csv`).
- All rows of variants, other words, forms of 1194 and donor words, all glosses and all notes were
  read in full.
- The links were read twice, the second time against all words of CDIAL in the languages that the
  author names. That found one wrong link and 25 missing ones.
- The importer checks both scripts of every headword against each other, every key, and the use of
  every line of its tables.

## Build and tests

A full build (every stage of `make all`, with the real files of Git LFS) ends without an error. Its
tables were compared row by row with those of a build of main at `ed58ce55`:

- **Words and links.** `forms.csv` grows from 1,041,285 to 1,044,422 rows and `edges.csv` from 477,312
  to 479,392. All of the new rows are from this source, and no row of another source changes. Every
  old address still leads to the same word.
- **Two faults that only this comparison showed**, both repaired before the final build. The dialect
  code `kol` was already the code of Kolai Shina and moved four of its words to Dhivehi, so the new
  codes begin with `dhivehi_`. A row linked to CDIAL 13574-2 took the address `13574-2-1` from a
  Markodi word, so the settings have `legacy_ids: file-order`.
- **A change to the build.** `unify_cldf.py` now accepts a numbered head-form of a CDIAL entry
  (`id:13574-2`) in `Borrowed_From_Key` and `Variant_Of_Key`. Before, only whole entries could stand
  there, and a head-form was dropped without a message. Seven loans need it. No row of another source
  names a head-form there.
- **Meanings.** 1,964 of the new rows are linked to a concept; ten concepts are new. 112 words of
  other sources with the gloss 'itch' are now also under ITCH (CAUSE ITCHING OR FEEL ITCHY), and nine
  of them leave ITCH: `concepts.py` looks up glosses that differ only in capitals once, in the
  spelling that sorts first, and '(1) itch, …' now comes before 'Itch'.
- **Sound changes.** The Dhivehi chain now rests on 2,461 words instead of 1,293, with almost the same
  mean error (0.314, before 0.311). 1,181 derivations are new, and 19 of older Dhivehi words change.

The whole test suite ran on this build: 3,577 tests, of which 3,374 pass, 27 are skipped and 176 fail.
The same 176 fail on main. (Eleven older tests pass only when the folder of the checkout is called
`data`; they were run again in such a folder.) All 33 tests of this source pass; two of them need the
compiled tables and are skipped until `cldf/` is rebuilt. An earlier run had one more failure: loans
written as `>13474` got the tag `marked borrowing`, and `tests/test_cldf.py` pins the number of those
rows. The loans are now in `Borrowed_From_Key`, which gives the same links without the tag.

With the committed tables, as in GitHub's check, 179 tests fail: the 178 that fail on main, and
`test_grammar_gate_is_evidence_based_and_only_verified_tagless_units_are_empty`. That one looks for
the grammar labels of every source in the compiled tables, which do not have the new rows yet. It
passes on the new build.

## Not done here

- The compiled tables in `cldf/` are left to the next release build, as in pull requests 18, 19
  and 24. Only the hand-edited `dialects.csv` and `sources.bib` are changed.
- The browser database was not refreshed (gate 13).
- The links are in the source CSV and not in a sidecar (gate 9): the importer writes them from
  `links.csv`, whose lines are tied to source keys, so they survive a new run.
