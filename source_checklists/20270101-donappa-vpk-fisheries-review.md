# Donappa's Telugu words of fishing (2027-01-01)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries and for sources read by
OCR. Details are in the [package README](../data/other/forms/raw_data/vpk_fisheries_1991/README.md); this
is the review. The source is the third volume of the series whose first volume came in with data PR 59, and
the [review of that volume](20261231-krishnamurti-vpk-agriculture-review.md) explains the rules that both share.

| | |
|---|---|
| Source | Thoomati Donappa (ed.), *Māṇḍalika Vṛttipadakōśam*, volume III, *Fisheries*, Hyderabad: Telugu University 1991; one scan on archive.org |
| Permission | in copyright, no licence stated. Words, villages, references and origins are taken over, with meanings translated for Jambu; the Telugu definitions and the page images are not in the repository |
| Citation key | `VPK3-Telugu` |
| Installed | `data/other/forms/20270101-donappa-vpk-fisheries.csv` (12,308 rows) and `.yaml`, `append_order` 163 |
| Package | `data/other/forms/raw_data/vpk_fisheries_1991/` |
| Importer | volume 1's own, set to this volume by `data/other/forms/raw_data/vpk_series.py`, which the next volumes will use too |
| Profile | `conversion/house.txt`; the importer transcribes the Telugu script itself |
| Tests | `tests/test_vpk_fisheries_1991.py` |

## From entries to rows

The printed dictionary has one alphabet on 398 pages. They give 10,313 entries.

| rows | |
|---|---:|
| headwords, and numbered senses with villages of their own | 9,279 |
| sub-entries: compounds that an entry lists without an article of their own | 982 |
| kinds that an article names in passing | 52 |
| spellings that an entry only lists | 1,995 |
| **installed** | **12,308** |
| of these: linked to a DEDR or DBIA entry | 934 |
| of these: borrowed from a word that Jambu has (250 in CDIAL, 52 in other dictionaries, 12 in the donor tables of other sources) | 314 |
| of these: borrowed from Tamil, with the DEDR entry of the Tamil word | 40 |
| of these: another spelling of a row | 3,168 |
| of these: a compound that leads to its parts (4,337), or only to the word that lists it (928) | 5,265 |
| words without a meaning in the source (12) and lost headwords (6), in the audit only | 18 |

## Decisions to review

- **Copyright.** As with volume 1, the package has no Telugu definitions and no text of the pages. The reading
  of each line and the definitions are kept in the project's own folder.
- **Compounds lead to their parts.** Nearly half of the words are compounds of another entry (*pulasavala*, a
  net for hilsa). 4,337 entries name their parts, 1,933 of them two or more. They have no etymon of their own. In
  1,385 cases a part is a number of DEDR, DBIA or CDIAL or the address of a borrowed word, because the volume has no
  entry for it or only a namesake.
- **Links are Jambu's own.** The book prints 43 origins and languages and no DEDR number. 934 words were linked to
  DEDR and DBIA and 314 to their donor by hand. Twenty words were linked in spite of a doubt; the package README names
  them. The sixteenth column names who made each link.
- **Tamil words of the border.** In Tada, Pulinjeri Kuppam and Ramachandrapuram part of the fishermen's words are
  Tamil (*kāt* 'wind', *kavuru* 'rope', *viḍiñjiveḷḷi* 'morning star'). They are not inherited in Telugu, so 40 rows,
  with a few older loans of the whole coast, have the DEDR entry of the Tamil word in `Borrowed_From_Key`. No other
  source in Jambu records a loan from one Dravidian language into another in this way yet.
- **Names of fishes** are translated by the group that the source's own words, plates and Latin names show. What
  the source does not identify is "a fish of the kavala kind".
- **Gaps of the scan.** Twelve columns are cut off at an edge (one on each of pp. 195–198, 211–214 and 291–294).
  Six headwords are lost. Seven entries have a village number that runs into the cut edge, and one more lacks a digit in the
  print. Nothing was guessed.

## Languages and dialects

No new language. 122 dialects of Telugu are new in `cldf/dialects.csv`, one for each village of the survey; nine of
the 131 villages were visited for volume 1 too and keep the dialect of that volume. 115 villages were found in GeoNames
(112 of quality B, 3 of quality C), and 16 are placed at the nearest town that could be identified (C).

## Quality

- **Two readings.** Only one scan exists, so it was read twice from line images that had been cut and cleaned in
  different ways. 9,191 of the 10,313 entries have a headword that both readings give alike; the other 1,122 were
  confirmed by eye. About 1,150 lines were typed, added or taken out by hand.
- **Errors that both readings share** do not show in such a comparison, so they were searched for by their kind in
  the whole volume: doubled letters whose second sign is lost (about 100 headwords), dashes read as full stops (about 80),
  fours read as ones (33), a broken 9 that leaves no trace, fractions (about 30), references that led to a wrong word
  (about 50 of the 265 matched by likeness), and definitions taken for a synonym because the source prints a comma
  for a colon (about 45).
- **Random samples.** 192 headwords: one error. 432 village numbers: none. 61 rows with word, spellings,
  villages, references and meaning: one error, a spelling under the wrong sense of its main word (205-1-23
  *daṇḍentāḍu*). All entries of that kind were then compared with the villages of each sense, and 18 were moved.
- **Meanings.** The groups of entries that share a meaning although their definitions differ were read again, the
  meanings that LaBSE, a model for comparing sentences of two languages, finds least like their definition, every
  "perhaps", and every English name of a fish.
- **Links and compounds.** Some 3,500 proposals were read by eye. The links were read once more from top to bottom, and all
  compounds with two parts with the meanings of both, which corrected 14. The first full build showed five links to DEDR
  entries that had no word of Telugu or of a language outside South Dravidian I, and took the reconstruction of
  that branch from the head of these entries. None of the five held: two words are Tamil, one belongs to
  another entry and two links were dropped. A test now keeps such links out.

## Build and tests

- **Full build.** `make all` on main at `f467ae3c` with this source ended without an error, and `errors.txt` is empty.
  The tables were compared row by row with those of main built in the same way. All 12,308 new rows, 9,373 new links
  and 1,085 new links to a concept belong to this source; no word, link, address or meaning of another source changes.

  | table | main | with this source |
  |---|---:|---:|
  | `cldf/forms.csv` | 1,797,006 | 1,809,314 |
  | `cldf/edges.csv` | 983,122 | 992,495 |
  | `cldf/form_concepts.csv` | 1,079,922 | 1,081,007 |
  | `cldf/dialects.csv` | 2,510 | 2,632 |

- **New links:** 3,168 variants, 3,447 derivations, 1,608 parts of compounds, 883 reflexes and 267 loans (the 261 of
  the package and 6 words of the loan sets of DBIA and of DEDR's appendix). No word has two links except the parts of
  a compound.
- **Whole test suite on the rebuilt tables:** about 5,100 tests pass and one fails,
  `tests/test_burushaski_comparisons.py::test_relationship_audit_and_review_sample_are_complete`. It fails in the same
  way on main's rebuilt tables: it wants 611 rows or more and finds 610, because #85 took Burushaski *yom* 'pair' out
  of CDIAL 10493.
- **On the committed tables** (main at `16e31007`): the tests of both volumes, of the source checklists and of the sound
  profiles pass, and `make check-sources` ends without an error.
- **Size:** the packed database of the site grows from 137.4 to 138.6 MB (app at `912fa41`).

## Not done here

- The compiled tables in `cldf/` are left to the next release build. Only the hand-edited `dialects.csv` and
  `sources.bib` are changed.
- The browser database was not refreshed (gate 13).
- Five more volumes of the series have a scan (2, 4, 6, 12 and 15). They follow as sources of their own. No scan was
  found of volumes 5–9, 11, 13 and 14.

## Later changes

With volume 15, later on the same day, three words got another origin: *udayam* 'morning' (030-1-34) is a loan of
Sanskrit *udaya* 'rising', CDIAL 1931, and no longer of *udāra*, 1944. *ṭēki* 'ray' is a loan of Tamil *tirukkai*
(DEDR 3249), and *candava* 'pomfret' one of *candraka* 'moon-shaped circle' (CDIAL 4662); both were left open at
first. So 264 rows were loans then, 226 of them from Turner's entries.

A second look on 2027-01-02 gave 1,150 more rows an origin and 597 a further part, and corrected 10. The figures above
are the new ones, except those of the build. The [review of volume
1](20261231-krishnamurti-vpk-agriculture-review.md#second-look-2027-01-02) describes it.
