# Radhakrishna's Telugu words of the arts and handicrafts (2027-01-01)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries and for sources read by
OCR. Details are in the [package README](../data/other/forms/raw_data/vpk_arts_1997/README.md); this
is the review. The source is volume 15 of the series whose first volume came in with data PR 59 and whose third
came in with data PR 95. The reviews of [volume 1](20261231-krishnamurti-vpk-agriculture-review.md) and
[volume 3](20270101-donappa-vpk-fisheries-review.md) explain the rules that all share.

| | |
|---|---|
| Source | Budaraju Radhakrishna (ed.), *Māṇḍalika Vṛttipadakōśam*, volume 15, *Kaḷalu* 'arts', Hyderabad: Potti Sreeramulu Telugu University 1997; one scan, twice on archive.org |
| Permission | in copyright, no licence stated. Words, places, references and origins are taken over, with meanings translated for Jambu; the Telugu definitions and the page images are not in the repository |
| Citation key | `VPK15-Telugu` |
| Installed | `data/other/forms/20270101-radhakrishna-vpk-arts.csv` (6,599 rows) and `.yaml`, `append_order` 164 |
| Package | `data/other/forms/raw_data/vpk_arts_1997/` |
| Importer | volume 1's own, set to this volume by `data/other/forms/raw_data/vpk_series.py` |
| Profile | `conversion/house.txt`; the importer transcribes the Telugu script itself |
| Tests | `tests/test_vpk_arts_radhakrishna_1997.py` |

## From entries to rows

The book has three parts with an alphabet each, on pp. 1–88, 115–129 and 143–252.

| rows | |
|---|---:|
| headwords (5,697), and numbered senses with places of their own | 6,334 |
| spellings that an entry only lists | 265 |
| **installed** | **6,599** |
| of these: linked to a DEDR or DBIA entry | 1,187 |
| of these: borrowed from a word that Jambu has (499 in CDIAL, 199 in the donor tables of other sources, 133 in other dictionaries, 5 in DEDR) | 836 |
| of these: another spelling of a row | 275 |
| of these: a compound that leads to its parts | 3,133 |
| of these: the donor word, or the borrowed part of a compound, named in `Etymology` | 1,114 |
| lost headwords (16) and a word without a meaning in the source, in the audit only | 17 |

## Decisions to review

- **Copyright.** As with volumes 1 and 3, the package has no Telugu definitions and no text of the pages. The
  reading of each line and the definitions are kept in the project's own folder.
- **Compounds lead to their parts, and a part can be a number.** Nearly half of the words are compounds. This volume has
  fewer simple words of its own than the one on fishing, so 1,400 compounds have the DEDR, DBIA or CDIAL number of a
  part, or the address of a borrowed word, in `Derivation_Parent_Keys`, and 528 have nothing else there.
- **Compounds with a borrowed part.** 70 words such as *tīgacemkō* 'wire spangle' (Telugu *tīga* 'wire', Hindustani
  *camkī*) are tagged `compound` and not `loanword`. `Etymology` says “with Hind. camkī (Jambu, Claude Opus 5.6)”.
  `vpk_series.py` has the rule.
- **Donors that Jambu lacks are named as text.** English and Hindustani words of workshops and the stage
  (*ṭarpeṇṭayin* 'turpentine', *turra* 'feather in a crown', Hindustani *turrā*) mostly have no entry in Turner's
  dictionary. Their donor stands in `Etymology`, marked “(Jambu, Claude Opus 5.6)” because the book does not say it.
  Where Platts's dictionary or the donor tables of other sources have the word, the row leads to it.
- **Links are Jambu's own.** The book names a foreign word for 90 entries and has no other etymology. All links were
  chosen by hand. Seven links and 51 donors (“perhaps”) are doubtful; the package README names the links and the least
  certain donors.
- **Four southern words.** *yāḷi*, the lion's head of a vina, *vēlu*, the spear of Subrahmanya, *koḍupu* 'drumstick'
  and *bāḍiśa* 'adze' lead to their DEDR entries as loans, because these entries have words of the southern branch
  only.
- **Synonyms without an entry** stand in the note of the entry that names them (331 names in 298 entries). They are no
  rows of their own, because the book gives neither a meaning nor places for them.
- **Gaps of the scan.** Pages 61 and 71 are missing and page 33 is cut, with 16 headwords. Nothing was guessed.
- **Three origins in volume 3.** *udayam* 'morning' (030-1-34) is a loan of Sanskrit *udaya* 'rising', CDIAL 1931, and no
  longer of *udāra*, CDIAL 1944. Two doubtful origins that were left open there are linked now: *ṭēki* 'ray' as a loan of
  Tamil *tirukkai* (DEDR 3249), and *candava* 'pomfret' as one of *candraka* 'moon-shaped circle' (CDIAL 4662), from which
  Sen derives Bengali *cāndā*, a fish.

## Languages and dialects

No new language. 47 dialects of Telugu are new in `cldf/dialects.csv`, one for each place of the survey; 23 of the 70
places were visited for volume 1 or 3 too and keep their dialect. 64 places were found in GeoNames or Wikipedia (quality B), and
six are placed at the seat of their mandal or district (C).

## Quality

- **Two readings** of line images that had been cut and cleaned in different ways. Both give the headword of 5,684 of the
  6,334 entries alike; the other 650 were confirmed by eye.
- **Errors that both readings share.** The bold type of the headwords makes some letters alike in this scan (*na* and *va*, *sa*
  and *pa*, *nu* and *ma*, *ṭha* and *ra*). Three comparisons showed them: the order of the alphabet in each part, the
  references in plain type, and a model of Telugu spelling. 465 headwords were corrected.
- **Words without an origin** turned out to be a good list for misread headwords, because a loan or a compound
  whose parts fit its meaning is rarely read wrong. All were read twice.
- **Random samples.** 93 rows with word, spellings, places, references and meaning: one wrong meaning. 160 lists of
  places: no error. 130 meanings: one slightly wrong. 170 compounds: one wrong. 260 named donors: none.
- **What the sample of rows showed to be missing.** 331 synonyms without an entry had been left out of the notes, and four
  spellings and five references were hidden behind a comma or run together with their label. All entries were then
  searched for both, and a test keeps them.

## Build and tests

- **Full build.** `make all` on main at `e4232e09`, the commit that #113 rebuilt the tables from, with this source ended
  without an error, and `errors.txt` is empty. The tables were compared row by row with those of #113. All 6,599 new rows
  belong to this source, and so do 6,787 of the 6,791 new links. The other four are the new origins in volume 3
  (*candava* twice, *ṭēki*, and *udayam*, whose old link to 1944 goes). No other word, link or address changes. One older
  word gets another concept: Pattapu *nusulu* 'light' moves from LIGHT (RADIATION) to LIGHT (WEIGHT), which is right, because
  it stands beside *boluvu* 'heavy' in its list.

  | table | main | with this source |
  |---|---:|---:|
  | `cldf/forms.csv` | 1,940,276 | 1,946,875 |
  | `cldf/edges.csv` | 1,116,447 | 1,123,237 |
  | `cldf/form_concepts.csv` | 1,164,706 | 1,165,306 |
  | `cldf/dialects.csv` | 2,635 | 2,682 |

- **New links:** 275 variants, 1,078 derivations, 3,684 parts of compounds, 1,140 reflexes (1,134 of them to entries of
  DEDR, 6 to sets of its appendix whose source word is not known: *gadde*, *kaḍḍī* and *gūṭam*) and 610 loans (the
  577 of the package and 33 words of the loan sets of DBIA and of DEDR's appendix). No word has two links except the
  parts of a compound.
- **Whole test suite on the rebuilt tables:** 5,685 tests pass, none fails and 30 are skipped.
- **On the committed tables** (main at `0b444344`): the tests of the three volumes, of the source checklists, the
  dialects, the coordinates and the sound profiles pass, and `make check-sources` ends without an error. The generated
  checklist of volume 3 and its line in `manifest.json` were brought up to date, because three more of its rows are
  tagged as loans now.

## Not done here

- The compiled tables in `cldf/` are left to the next release build. Only the hand-edited `dialects.csv` and
  `sources.bib` are changed.
- The browser database was not refreshed (gate 13).
- Four more volumes of the series have a scan (2, 4, 6 and 12). They follow as sources of their own.

## Later changes

A second look on 2027-01-02 gave 495 more rows an origin and 112 a further part, and corrected 28. The figures above
are the new ones, except those of the build. The [review of volume
1](20261231-krishnamurti-vpk-agriculture-review.md#second-look-2027-01-02) describes it.
