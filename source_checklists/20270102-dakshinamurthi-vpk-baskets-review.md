# Dakshinamurthi's Telugu words of basket-making (2027-01-02)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries and for sources read by
OCR. Details are in the [package README](../data/other/forms/raw_data/vpk_baskets_1992/README.md); this
is the review. The source belongs to the series of which data PRs 59, 95 and 118 brought in the volumes 1, 3 and 15.
The reviews of [volume 1](20261231-krishnamurti-vpk-agriculture-review.md),
[volume 3](20270101-donappa-vpk-fisheries-review.md) and [volume 15](20270101-radhakrishna-vpk-arts-review.md)
explain the rules that all share.

| | |
|---|---|
| Source | Poranki Dakshinamurthi (ed.), *Māṇḍalika Vṛttipadakōśam*, *Mēdara - sambandhita vṛttulu* / *Basket Weaving and Other Occupations*, Hyderabad: Telugu University 1992; one scan on archive.org |
| Permission | in copyright, no licence stated. Words, places, references and origins are taken over, with meanings translated for Jambu; the Telugu definitions and the page images are not in the repository |
| Citation key | `VPK6-Telugu` |
| Installed | `data/other/forms/20270102-dakshinamurthi-vpk-baskets.csv` (7,822 rows) and `.yaml`, `append_order` 165 |
| Package | `data/other/forms/raw_data/vpk_baskets_1992/` |
| Importer | volume 1's own, set to this volume by `data/other/forms/raw_data/vpk_series.py` |
| Profile | `conversion/house.txt`; the importer transcribes the Telugu script itself |
| Tests | `tests/test_vpk_baskets_1992.py` |

## From entries to rows

The book has one alphabet, on pp. 1–286.

| rows | |
|---|---:|
| headwords (4,717), and numbered senses with places of their own | 5,956 |
| spellings that an entry only lists | 1,866 |
| **installed** | **7,822** |
| of these: linked to a DEDR or DBIA entry | 1,049 |
| of these: borrowed from a word that Jambu has (190 in CDIAL, 38 in other dictionaries, 31 in the donor tables of other sources, 2 in DEDR) | 261 |
| of these: another spelling of a row | 2,195 |
| of these: a compound that leads to its parts | 3,542 |
| of these: an origin in `Etymology` (448 from the book, 171 from Jambu) | 619 |
| faded headwords, in the audit only | 5 |

## Decisions to review

- **The number of the volume.** The book prints none. The Library of Congress counts it as volume 6, so the key is
  `VPK6-Telugu`. `WANTED_SOURCES.md` had called it volume 10, for which no evidence was found.
- **Who made a link.** The installed file has a sixteenth column, `Link_Source`. It names the published work that
  supports a link and then `claude-opus-5-6`, the version of Claude that worked it out, as
  `data/cognate-sets/README.md` asks (data PR 127). For a loan that is the dictionary that has the borrowed word. 20 loans
  lead to a word that Jambu knows only from a book on another language that borrowed it too (English *table* in word
  lists of Munda languages); such a book is not named. This was the first source of the series with that column;
  volumes 1, 3 and 15 got it with the second look.
- **Copyright.** As with the other volumes, the package has no Telugu definitions and no text of the pages. The
  reading of each line and the definitions are kept in the project's own folder.
- **Compounds lead to their parts, and a part can be a number.** More than half of the words are compounds. 1,212 of
  them have the DEDR, DBIA or CDIAL number of a part in `Derivation_Parent_Keys`. 104 have the donor of a borrowed
  part there, such as `platts1884:p0315:e015` (Hind. *tarāzū* 'scales' in *tarājusibbi* 'scale pan'). An address that
  does not exist would be dropped by the build without an error, so a test looks each of them up.
- **The book's own origins.** It prints an origin for 448 entries. 243 of them name the Telugu words that the headword
  is made of (*aḍugu + īne*), and the links to these parts cite the book first. Where an origin stands at one sense, only
  that sense has it.
- **Links are Jambu's own** otherwise, and all were chosen by hand. Eleven of them are doubtful, and so are 25 donors
  (“perhaps”). The package README names the links and the least certain donors.
- **Synonyms without an entry** stand in the note of the eight entries that name them.
- **Gaps of the scan.** Five headwords are faded, and the foot of page 280 is cut off. Nothing was guessed.

## Languages and dialects

No new language. 34 dialects of Telugu are new in `cldf/dialects.csv`, one for each place of the survey; 39 of the 73
places were visited for volume 1, 3 or 15 too and keep their dialect. 68 places have a point of their own in GeoNames
(quality B). Four are placed at the nearest town that could be identified, and Ramnagar is taken to be the quarter of
Hyderabad (C).

## Quality

- **Two readings** of line images that had been cut and cleaned in different ways. Both give the headword of 4,903 of the
  5,956 entries alike; the other 1,053 were confirmed by eye.
- **Errors that both readings share.** 366 headwords were corrected, and some 1,200 other places in the text. Most showed
  in the order of the alphabet, in references that led nowhere, and in entries that repeat the definition of another.
- **Look-alike letters in listed spellings.** A sample of 40 whole entries showed three wrong spellings in which both
  readings had the same look-alike letter. So each of the 1,870 listed spellings was set beside the recogniser's second
  choices, the headword and the usual changes of sound. 69 were wrong, and they are corrected.
- **Village numbers.** One digit in a hundred was wrong in both readings. A small network trained on the digits of the
  book found them, and the distance between two digits showed some 160 dashes that the scan has lost (`25` for `2-5`).
- **Random samples.** Two of 36 entries with all meanings and village numbers: no error. 125 links: none wrong. 170
  compounds: one wrong part, one missing, two that led to a namesake; all three kinds were then searched for everywhere.
- **Meanings beside the articles.** The meaning of every direct link was compared with the whole text of its article by a
  sentence model (LaBSE), and all links were read in that order. Two led to a namesake and are gone: *balla* 'wooden
  board', which stands under DEDR 3995 in another dictionary although that article is about the spleen alone, and *nakku*
  'ploughshare' under 'to hide, crouch' (3620). One sense of *vennu* is the ear of grain (2798) and not the back (5488).
  No sample had shown them. Volume 15 had *balla* under 3995 too until the second look at volumes 1, 3 and 15.
- **Origins beside those of the other Telugu sources.** Each word with an origin was compared with the words of the same
  form and a shared word of the meaning in Gwynn's dictionary, DEDR and volumes 1, 3 and 15. 138 pairs differed. Most are
  two numbers for one word or two right views of a compound. Four words followed the other source: *cadara* 'square mat'
  (DBIA 138), *dolla* (the same word as *jalla*, DBIA 151), *cīrcu* 'to split' (DEDR 2491) and *talagaḍa*, whose second
  part is *kaḍa* 'end, side' (1109). *janumu* and *puñjī* lost their “perhaps”.
- **Open words beside linked words of the same spelling.** Each word without an origin was set beside all words in the
  tables that are spelled like it, or like one of its listed spellings, and share a word of the meaning. Five belong to
  the entry of their twin: *ṭirri* 'fish basket' (DEDR 3262), *giḍugu* 'rain hat' (1663), *cīrika* 'half lath' (1622),
  *kūsu* 'post of a mat loom' (1878) and *dāla* 'large basket' (Turner 5537).

## Build and tests

- **Full build.** `make all` ran twice on main at `d44f88e6`, without and with this source. Both runs ended without an
  error, and `errors.txt` is empty. The tables were compared row by row. All 7,822 new rows and all 9,546 new links belong
  to this source. No other word, link or address changes. One older word gets another concept: *bāra* in Gwynn's Telugu
  dictionary moves from HIT to STROKE (OF PEN).

  | table | main | with this source |
  |---|---:|---:|
  | `cldf/forms.csv` | 2,447,987 | 2,455,809 |
  | `cldf/edges.csv` | 1,670,088 | 1,679,634 |
  | `cldf/form_concepts.csv` | 1,479,319 | 1,480,610 |
  | `cldf/dialects.csv` | 2,806 | 2,840 |

- **New links:** 2,195 variants, 1,016 derivations, 5,054 parts of compounds, 1,007 reflexes (999 of them to entries of
  DEDR, 8 to sets of DBIA and of DEDR's appendix whose source word is not known) and 274 loans (the 245 of the package
  and 29 words of the other loan sets). No word has two links except the parts of a compound. Five origins were added
  after this build: *ṭirri*, *giḍugu*, *cīrika*, *kūsu* and *dāla*, four reflexes and a loan. So was the name of the
  dictionary behind the borrowed word in the links of 42 loans (`platts1884[p. 482, entry 29]`).
- **Whole test suite on the rebuilt tables** (main at `d44f88e6` with this source): 7,438 tests pass, 30 are skipped and 4
  fail. The same four fail in the same way on tables rebuilt from main without this source: the number of second links in
  `test_kalasha.py` (256, expected 243), the comparisons of `test_burushaski_comparisons.py` (611, expected 610), a second
  form in `test_slash_alternates.py`, and the size of `cldf/edges.csv` in `test_form_source_keys.py` (91 MB without this
  source, 91.5 MB with it).
- **On the committed tables** (main at `75aef947`) the tests of the four volumes, of the tables as a whole, the source
  checklists, the dialects, the coordinates, the sound profiles and the cognate sets pass, and `make check-sources` ends
  without an error.

## Not done here

- The compiled tables in `cldf/` are left to the next release build. Only the hand-edited `dialects.csv` and
  `sources.bib` are changed.
- The browser database was not refreshed (gate 13).
- Three more volumes of the series have a scan (2, 4 and 12). They follow as sources of their own.

## Later changes

The second look at volumes 1, 3 and 15 on 2027-01-02 gave 39 more rows of this volume an origin and 14 a further part.
The figures in the table and in the decisions are the new ones, those of the build are not. The [review of volume
1](20261231-krishnamurti-vpk-agriculture-review.md#second-look-2027-01-02) describes it.
