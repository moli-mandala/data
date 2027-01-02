# Krishnamurti's Telugu words of farming (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries and for sources read by
OCR. Details are in the [package README](../data/other/forms/raw_data/vpk_agriculture_1974/README.md); this
is the review.

| | |
|---|---|
| Source | Bhadriraju Krishnamurti and Thoomati Donappa (eds.), *Māṇḍalika Vṛttipadakōśam*, volume I, *Agriculture*, second edition, Hyderabad 1974; two scans on archive.org |
| Permission | in copyright, no licence stated. Words, villages, references and origins are taken over, with meanings translated for Jambu; the Telugu definitions and the page images are not in the repository |
| Citation key | `VPK-Telugu`, which DEDR's 105 quotations from the book already use |
| Installed | `data/other/forms/20261231-krishnamurti-vpk-agriculture.csv` (12,171 rows) and `.yaml`, `append_order` 160 |
| Package | `data/other/forms/raw_data/vpk_agriculture_1974/` |
| Profile | `conversion/house.txt`; the importer transcribes the Telugu script itself |
| Tests | `tests/test_vpk_agriculture_1974.py` |

## From entries to rows

The printed dictionary has 13 chapters on 323 pages; 50 of them hold figures or notes and four are missing
from both scans. The other 269 pages give 9,421 entries.

| rows | |
|---|---:|
| headwords, and numbered senses with villages of their own | 6,766 |
| sub-entries (compounds and phrases under a headword) | 2,491 |
| kinds that an entry names in a list | 164 |
| spellings that an entry only lists | 2,750 |
| **installed** | **12,171** |
| of these: linked to a DEDR or DBIA entry | 1,036 |
| of these: borrowed from a word that Jambu has (232 in CDIAL, 83 in other dictionaries, 18 in the donor tables of other sources, 2 in DEDR) | 335 |
| of these: another spelling of a row | 3,705 |
| of these: a compound that leads to its parts (2,852), or only to the headword that it is printed under (2,320) | 5,172 |
| words of the four missing pages, from the printed index, in the audit only | 151 |

## Decisions to review

- **Copyright.** The package has no Telugu definitions and no text of the pages. This differs from the
  checklist's rule for OCR sources, which asks for the raw text beside the parsed one. The reading of each
  line and the definitions are kept in the project's own folder.
- **Villages are tags.** A word has one row with a dialect tag for each village, up to 121 of them. The app
  shows every dialect tag as a label of its own, so long lists fill the screen until the app folds them.
- **Listed spellings have no villages.** The editor counts the villages of a lesser spelling with its headword.
- **Links are Jambu's own.** The book cites no DEDR numbers. 970 words were linked by hand, where the form is
  the same but for the usual changes and the meanings clearly belong together. Nine origins were kept in spite of a
  doubt; the package README names them.
- **Who made a link** stands in the sixteenth column, as `data/cognate-sets/README.md` asks: the published work
  that supports it and then `claude-opus-5-6`, the version of Claude that worked it out.
- **Loans.** 435 rows have the tag `loanword`, by the editor's list, an origin printed at the entry, or a donor that
  was found later. 333 words have their donor in Jambu, chosen by hand.
- **Sub-entries** are derived from their headword and tagged `compound`, also where the source has a phrase. 2,852
  compounds name their parts.
- **Doubt.** The source's question marks and what is lost at the cut edges are tagged `uncertain` (353 rows).

## Languages and dialects

No new language. 124 dialects of Telugu are new in `cldf/dialects.csv`: 121 villages and three regions. 74
villages were found in GeoNames (quality B). 47 are placed by the book's own maps (C); 36 of these have no
name, because the pages that name them are missing from both scans.

## Quality

- **Samples.** Eight samples of 39 or 40 entries were drawn at random and compared with the page images, word, spellings,
  villages, references and meaning. After each one every error of the same kind was searched for in the whole volume. The eighth had no error; one compound had taken over three meanings of its headword where it has one, and six of that kind were narrowed.
  The errors of the last samples were a gloss for the wrong variety of melon (262-1-22), a misread letter that the index
  shares (264-1-25), three village numbers lost when a line was typed again (003-1-44), a gloss that said too much (303-1-07),
  a last line "19)." that had not been read (096-2-38) and a "perhaps" that the gloss had dropped (190-1-30).
- **Against the index.** 7,851 of the 9,421 entries are confirmed by the printed index. The other headwords and all
  2,750 listed spellings were looked at one by one in the page image. 204 index words had no entry at first: eight
  compounds had been lost and are in now, seven words belong to the missing pages, and the others are in the book in
  another spelling or were misread in the index.
- **Against the alphabet.** The page and the index are set in the same type and can be misread alike. The order of the
  headwords, in each chapter and in the index, showed eleven such errors that no other check had found.
- **Village numbers.** Two readers differed on 302 of 62,835 digits; all were looked at, and so were the 420 digits that
  both were least sure of. A last comparison with all four readings, two of each scan, left 158 digits on which one
  differs; two of them were wrong and one was missing. The lists in lines typed by hand were compared with both scans (four
  corrected). Some losses are alike in both scans, so they were searched for in the whole volume: a short last line that had
  not been read (ten lists completed), a dash between two numbers read as a full stop, which loses the villages in between
  (all 22,000 marks measured, eleven lists corrected), the first line of a column that runs into a curved rule (one list),
  and digits cut off at the edge of a page (27 lists are marked as incomplete and 24 as lost). 16 printed numbers exceed the number of villages in the survey; they are in the remarks.
- **Question marks.** The recogniser read the source's “?” as a digit or dropped it, in 54 places in both scans. So all of
  them were searched for by their shape: 397 stand on the pages with entries, and the entry of each was compared. In about
  40 the doubt had been missing.
- **Meanings.** The 199 groups of entries that share a meaning although their definitions differ were read again, the words
  that had been translated in an unusual way, all definitions with a rare word, long definitions with a short gloss, and the
  840 meanings that LaBSE, a model for comparing sentences of two languages, finds least like their definition.
- **References.** About 1,500 entries take their meaning from the entry that they refer to. References into another chapter,
  to nothing, or between words of unlike meaning were read on the page; 107 still name a word that is no entry on the
  scanned pages, and the audit says so.
- **Links.** 4,418 candidates were read by eye. 103 of the 105 words that DEDR quotes from the book have DEDR's own
  number.

## Second look (2027-01-02)

Large dictionaries had come into Jambu after volumes 1, 3 and 15: Gwynn's Telugu, Platts's Urdu, McGregor's Hindi,
Molesworth's Marathi, Kittel's Kannada, Praharaj's Odia and the Tamil Lexicon. So the words of the three volumes that
had no origin were gone through once more, and the older links were checked.

| rows that | volume 1 | volume 3 | volume 15 |
|---|---:|---:|---:|
| got an origin | 3,117 | 1,150 | 495 |
| of these: compounds that lead to their parts | 2,721 | 1,003 | 220 |
| of these: borrowed words that lead to their donor | 240 | 90 | 260 |
| of these: words linked to DEDR or DBIA | 156 | 57 | 15 |
| kept their origin and got a further part | 130 | 597 | 112 |
| had a wrong origin | 5 | 10 | 28 |

- **New origins.** Each open word was compared with the words of these dictionaries and of the other volumes by its
  form and its meaning, and every proposal was read with both meanings side by side. The Hindustani, Marathi, Kannada
  and Odia words that the introduction names as the source of a loan were looked up in the dictionaries of these
  languages. Compounds with one known part were sorted by the rest of the word, so that *pedda* 'big' or *inupa* 'of
  iron' was decided once for all of them, and were then set beside the same word in Gwynn's dictionary and in the
  other volumes. At the end the 5,715 words that were still open in the four volumes were set beside the linked words
  of all other languages in Jambu; about one in ten of the 700 best proposals was right.
- **Older links.** Each was set beside the text of its article, beside the word of the article that is most like it,
  and beside the origin of the same word in the other Telugu sources. Every part of a compound was compared with the
  other compounds that have it. The loans from other dictionaries were read again in these dictionaries, because Tamil
  *picāṉam*, a kind of rice, turned out to come from Telugu. This showed the wrong origins in the table, which samples
  and tests had passed. Most hung on a look-alike: *palaka* 'board' (DBIA 257) stood under 'tooth' (DEDR 3986), and
  *karakkāya* 'myrobalan' (1134) under 'rough' (1265). *balla* 'board' stood under DEDR 3995, 'enlargement of the
  spleen', because Gwynn has both meanings under one headword.
- **One set of links.** Two files in `data/other/forms/etymologies/` had given 365 words of volumes 1 and 3 the origin
  of the same word in another source on 2027-01-01. Such a file adds its parts to those that the source's own table
  gives a compound, which stops the build, and it takes the place of any other link without an error. All 365 words
  were read beside the links here. 31 had an origin or a part there that was missing here, and it was taken over. Six
  led to another word and were not, such as *teppa* 'rain cloud' to 'raft' (DEDR 3414). The others agreed, or had
  less. Both files are gone, and a test refuses a word that has links in two places.
- **Sample.** 130 of the new links, drawn at random, were read again, and none was wrong. Apart from that, nobody has
  checked them but Claude. The package READMEs list the doubtful ones.
- **Tables.** `make all` ran twice with these changes, on main at `75aef947` and at `93e3722d`, and ended without an
  error both times. The first result was compared row by row with a build of main at `d44f88e6` that had the volume on
  baskets: no word is gone, and outside the four volumes no word and no link changed, apart from Steingass's
  dictionary, which had come in between. In the second, the links of all 38,900 rows arrive, each with its
  `Link_Source`. Only four words have another link, because they stand in sets of Jambu's own (*buḍama* in j71,
  *jaṇṭa* in j74, *talaparige* and *talapaṟṟe* in j78). The four volumes have 40,782 links now.

## Build and tests

- **Full build.** `make all` on main at `3ce26882` with this source ended without an error, and `errors.txt` is empty.
  The tables were compared row by row with those of main built in the same way.

  | | main | with this source |
  |---|---:|---:|
  | `cldf/forms.csv` | 1,298,875 | 1,311,046 |
  | `cldf/edges.csv` | 580,742 | 587,872 |
  | `cldf/form_concepts.csv` | 866,597 | 868,189 |
  | `cldf/concepts.csv` | 3,404 | 3,405 |

  All 12,171 new rows, 7,130 new links and 1,592 new links to a concept belong to this source. No word, link, address or
  meaning of another source changes, DEDR's own quotations from the book included. The new links are 3,705 variants, 2,439
  derivations, 854 reflexes and 132 loans: the 95 from Turner's entries, and 37 words of the loan sets of DBIA and of
  DEDR's appendix, which the build records as borrowed. No word has two links. The new concept is JOB'S TEARS.
- **Suite on the rebuilt tables:** of the tests that GitHub runs, two failed. `tests/test_cldf.py` lists the sources
  that were read by OCR; it now accepts `VPK-Telugu` as well, before and after the next rebuild. The other,
  `test_the_snapshot_reproduces_the_installed_files` of Carter's Sinhala dictionary, fails in the same way on main at
  `3ce26882`, with its committed tables and with rebuilt ones.
- **`make check-sources`** passes, and so do the source's own 17 tests, with the committed tables and the rebuilt ones.
- **Size.** The site's database, packed for the browser, grows from 72.1 to 73.1 MB.

## Not done here

- The compiled tables in `cldf/` are left to the next release build. Only the hand-edited `dialects.csv` and
  `sources.bib` are changed.
- The browser database was not refreshed (gate 13).
- Six more volumes of the series have a scan (2, 3, 4, 10, 12 and 15). They follow as sources of their own.
