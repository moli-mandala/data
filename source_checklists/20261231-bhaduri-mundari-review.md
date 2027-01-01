# Bhaduri's Mundari dictionary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries and scanned books.
Details are in the [package README](../data/other/forms/raw_data/bhaduri_mundari_1931/README.md);
this is the review.

| | |
|---|---|
| Source | Manindra Bhusan Bhaduri, *A Mundari-English Dictionary*, Calcutta University Press, 1931, 229 pages and two pages of errata; read from the scan `dli.calcutta.10338` on archive.org |
| Licence | published in 1931, so in the public domain in the United States since 1 January 2027; the year of the author's death is not known here |
| Citation key | `BMED`, the siglum of Rau 2019, which Jambu had already for 97 words |
| Installed | `data/other/forms/20261231-bhaduri-mundari.csv` (6,691 rows) and `.yaml`, `append_order` 176; its etymology sidecar (2,818 rows); `data/other/params/20261231-bhaduri-loan-donors.csv` (329 source words), and six more in `20261231-munda-loan-donors.csv` |
| Package | `data/other/forms/raw_data/bhaduri_mundari_1931/` |
| Profile | `conversion/bhaduri-mundari.txt`, new |
| Tests | `tests/test_munda_batch_2026.py`, with the other Munda sources of the same day |

## From entries to rows

6,140 printed entries give 6,691 rows. 6,096 entries are installed, 43 repeat another one, and one has no
meaning in print. The audit has every entry with its text, its status and its rows.

| rows | |
|---|---:|
| under a Proto-Munda etymon that Rau 2019 cites the word for | 106 |
| linked to a Munda etymon through the sets of Stampe and Pinnow | 498 |
| linked to such an etymon by hand | 157 |
| borrowed from a CDIAL headword | 1,523 |
| borrowed from a source word that CDIAL lacks | 639 |
| other spellings and forms of another row | 539 |
| derived from another word | 50 |
| without a link | 3,179 |

## Decisions to review

- **Loans that the book does not mark.** Bhaduri writes `(H.)` after many words, and the preface calls these
  comparisons. So the links are Jambu's own, and the note of each says whether the book compares an
  Indo-Aryan word (518 of those to CDIAL), calls the word a loan (one) or says nothing (1,004). 135 loans
  are uncertain.
- **157 words linked by hand to a Munda etymon.** The program of `munda_etyma_1985` links a word only if a set
  cites the same word with a meaning in common. These words differ more, in spelling or in meaning, and the note
  names the word of the set. 14 are marked as uncertain because the meanings are apart.
- **`pārom` 'across, to cross'** is an uncertain loan of Sanskrit *pāram* (CDIAL 8100) here, with Rau's *pəˀt*
  'cross' as the second origin. The sound laws already list the same word of other dictionaries as "probably from
  Indo-Aryan". In Ho, Korku and Campbell's Santali it still has Rau's etymon alone, because a changed link of
  a word that is in the tables turns tests red until the next rebuild.
- **`isiŋ` 'to burn bricks or lime; to ferment'** goes with *əsin* 'cook', because Santali `isin` has both
  meanings. Five other matches of the program are refused (`munda_etyma_1985/not_linked.tsv`).
- **Words left open on purpose** may as well be native (`gāṛā` 'river', `dāru` 'tree', words for
  relatives), imitate a sound, or are compounds.
- **Entries cut in two.** 22 entries give two unrelated words under one spelling, such as `jāl` 'net; to lick'. They
  are two rows with a note, so that each can have an origin of its own. 68 headwords that a brace joins with
  another word, such as `phuslāo` with `bahakāo`, are words of their own too.
- **93 excerpts are replaced.** Jambu had them from Rau, who cites this book. The full entries take their place
  under the same etyma, and the old IDs redirect to them (`data/other/form_aliases/20261231-munda.csv`). Four
  stay: `rimil` 'cloud', which Rau cites under two etyma, `nawã` 'new' and `rukhaɽ` 'husked rice', which are
  loans here, and `pa:rom`. The sound laws name two of these by ID.

## Languages and dialects

No new language or dialect.

## Quality

- Claude read the page images. Every page was then compared with the text layer of the scan, which has the letters
  but no long marks and no dots, and four pages were read against the image a second time.
- In a sample of 20 rows drawn at random, 19 were right and one lacked a dot (`ḍudṛi` for `ḍuḍṛi`). So a program
  counted the dots and long marks of all 6,710 headwords in the image. 5,870 agreed at once, and the other 840 were
  looked at one by one: nine were wrong and are corrected. Of the 2,100 or so words of Mundari and other languages
  inside the meanings, which were all compared with the image too, two lacked a dot.
- 138 corrections are in a table of their own: 96 from the book's errata, 42 further misprints.
- **Loans.** After the proposals of the program, Claude read all 2,443 words for which it had none. About 190 more loans
  came from that. The 329 new source words were looked up on their pages.

## Build and tests

All steps of `make all` were run with the real files of Git LFS, on this branch put on main at `52e70949`, and end
without an error. Before that the tables of main at `16e31007` were built twice, with this source and without it, and
compared row by row:

- **Words and links.** `forms.csv` grows from 1,797,368 to 1,804,302 rows and `edges.csv` from 990,316 to 993,736.
  The 7,020 new rows are this source's words and its source words, and the 86 that go are replaced excerpts. Seven more
  excerpts keep their address, and all 93 old addresses lead to the new words. All 2,818 links of the sidecar arrive,
  and no word has two first links. No word or link of another source changes.
- **Meanings.** Two concepts are new, CANNON OR GUN and ORION'S CONSTELLATION. Words of other sources gain three
  links to concepts and lose eight, because the meaning of an ambiguous English word is settled by all sources together.
- **Tests.** On the new tables all 5,266 tests pass, and 30 are skipped. On the committed tables the whole suite had one
  failure, which main had too and has repaired since (`test_keed_2018.py`). `tests/test_cldf.py` lists the sources that
  were read by OCR and now allows for this one.

Then main came in once more at `48197683`, with nine pull requests. Ten loans now lead to source words that came with
them or that stood in the lists of Shina and Palula, in place of doubles in this source's own file. The 312 tests that
read the files of this source pass on top of that main.

`source_meta.py` and `etymology_assignments.py check` pass, and `profile_policy.py check` reports no violation.

## Not done here

- The compiled tables in `cldf/`, the generated checklist of this source and `cldf/references.csv` are left to the next
  rebuild. Only the hand-edited `sources.bib` is changed, and the checklist of `data/munda/forms.csv`, which has lost
  the 93 excerpts.
- The browser database was not refreshed.
- About 45 words are probably loans too, but no source word was found for them, such as `khuchrā` 'small coins' and
  `kankan` 'very cold'. They have no link.
- The words for 'threshing floor', 'cotton', 'mahua' and 'bracelet' (`kolom`, `kāsom`, `mādkom`, `sākom`) look like
  Sanskrit nouns with their ending *-am*, as `sutām` 'thread' does. Every Ho and Mundari list has them open, so they
  should be settled for all lists at once.
