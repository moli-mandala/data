# Burrows's Ho vocabulary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries and scanned books.
Details are in the [package README](../data/other/forms/raw_data/burrows_ho_1915/README.md);
this is the review.

| | |
|---|---|
| Source | Lionel Burrows, *Ho Grammar (with Vocabulary)*, Calcutta: Catholic Orphan Press, 1915, pp. 149–183; read from the scan `hogrammarwithvoc00burruoft` on archive.org |
| Licence | published in 1915, so in the public domain in the United States; the year of the author's death is not known here |
| Citation key | `burrows1915ho`, new |
| Installed | `data/other/forms/20261231-burrows-ho.csv` (1,904 rows) and `.yaml`, `append_order` 177; its etymology sidecar (868 rows); `data/other/params/20261231-burrows-loan-donors.csv` (3 source words) |
| Package | `data/other/forms/raw_data/burrows_ho_1915/` |
| Profile | `conversion/burrows-ho.txt`, new |
| Tests | `tests/test_munda_batch_2026.py`, with the other Munda sources of the same day |

## From entries to rows

1,860 printed entries give 1,904 rows. One entry stands twice in the book. The audit has every entry with its text, its
status and its rows.

| rows | |
|---|---:|
| linked to a Munda etymon through the sets of Stampe and Pinnow | 370 |
| linked to such an etymon by hand | 174 |
| borrowed from a CDIAL headword | 255 |
| borrowed from a source word that CDIAL lacks | 69 |
| other spellings of another row | 48 |
| formed from other headwords | 315 |
| without a link | 673 |

## Decisions to review

- **Loans that the book does not mark.** All 324 links are Jambu's own, and the note of each says so. Eight are
  uncertain, such as `bengá` 'to separate' with *bhinná* (CDIAL 9498).
- **174 words linked by hand to a Munda etymon.** The program of `munda_etyma_1985` links a word only if a set cites the
  same word with a meaning in common. These words differ more, often because Ho has lost the *ṛ* of its sisters
  (`meḍ` 'iron' beside Santali *mẽṛhẽd*). The note names the word of the set. Nine are uncertain.
- **Who made the links.** The program linked 370 words, and Claude Opus 5.6 the other 498 by reading. The source of these
  ends with `claude-opus-5-6`, after the work that the link rests on.
- **Formed words.** 315 headwords are formed from other headwords of the vocabulary (`formed.csv`), and have these
  instead of an etymon. A program proposed most of them, and each was read.
- **One entry cut in two.** `bu` 'to bark; to bore' is two words, each with an etymon of its own.
- **Words left open on purpose** may as well be native, imitate a sound or are compounds. Some are left open here
  because Jambu has them open in every other Ho or Mundari list too, among them `kolom` 'threshing floor', `kádsom`
  'cotton' and `sákom` 'bracelet', which look like Sanskrit nouns with their ending *-am*. They should be settled for
  all lists at once.

## Languages and dialects

No new language or dialect. Burrows's Ho is that of the Kolhan in Singhbhum, which is also that of the Ho lists that
Jambu has.

## Quality

- Claude read the page images. Every page was then compared with the text layer of the scan, which has the letters but
  loses most dots and long marks, and the dots were checked on enlarged images. Seven headwords were wrong and are
  corrected.
- 20 rows drawn at random were compared with the pages, and all are right.
- **Loans.** After the proposals of the program, Claude read the whole list of words that had none.

## Build and tests

All steps of `make all` were run with the real files of Git LFS, on main at `3c4f1bdf` with the four parts of the pull
request that this source came in with (Burrows's Ho vocabulary, the shared origins, Ramamurti's Sora dictionary and
Tickell's Ho vocabulary), and end without an error. The tables of main alone were built too, and compared row by row.
`forms.csv` grows from 2,379,697 to 2,395,456 rows and `edges.csv` from 1,447,954 to 1,462,079.

- **Words and links.** All 1,904 words and the three source words of this source are there, all 868 links of its sidecar
  arrive, and the 48 other spellings lead to their main words. It changes no word, link or meaning of another source.
- **Tests.** On the new tables all 7,048 tests pass, and 30 are skipped.

`source_meta.py` and `etymology_assignments.py check` pass, and `profile_policy.py check` reports no violation.

## Not done here

- The compiled tables in `cldf/`, the generated checklist of this source and `cldf/references.csv` are left to the next
  rebuild. Only the hand-edited `sources.bib` is changed.
- The browser database was not refreshed.
- The grammar of the same book (pp. 1–148) has examples and word lists that are not in the vocabulary. They were not read.
