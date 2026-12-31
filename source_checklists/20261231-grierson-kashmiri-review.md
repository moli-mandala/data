# Grierson's Kashmiri dictionary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and
etymological sources. Details are in the
[package README](../data/other/forms/raw_data/grierson_kashmiri_1932/README.md); this is the review.

| | |
|---|---|
| Source | George A. Grierson, assisted by Mukundarāma Śāstrī, *A Dictionary of the Kashmiri Language*, Calcutta 1916–1932; the digital edition of the Digital South Asia Library (DSAL), 1,247 pages copied on 2026-12-31 |
| Permission | via the SARVA project; the package has the text of the articles, not DSAL's pages |
| Citation key | `grierson1932kashmiri` |
| Installed | `data/other/forms/20261231-grierson-kashmiri.csv` (56,042 rows) and `.yaml`, `append_order` 137; its etymology sidecar (2,488 links) |
| Package | `data/other/forms/raw_data/grierson_kashmiri_1932/` |
| Profile | `conversion/grierson-kashmiri.txt`, new; four letters added to `conversion/cdial.txt` |
| Tests | `tests/test_koshur_1932.py`. The name says neither "grierson" nor "kashmiri", because `audit_source_ingestions.py` would list the file for every older source with one of these words in its name |

## From articles to rows

21,163 articles (18 of them stand on DSAL's page 329 more than once) have 43,406 words and phrases that are
followed by a meaning or a reference. 40,668 of these are installed. With their forms and spellings they give
56,042 rows. 224 are joined to the same word in another article, and 2,514 are in the audit only: 2,213 send
the reader to another article, 167 have no definition, 52 are about a letter, 48 are forms that the other
article has, and 34 have other reasons. The audit has every article with its words, its repairs, its rows and
the text that is not used.

| rows | |
|---|---:|
| linked to a CDIAL entry (2,412 inherited, 76 borrowed) | 2,488 |
| other spellings and forms of another row | 17,621 |
| compounds, phrases and other words derived from another row | 21,684 |
| marked as loanwords, without a link | 2,608 |
| without a link or a loan mark | 11,641 |

## Decisions to review

- **Links are Turner's.** CDIAL quotes 3,438 Kashmiri words, nearly all from this book. Each was looked for by
  spelling and meaning, and what the program could not decide was read in both books (272 decisions in
  `cdial-review.csv`). 234 were not found. No link was added that Turner does not have; new etymologies are
  a separate piece of work.
- **Two rows for these words.** CDIAL's own Kashmiri rows stay, so the same word stands twice under its entry,
  once from each book. Other sources do the same.
- **One word, two origins.** Grierson sometimes joins two words with "i.q." or "caus. of" that Turner derives
  from different entries. These 16 words (`OWN_ORIGIN` in `rows.py`) stay words of their own, with the note
  "Same as X".
- **Persian loans.** Every word that Grierson also prints in Persian letters is a loan from Persian, Arabic
  words too. The exceptions are words that Turner derives from Old Indo-Aryan.
- **Phrases are rows.** 8,471 phrases, mostly a noun with a verb, have a row of their own if the book explains
  them, because it treats them as entries. They are tagged `multiword-expression`.
- **Meanings of forms.** A case form or feminine has the meaning of its word. A cross-reference that only
  names a word with a meaning takes that meaning.
- **Doubt.** The question mark before a meaning is written "perhaps", and one before a word gives the note
  "Perhaps the same as X". 308 rows whose spelling the book doubts are `uncertain`.
- **The words of other authors.** Spellings from Elmslie, Knowles, Wade and Lawrence are rows only where the
  book enters them as words of their own, about 600.
- **521 repairs** by hand and about 1,000 by rule. The rule repairs one spelling of a word from the other,
  romanisation or Nāgarī. The audit shows each of them beside the text that DSAL has.
- **Turner's Kashmiri words.** In `conversion/cdial.txt` the rule for `ạ` wrote a letter that only looks like
  `ə`, and four letters of Kashmiri had no rule. With both put right, 66 words of CDIAL change their
  spelling (63 Kashmiri, two Prasun, one Waigali). One sound rule for Kashmiri in
  `sound_changes/rules/chains.sc` had been written for the wrong spelling and was corrected with them.

## Languages and dialects

No new language and no dialect: Kashmiri (`K`) is there already. The three conjugations are three new tags in
`cldf/tags.csv`, `Kashmiri-verb-class-1` to `-3`.

## Quality

- 13 random samples of 40 rows were read against DSAL's text. The first twelve led to corrections, each with a
  search for other cases of the same kind; the last has no error (`sample-review.csv`, `manifest.json`).
- The romanisation and the Nāgarī of every word were compared letter by letter by program, and the doubtful
  ones were read, many of them on the page image.
- 209 rows for 25 kinds of difficulty are in the tests, with every field.
- Whole classes of rows were read through: words without a meaning, words printed twice, notes, remarks on
  origin, derived words that share no consonant with their headword, and English words that no other DSAL
  dictionary has.
- The importer refuses a repair whose text is not there exactly once, a decision without an effect, a
  repeated key and a relation that points nowhere.

## Build and tests

Two full builds (every stage of `make all`, with the real files of Git LFS) end without an error. The tables of
the first, on main at `72fc524b`, were compared row by row with that main's; those of the second, on main at
`3ce26882` and with the final links, were compared with the first.

- **Words and links.** In the first build `forms.csv` grows from 1,234,811 to 1,290,853 rows and `edges.csv` from
  567,971 to 609,811. All new rows and links are from this source, and none of another source is lost. 66 words
  of CDIAL change their spelling, as said above. Kashmiri grows from 5,118 to 61,160 words. In the second all
  56,042 words are there again with 41,856 links, all 2,488 links of the sidecar arrive with their right kind,
  and no word of this source has a second, rival origin.
- **Meanings.** 18,638 of the new words are linked to a concept; twelve concepts are new. Eleven words of
  other sources gain a concept, because this source has the same meaning in another spelling ("a cow" beside
  "A cow", "a fist" beside "a ﬁst" with a ligature). For 44 others "snap" now means SNAP (OF STICK), in 35 of
  them in place of BREAK (OF ROPE). That has nothing to do with this source: `concepts.py` picks one of the
  two at random in every run.
- **Sound changes and alignments.** The chain for Kashmiri now covers 9,164 words instead of 3,470. It gives
  758 of the 2,406 new words that are linked directly exactly as they are attested (32 of 100; for the words
  that were there before it is 27 of 100), and 353 of the 3,290 other spellings and forms of such words (11
  of 100). Of the words that were there before, 924 now come out exactly instead of 920. In the other
  languages only the three respelled words of Prasun and Waigali change.
- **A second run** of the importer on the new tables gives the same files.

The whole test suite on the tables of the second build has 4,257 tests: 4,225 pass, 30 are skipped and 2 fail.
`test_carter_sinhala_1924.py::test_the_snapshot_reproduces_the_installed_files` fails on that main too, by one word
of CDIAL that data PR 50 added. `test_attestations.py::test_known_words_of_the_compiled_tables` did not know the texts
that this dictionary quotes, which data PR 52 has added since. The source was then put on main at `c65c0aab`, and the
tests that it touches were run again there (250 pass, 3 are skipped).

`make check-sources` passes, and `profile_policy.py check` reports no violation.

## Not done here

- The compiled tables in `cldf/` and the generated checklists are left to the next release build, and so is
  the browser database (gate 13).
- Kashmiri words that Turner does not quote have no origin yet, apart from the loans that Grierson names.
- The dates of the texts that the words are quoted from belong to `data/texts/`; `citations.csv.gz` in the
  package has the references.
