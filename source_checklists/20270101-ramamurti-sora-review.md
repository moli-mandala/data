# Ramamurti's Sora dictionary (2027-01-01)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries and scanned books.
Details are in the [package README](../data/other/forms/raw_data/ramamurti_sora_1938/README.md);
this is the review.

| | |
|---|---|
| Source | G. V. Ramamurti, *Sora-English Dictionary*, Madras: Superintendent, Government Press, 1938, xxxi and 318 pages; read from the scan `in.ernet.dli.2015.98075` on archive.org |
| Licence | the author died in 1940, so in the public domain in India and wherever copyright ends 70 years after an author's death; in the United States it may be protected until the end of 2033 |
| Citation key | `RSED`, the siglum of Rau 2019, which Jambu had already for 112 rows |
| Installed | `data/other/forms/20270101-ramamurti-sora.csv` (12,809 rows) and `.yaml`, `append_order` 193; its etymology sidecar (1,297 rows); `data/other/params/20270101-ramamurti-loan-donors.csv` (31 source words) |
| Package | `data/other/forms/raw_data/ramamurti_sora_1938/` |
| Profile | `conversion/ramamurti-sora.txt`, new |
| Tests | `tests/test_ramamurti_sora_1938.py`, and `tests/test_munda_batch_2026.py` with the other Munda sources |

## From entries to rows

The book has 8,904 entries, and 1,129 more words stand inside them. With the plant names of appendix III, the words that
only a remark names, and those of the neighbouring languages, the audit has 10,686 records: 10,309 are installed, 238
have no meaning, 91 are the word of another entry, 31 repeat another one, and 17 are articles on single sounds.

| rows | |
|---|---:|
| under a Proto-Munda etymon that Rau 2019 cites the word for | 109 |
| linked to a Munda etymon of Stampe, Pinnow, Rau or `data/reconstructions/` | 683 |
| borrowed from a CDIAL headword | 353 |
| borrowed from a Telugu word | 133 |
| borrowed from another source word | 128 |
| other forms of another row | 3,161 |
| made of other words of the dictionary | 4,118 |
| without a link | 4,124 |

## Decisions to review

- **Origins.** A program proposed them by sound and meaning, and Claude read every proposal. The book itself marks or
  compares a loan in 391 rows; the other loans are Jambu's own, and the note of each says so. 122 links are uncertain,
  88 of them loans. Each link names the version of Claude that made it, after the work that it rests on.
- **Words made of others.** For some 1,700 of the 4,118 rows the book says what they are made of. Claude read the others.
  Where the second half is clear and the first is not, only the second is named (`dippa:di:-ne:b-ən`, a tree, has `ne:b-ən`
  'tree').
- **Short forms.** Sora compounds use short forms of nouns, and the book lists them as entries that refer to the full word.
  Each is a variant of its full word, and compounds lead to either. In two cases the book calls a word short for
  another that it does not come from, and the two stay apart: `gum-ən` and `gənur-ən` 'rain', `u:l-ən` and `uda:-n` 'mango'.
- **Letters against the print.** In a few places Claude set a letter that other places of the book show (*Spelling* in the
  README). `readings.csv`, `remarks.csv`, `links.csv` and `parts.csv` hold what was decided by hand.
- **109 excerpts are replaced.** Jambu had them from Rau, who cites this book. The full entries take their place under the
  same etyma, and the old IDs redirect to them (`data/other/form_aliases/20261231-munda.csv`). One stays: Rau cites
  *bəru:* under 'hill' and under 'forest', and the entry has the first. Six words that Rau puts in parentheses are
  uncertain.
- **The sound laws** had a reason for one of these excerpts, `ə'jo:-` 'fish': "with the ending -jo". It is taken out of
  `sound_laws/exceptions.csv`, because it named the old ID. The entry (`ramamurti1938sora:005-30`) needs it again
  once a rebuild has put it into the tables.
- **Without an entry.** Some Sora words have only a Proto-Kherwarian counterpart in Jambu, such as `bo:ŋga:-n` 'a class of
  deities' beside *\*bɔŋga*, or `aɲa:d-` 'to dry up' beside *\*añjɛd*. Others are shared by Sora and its neighbours without any
  entry, such as the words for 'earth', 'cat' and 'knee'. They have no link.

## Languages and dialects

No new language or dialect. The book's Gadaba is Gutob and its Pareng is Gorum. Words that it gives to a place, such as
the Ramagiri Agency, have a note.

## Quality

- Claude read the page images and wrote the dictionary down. The text layer of the scan is of no use for Sora words, so the
  copy was checked in other ways: a program read the letters that look alike, *ɟ* and *j* above all, and every difference was
  looked at in the image (about 520 corrections); the words after "var." and the names of languages were counted in the text
  layer, which showed what had been left out.
- 20 rows drawn at random were compared with the pages, and all are right.
- All 405 entries that say only "see …" were read: about 30 had the meaning of another word than the one meant.
- The spelling of every compound was compared with that of its parts. Some 50 had a wrong part.

## Build and tests

All steps of `make all` were run with the real files of Git LFS, on main at `3c4f1bdf` with the four parts of the pull
request that this source came in with (Burrows's Ho vocabulary, the shared origins, Ramamurti's Sora dictionary and
Tickell's Ho vocabulary), and end without an error. The tables of main alone were built too, and compared row by row.
`forms.csv` grows from 2,379,697 to 2,395,456 rows and `edges.csv` from 1,447,954 to 1,462,079.

- **Words and links.** All 12,809 words and the 31 source words of this source are there, and the 109 excerpts of Rau's
  table that it replaces are gone. All 1,297 links of its sidecar arrive, and every other spelling and every compound
  leads to its words. Apart from the excerpts it changes no word or link of another source.
- **Addresses.** 85 words of Bhaduri's dictionary that stand under an etymon of Rau get another address than in a build
  without this source, because that address counts the words that come before them. No rebuild has published them yet.
- **Tests.** On the new tables all 7,048 tests pass, and 30 are skipped.

`source_meta.py` and `etymology_assignments.py check` pass, and `profile_policy.py check` reports no violation.

## Not done here

- The compiled tables in `cldf/`, the generated checklist of this source and `cldf/references.csv` are left to the next
  rebuild. Only the hand-edited `sources.bib` is changed, and the checklist of `data/munda/forms.csv`, which has lost
  the 109 excerpts.
- The browser database was not refreshed.
- Most example sentences are left out, and so are appendices I and II, which are names of persons and villages.
- Two words can get a second hypothesis after the next rebuild. They stand under an etymon of Rau, and the address of such a
  word is settled only then: `or-` 'to plough' (`ramamurti1938sora:195-13`) may also belong to *m42*, where Rau has it in
  parentheses, and `pad-` 'to stitch leaves' (`ramamurti1938sora:200-12`) to *\*pəˀt* 'to sew, to stitch leaves' of
  `data/reconstructions/`.
- Some fifteen words that the book marks as loans have no link, because no source word was found: `kaŋgadi:-n` 'disorder,
  confusion', `ukka:-n` 'custom', `patia:n-` 'deceit'.
