# Callewaert, *Dictionary of Bhakti* (2009): review of the ingestion (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed. The rules and tables behind these figures are described in
the [source package](../data/other/forms/raw_data/callewaert_bhakti_2009/README.md).

| | |
|---|---|
| Work | Winand M. Callewaert with Swapna Sharma, *Dictionary of Bhakti*, 3 volumes, New Delhi: D.K. Printworld, 2009 |
| Citation key | `callewaert2009` |
| Installed file | `data/other/forms/20261231-callewaert-bhakti.csv` |
| Read from | the typeset PDF at <https://archive.org/details/20231001_20231001_1754>, 2,205 pages; no OCR |
| Rights | © the author, all rights reserved. The author posted the PDF in parts on Academia and gave no licence. The PDF, the quoted verses and the longer commentary are not in this repository. |

## Counts

| step | count |
|---|---:|
| entries in the PDF | 28,595 |
| words, forms and phrases printed in them | 60,002 |
| of these, installed: 28,747 headwords and 27,844 forms under a headword | 56,591 |
| rows for them, one for each language in whose texts a form is quoted | 63,055 |
| rows for the Persian and Arabic words named as sources | 937 |
| **installed rows** | **63,992** |
| **rows in the compiled table** | **63,992** |

| language | rows |
|---|---:|
| Old Hindi | 32,579 |
| Old Awadhi | 17,056 |
| Braj | 13,306 |
| Old Punjabi | 114 |
| Persian | 551 |
| Arabic | 386 |

**Left out of the database, kept in the audit:** 3,394 idioms and phrases of several words, 17 pieces of
words such as *-की*, 92,697 citations of texts and the occurrence counts. A row cites the page and column of
the PDF. **Left out altogether:** the verses, commentary on single verses, and the scanned front matter.

## Choices to review

1. **Language.** The book labels texts, not words. The *Rāmacaritamānasa* and the *Padmāvata* count as Old
   Awadhi, seven Kṛṣṇa poets as Braj, four songs of Kevalarāma as Old Punjabi, and everything else as Old
   Hindi, which includes the Ādi Granth, Kabīr and Dādū. The last group is mixed in language.
2. **Final and medial *a*.** Every inherent *a* is written, *bhagata* and not *bhagat*, because it counts in
   the metre of these texts.
3. **ष and ङ.** ष is read *kh* and ङ is read *ṛ* where the Hindi equivalent in the bracket shows it. In 55
   forms nothing decides, and they have the usual value.
4. **Definitions that a form takes over.** A form printed without a definition takes that of the form before
   it, which is the book's own rule. Definitions that fit one verse only are marked "(contextually)" and are
   not handed on.
5. **Page numbers.** Citations give the page of the PDF, since the numbers printed in it are not those of the
   published book.

## Links

All links are the book's own, and none was inferred from similarity.

| link | rows |
|---|---:|
| variant or inflected form of another row (1,458 of them through "see X") | 20,966 |
| compound or derivative of another row | 4,154 |
| loanword from a Persian or Arabic row | 1,458 |
| reflex of a CDIAL entry (कंध, no. 2720, the only number that the book cites; two languages) | 2 |

The other 37,412 rows have no link. 1,435 rows name a Sanskrit source in `Etymology`, and many more a modern Hindi
equivalent. Matching those to Turner's headwords would need its own review and was not attempted.

## How the rows were checked

- **Decoding.** The map of the Hindi font comes from the outlines of its glyphs. About 80 words with rare or
  doubtful glyphs were compared with the page images. No glyph is left undecoded, all 42 chapters are found,
  and headwords out of alphabetical order were looked at one by one.
- **Definitions.** All were compared with the printed text for early stops, and those with remarks on a
  single verse were cut or marked.
- **Links.** About 1,500 links between words and 966 words named as a source were read through. 667 decisions
  by hand stand in six tables with their reasons; the importer stops if one no longer applies.
- **Random samples.** Three seeded samples of 20 rows each were compared with the page images. The first two
  had one error each: a verb labelled intransitive, and a definition that fitted one verse only. Both kinds
  were corrected in the whole file. The third sample, drawn afterwards, has no error.

## Not resolved

- 159 rows have no definition, and neither have 777 of the 937 Persian and Arabic rows, because the book
  gives none.
- 363 references of the form "see X" are to a different word, often a synonym. They are noted in the audit
  only.
- The text abbreviated `GD`, cited 22 times, is missing from the book's list of texts. Its words are filed
  under Old Hindi.

## Build and tests

- **Build.** All steps from `make_cldf.py` on ended without an entry in `errors.txt`. The compiled table grows
  from 1,041,285 to 1,105,277 rows. A comparison with a build of main shows that every field and link of the
  63,992 rows arrives and that no row of another source changes.
- **Meanings of other words.** 1,203 words of other sources get slightly different links in
  `form_concepts.csv`; *rice*, for example, loses its second link, to UNCOOKED RICE, and keeps RICE. None
  loses its last link. `concepts.py` looks up only one spelling of meanings that differ in capitals, the one
  that sorts first, so any new source can cause this.
- **Tests on the built tables.** 3,611 tests, of which 176 fail. The same 176 fail on main at `cfbb9cbc`. The 67
  new tests pass.
- **Profiles and settings.** `source_meta.py` passes, and `profile_policy.py check` reports the 34 violations
  in 8 older profiles that it reports on main.
- **Browser database.** A trial build in a scratch folder has 189.8 MB, and 69.6 MB when packed as the app
  packs it. Release v40 has 180.7 MB and 66.6 MB. The app's packing script refuses 70 MB or more, so this
  source and the Munda sources of pull request 24 do not fit together before aryamanarora/jambu#6, which
  removes that limit.

## Gates not run

- The compiled tables in `cldf/` are not committed, as in pull request 24.
- The browser database was not refreshed or inspected, because that is done on request.
- `audit_source_ingestions.py` was not run. Its checklists have been out of date on main since 2026-09-27, and
  a run rewrites a 62 MB archive.
