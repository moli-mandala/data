# Turner's Nepali dictionary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and
etymological sources. Details are in the
[package README](../data/other/forms/raw_data/turner_nepali_1931/README.md); this is the review.

| | |
|---|---|
| Source | Ralph Lilley Turner, *A Comparative and Etymological Dictionary of the Nepali Language*, London 1931; the digital edition of Digital Dictionaries of South Asia (DSAL), 654 pages copied on 2026-12-31 |
| Permission | via the SARVA project; the page copies are not redistributed |
| Citation key | `turner1931` |
| Installed | `data/other/forms/20261231-turner-nepali.csv` (27,305 rows) and `.yaml`, `append_order` 115; its etymology sidecar (505 links) and entry texts (5,146) |
| Package | `data/other/forms/raw_data/turner_nepali_1931/` |
| Profile | `conversion/cdial.txt`, as for CDIAL's own Nepali words |
| Tests | `tests/test_turner_nepali_1931.py` |

## From articles to rows

26,504 articles of DSAL and one that only the printed corrigenda have give 26,258 rows for headwords,
797 for other spellings, 136 for inflected forms and 114 for the second word that a cross-reference
names. 239 articles of the Addenda join the row of the word they supplement, and eight headings are no
words. The audit has every article with its text, its status, its rows and the links considered.

| rows | |
|---|---:|
| inherited, under a CDIAL entry | 4,406 |
| borrowed from a CDIAL headword | 1,820 |
| linked in the sidecar (102 inherited, 296 borrowed) | 398 |
| other spellings, forms and phrases of another row | 7,066 |
| derived from another word | 3,135 |
| compounds of several Nepali words | 832 |
| marked as loanwords, without a link | 4,231 |
| without a link or a loan mark | 5,417 |

## Decisions to review

- **CDIAL before the bracket.** Where CDIAL has the same Nepali word with the same meaning (4,614
  articles), its entry is taken, because it is Turner's later judgement. In 125 of the linked articles
  the bracket of 1931 names another entry. The audit marks them, and the bracket stays in `Etymology`.
- **A loan if either book says so.** CDIAL lists 68 words among the inherited ones, without a remark,
  that the bracket plainly calls loans (`kero` 'plantain', "lw. EH. or Bi."). They are borrowed here,
  while CDIAL's own rows still say inherited. About 60 others are loans by CDIAL's text alone, such as
  `cã̄d` "← H.", and the compiled table often lacks that remark. Three words are inherited because CDIAL
  takes the loan back: `jwālo` ("wrongly ← Sk."), `juwān` and `seu`.
- **Pairs.** Ten cross-references have a row of their own because only one of the two spellings is a
  loan: `tāṛ` is Hindi, and `tār`, "v. `tāṛ`", is the Nepali form.
- **Two rows for these words.** CDIAL's own Nepali rows stay, so the same word stands twice under its
  entry, once from each book. Other sources do the same.
- **Decisions by hand.** 389 articles have a parent chosen by hand, 45 have none although the rules
  found one, and 31 are marked as loans. `editorial.csv` gives the reason for each.
- **Doubt.** 930 claims with "perh.", "prob." or "?" are in the audit and are not linked.
- **Loans without a link.** Most are from Persian, Arabic and English, or from Sanskrit words that are
  no headwords of CDIAL (2,508 rows). They have the tags `loanword` and `loan:<Language>`.
- **1,641 repairs.** Each was decided on the image of the printed page. 33 of them correct the book
  itself. `corrections.csv` lists them all.
- **Devanagari.** `Native` is written from the roman headword and not copied from DSAL, whose
  Devanagari has more typing errors.
- **Meanings of cross-references.** `X, v. Y` has no meaning of its own in the book and takes that of
  `Y`.

## Languages and dialects

No new language. Three dialects are new in `cldf/dialects.csv`, after Turner's labels W., E. and Darj.:
Western (86 rows), Eastern (11) and Darjeeling (105). Only Darjeeling has coordinates. His Tarai is
CDIAL's `cdial-N-tarai` (60 rows).

## Quality

- Nine random samples, 284 articles, were read field by field against the source text, one of them
  against the printed page. They showed four errors, each corrected before the next draw. The last three
  rounds, 80 articles, have none (`sample-review.csv`).
- Every page was aligned with the machine-read text of two scans, which found the dropped passages,
  most of the mistyped words and the words that run together.
- All links between words whose meanings share no word were read, and so were all Nepali words of CDIAL
  that no link reached and every remark on a loan or another origin that CDIAL's text has beside a
  Nepali word.
- The importer refuses a repair whose text it cannot find exactly once and a key that is used twice,
  and it names every line of `editorial.csv` that has no effect. The tests follow every key and every
  link of the sidecar to its row.

## Build and tests

A full build (every stage of `make all`, with the real files of Git LFS) ends without an error. Its
tables were compared row by row with those of a build of main at `cfbb9cbc`:

- **Words and links.** `forms.csv` grows from 1,041,285 to 1,068,590 rows and `edges.csv` from 477,312
  to 495,908. All of the new rows are from this source, and no row or link of another source changes.
  Every old address still leads to the same word. All 505 links of the sidecar arrive.
- **Meanings.** 11,611 of the new rows are linked to a concept; three concepts are new. Nine words of
  other sources gain a link to FIRE or RING, and none loses one.
- **Sound changes.** The Nepali chain rests on 11,707 words instead of 5,312, and its mean error goes
  from 0.212 to 0.224. 6,395 derivations are new, and 22 of older Nepali words change.
- **A second run** of the importer on the new tables gives the same rows, links and texts.

The whole suite on these tables has 3,635 tests. 176 fail or stop with an error, and every one of them
fails on main too. The 91 tests of this source pass. On the committed tables, as in the automatic check
of a pull request, two more fail than on main, because those tables do not have the new rows yet:

- `tests/test_source_checklists.py::test_grammar_gate_is_evidence_based_and_only_verified_tagless_units_are_empty`
- `tests/test_manual_survey_etymologies.py::test_source_owned_links_do_not_depend_on_duplicate_overlay_rows`

`make check-sources` passes, and `profile_policy.py check` reports the 34 violations that main has.

## Not done here

- The compiled tables in `cldf/` are left to the next release build, as in pull requests 18, 19
  and 24. Only the hand-edited `dialects.csv` and `sources.bib` are changed.
- The browser database was not refreshed (gate 13). It would pass the limit of 70 MB in the app's
  `pack_db.mjs`, which the app's pull request 6 removes.
