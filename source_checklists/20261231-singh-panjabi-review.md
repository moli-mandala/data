# Singh's Panjabi dictionary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and
etymological sources. The
[package README](../data/other/forms/raw_data/singh_panjabi_1895/README.md) explains the files and how an
entry is read; this is the review.

| | |
|---|---|
| Source | Bhai Maya Singh, *The Panjabi Dictionary*, Lahore: Munshi Gulab Singh & Sons, 1895, 1,221 pages; the digital edition of Digital Dictionaries of South Asia (DSAL), copied on 2026-12-31 |
| Permission | via the SARVA project; the page copies are not redistributed |
| Citation key | `singh` |
| Installed | `data/other/forms/20261231-singh-panjabi.csv` (36,084 rows) and `.yaml`, `append_order` 142; its etymology sidecar (514 links) and entry texts (4,238) |
| Package | `data/other/forms/raw_data/singh_panjabi_1895/` |
| Profile | `conversion/singh.txt`, new |
| Tests | `tests/test_singh_panjabi_1895.py` |

## From entries to rows

The book has 28,874 entries. They give 29,982 rows for headwords and 6,102 for compounds that have a word
class of their own. 4,315 phrases with a verb and 1,304 proverbs and examples are in the texts of their
headword. Every one of these is a line of the audit, with what became of it and the links considered.

| rows | |
|---|---:|
| inherited, under a CDIAL entry | 5,807 |
| borrowed from a CDIAL headword | 238 |
| linked in the sidecar (171 inherited, 159 borrowed) | 330 |
| other spellings of another row | 7,798 |
| formed from another row, nearly all compounds | 5,575 |
| marked as loanwords, without a link | 1,179 |
| without a link or a loan mark | 15,157 |

5,249 words of the last two groups got an origin afterwards; `20261231-origins-review.md` says how.

## Decisions to review

- **What the labels mean.** The book never explains (M.), (Poṭ.), (K.) and (V.). They are read as
  Multani, Pothohari, Kangri and "also said with v". The preface thanks O'Brien for his glossary of
  Multani, and CDIAL has 60 of its 70 Kangri words under the same entries as the (K.) words of this book.
- **Labelled senses are words of their own.** A sense marked (M.) is a row of Saraiki with the dialect
  Multan, one marked (K.) a row of Kangri, and so on. The unmarked senses stay Panjabi.
- **Compounds are rows, phrases with a verb are texts.** The dividing line is the word class that the book
  prints. A compound is linked to its headword only. Its second part is not looked up.
- **The book decides which spellings belong together, the meanings decide against it.** "i. q. X" and
  "see X" often name a word that is only similar, such as a noun and its diminutive. Where the forms or
  the meanings differ, both stay words of their own.
- **Meanings taken over.** An entry that only says "see X" gets the meaning of X. 199 references name the
  wrong word or several, and were decided by reading.
- **CDIAL prints the same word.** That is the basis of nearly all links: Turner took his Panjabi words
  from this book. A similar word that he does not quote has no link. 1,854 cases were read one by one, and
  575 words that look like one of his are refused because they mean something else.
- **Loans.** 473 of the linked words are loans. 276 keep the sounds of the Sanskrit word from which the
  book derives them, 148 are loans by Turner's own words ("← H.", "→ P.") and 49 by CDIAL's table. The 26
  that he calls perhaps a loan have the tag `uncertain`. "Corrupted from the Persian word …" is often a
  guess of the book; where Turner has the word as inherited, his placing stands and the guess stays in
  `Etymology`.
- **Loans that the compiled tables lack.** Turner names about 50 of these words only behind an arrow, as in
  "H. *hāthī* (→ P. *hāthī*)". They are linked from his text, to words of the same entries as in pull request 50.
- **Six entries hold two unrelated words** without saying so, such as ḌÁLÍ 'branch' and 'basket'. Each is
  two rows. `homographs.csv` lists all 287 places where one headword gives several words.
- **Two rows for these words.** CDIAL's own Panjabi rows stay, so the same word stands twice under its
  entry, once from each book. Other sources do the same.
- **Misprints of the book are corrected**, not only those of the digital text: 1,420 places in the entries,
  1,193 headwords, 593 English and 317 Latin words. The tables keep the old reading beside the new one.
  Spellings that were usual in 1895 stay.
- **129 rows have no meaning.** The book prints none for 116 words, and 13 are other spellings of these. The
  definition of BAṆḌAR (p. 90) breaks off after its first word.

## Languages and dialects

Nothing new. Panjabi has 32,481 rows, Saraiki 2,640 (all with the dialect Multan), Kangri 501 and
Pothohari 462.

## Quality

- **Headwords.** The roman and the Gurmukhi of every headword were compared letter by letter. 27,251 agree,
  and the other 1,621 were read on the page image.
- **Text.** Every page was aligned with the machine-read text of a scan of the 1961 reprint. All plant,
  animal and place names and lists of the rare words, letters and labels were read. The page image decided.
- **References.** Every "see" and "same as" was followed to its target and the meanings at both ends
  compared. This found 158 words with a wrong meaning, such as the plant GAJPÍPAL as 'elephant'.
- **Links.** 1,854 links and refusals were read one by one (`link-decisions.csv`). The other 6,305 links
  rest on the rule that the word and its meaning agree with CDIAL's.
- **Samples.** 458 entries were compared with the page image, 400 of them in 20 random rounds. 15 had a
  material error, each corrected in the whole book before the next round. The last round has none, but the
  last five together had 3 in 100, so a small share of the other entries will still have a slip.
- The importer refuses a correction whose text it does not find, and the tests name every line of a decision
  table that has no effect.

## Build and tests

`make all` was run with this source on main at `72fc524b` and ends without an error; `errors.txt` is empty.
Its tables were compared row by row with those of main without this source:

- **Words and links.** `forms.csv` grows from 1,234,811 to 1,270,895 rows and `edges.csv` from 567,971 to
  587,903. All new rows are from this source, and no word or link of another source changes. Every link
  arrives with the relation it should have, the 514 of the sidecar among them.
- **Languages.** Panjabi grows from 9,051 to 41,532 words, Saraiki from 966 to 3,606, Pothohari from 3,812
  to 4,274 and Kangri from 996 to 1,497.
- **Meanings.** 14,521 of the new rows are linked to a concept; seven concepts are new. Four words of
  another source gain a link to FIST, and none loses one.
- **Sound changes.** 8,098 of the new rows get a derivation from an older form. The Panjabi chain rests on
  14,713 words instead of 7,473, and its mean error goes from 0.225 to 0.231. The derivations of 48 older
  Panjabi words change, because that step prefers the rules that more words follow.
- **A second run** of `links.py` on the new tables gives the same `links.csv`.

The whole test suite on these tables has 4,027 tests. 4 fail, and the same 4 fail on main (pull request 47
repairs them); none is about this source. Its own 25 tests pass, and so do `make check-sources` and
`profile_policy.py check`.

A fifth test failed at first: the small word list `20230403-arora` cites this dictionary for one word, and the
audit counted all 36,084 rows as that list's own. `audit_source_ingestions.py` now leaves them out there.

Until the tables are rebuilt with this source, one test fails that passes on main, because it looks for the new
rows in the committed tables:
`tests/test_source_checklists.py::test_grammar_gate_is_evidence_based_and_only_verified_tagless_units_are_empty`.
Pull request 53 lets that test wait for the rebuild.

## Not done here

- **Origins for the 15,158 words without a link or a loan mark.** CDIAL does not list them under Panjabi. They
  are looked up later, together with those of the other new dictionaries. For 408 of them the book names
  Sanskrit or Hindi, which stands in `Etymology`.
- The compiled tables in `cldf/` are left to the next rebuild, and so are this source's generated checklist
  and the manifest in `source_checklists/`.
- The browser database was not refreshed (gate 13).
- `WANTED_SOURCES.md` is unchanged. It is kept in one place while several dictionaries come in at once.
