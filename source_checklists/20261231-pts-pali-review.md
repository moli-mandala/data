# The Pali Text Society's Pali–English Dictionary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and etymological sources. The
[package README](../data/other/forms/raw_data/pts_pali_1921/README.md) explains the files and how an article is read; this is
the review.

| | |
|---|---|
| Source | T. W. Rhys Davids and William Stede, *The Pali Text Society's Pali–English Dictionary*, Chipstead: Pali Text Society, 1921–1925; the digital edition of the Digital South Asia Library (DSAL), 733 pages copied on 2026-12-31 |
| Licence | CC BY-NC 3.0, given by the Pali Text Society on 10 May 2013 (<https://palitextsociety.org/copyright-information/>). DSAL's edition is used with permission via the SARVA project; the page copies are not redistributed |
| Citation key | `rhysdavids1921` |
| Installed | `data/other/forms/20261231-pts-pali.csv` (19,623 rows) and `.yaml`, `append_order` 160; its etymology sidecar (172 links) and entry texts (3,145) |
| Package | `data/other/forms/raw_data/pts_pali_1921/` |
| Profile | `conversion/pts-pali.txt`, new |
| Tests | `tests/test_pts_pali_1921.py` |

All rows are Pali (`Pa`). No language, dialect or tag is new.

## From articles to rows

The 16,280 articles of DSAL's text give 15,769 rows for headwords, 691 for other spellings in a heading and 3,163 for forms and
derived words that an article names inside. 511 articles are in the audit only: 253 readings that the book itself doubts or
rejects, 233 references to an article that has the word already, and 25 letters, affixes, sounds, roots quoted from
grammarians and one word that occurs only negated. The audit has every article with its text, status, rows and link.

| rows | |
|---|---:|
| inherited, under a CDIAL entry | 5,461 |
| under several CDIAL entries (sidecar) | 85 |
| borrowed from Sanskrit | 7 |
| forms and spellings of another row | 3,937 |
| derived from another word | 5,193 |
| compounds of several Pali words | 3,649 |
| without a link | 1,291 |

## Decisions to review

- **Three sources of links.** (1) CDIAL prints the same Pali word with a like meaning. (2) The book's bracket names the Sanskrit
  headword or the Pali words that the word is formed from. (3) For 2,936 articles the Pali base was chosen by hand, that is, by
  Claude. In about 1,000 of them the bracket names the base in a way that no rule can read. In about 1,930 the book gives only a
  root ("fr. ava + man"), the Sanskrit word ("Sk. dūṣaka") or no origin, and the base is the verb with that prefix and root, or
  the word from which it is plainly formed. `Etymology` always has the book's own words, and `editorial.csv` lists every choice.
- **CDIAL before the bracket.** In 99 articles the bracket names the Sanskrit word of another entry than the one where CDIAL has
  the Pali word. CDIAL's place is taken, because it is the later work, and the audit marks the difference.
- **Doubt.** 205 claims with "?", "perhaps", "probably" or an alternative are in the audit and not linked.
- **Words without a link.** 1,291 articles have none. In 970 of them the book has a bracket, but it only compares other languages,
  names a root that no Pali word shows, or gives no single answer.
- **Loans.** Six words are borrowed because CDIAL's text says "← Sk." (*brahma, brāhmaṇa, bhasma, kiriya*, and with a question mark
  *āyasmant* and *indriya*); the seventh is *rasmi*, the learned doublet of *raŋsi*. The book itself marks no word as a loan.
- **Forms with an entry of their own.** CDIAL lists many causatives and passives apart from the simple verb. Such a form stands
  under its own entry (*vaḍḍheti* 11382, *vaḍḍhati* 11376), and `Notes` names the verb. All 91 were read.
- **Blank meanings.** 317 rows have none, most of them passives and causatives. The meaning of the simple verb would be wrong
  there. The 264 articles that only name a form ("aor. of X") and the 590 that refer to another spelling take the meaning of X.
- **Gender.** Nouns printed without a gender have none, although nine in ten are masculine where CDIAL tells.
- **Compounds and phrases** stand in the entry texts and not as rows of their own (11,770 lines).
- **Repairs.** 507, each decided on the image of the printed page; 123 of them correct the book itself (`corrections.csv`).
- **Two rows for the same word.** CDIAL's own Pali rows stay, so a word that both books have stands twice under its entry. Other
  sources do the same.
- **Spelling.** The profile writes Pali as CDIAL's rows are written: *ē* and *ō* except before two consonants. `Original` has
  the book's spelling.

## Quality

- Fifteen random samples, 590 articles, were read field by field against the source text, two of them (54 articles) against the
  printed page. They showed 13 errors, each corrected with its whole class before the next draw. The last sample, 30 articles,
  has none (`sample-review.csv` has its first 20).
- A script compared the English words of every article with those of its rows, and the 2,550 places where they differed were read.
  That completed or corrected some 140 meanings, such as "the rainy season" under *vassa*, and freed 31 headwords from the meaning
  of a compound inside their article.
- The 1,049 meanings of forms inside an article that differ from their headword's were read a second time, and all meanings were
  searched for words that speak about grammar or use. Some 40 held a remark or a fragment, such as "only in" under *nippīḷiyati*
  and "a meaning restricted to the Jātakas" under *pura*, and were corrected.
- All 11,700 lines of the entry texts were searched for phrases that have lost their headword or carry the meaning of a
  neighbouring word, and some 200 corrected. A random sample of 100 lines then had no wrong meaning.
- All headwords were compared with the scan. All meanings were read, and so were all links between words whose meanings share no
  word, all homonyms, all rows without a meaning, the articles left out and the articles that only refer to another one.
- The profile gives the same spelling as CDIAL for 5,337 Pali words that both have.
- The importer refuses a repair whose text it cannot find exactly once, a decision that has no effect, a CDIAL number that is no
  main entry and a key that is used twice. The tests follow every key and every link of the sidecar to its row.

## Build and tests

All stages of `make all` were run on main at `ccb948df` with and without this source, and the tables compared row by row.

- **Words and links.** `forms.csv` grows from 1,602,718 to 1,622,341 rows and `edges.csv` from 863,787 to 886,084. All 19,623
  new words, 22,297 new links and 3,145 new texts are this source's; no word, link or address of another source changes. Every
  link arrives with the relation it should have: 5,633 reflexes, 7 loans, 3,937 variants, 5,193 derived words and 7,527 parts
  of compounds. Pali grows from 7,083 to 26,706 words.
- **Dates.** `attestations.py` finds a text for 16,507 of the words and a year for 16,303 of them.
- **Meanings.** 9,653 of the new words are linked to a concept; two concepts are new. For 11 older words such a link changes
  (6 moved, 5 lost), because `concepts.py` settles ambiguous English words, such as *letter* or *state*, by the similar words of
  all sources.
- **Sound changes.** 7,810 of the new words get a derivation from their older form. The Pali chain rests on 14,831 words
  instead of 7,021, and its mean error goes from 0.087 to 0.109. The derivations of 47 older Pali words change, because that
  step prefers the rules that more words follow. No other language is touched.
- **Spelling.** `errors.txt` is empty; every letter has a rule.
- **A second run.** The importer gives the same files again, and the same rows when it reads the new tables.
- **Tests.** The whole suite passes on these tables: 4,638 tests, with 30 skipped because they need a book that the repository
  does not have, or another kind of build. An earlier run on built tables had found five words with an asterisk that
  `attestations.py` dated by passages of their other forms; those passages now have the role `form`.
- **With main at `8731951d`.** That main has rebuilt tables (#75), Molesworth's Marathi dictionary (#77) and new heads for
  Dravidian and Burushaski entries (#76, #74). The importer gives the same rows and links on its tables, and the suite passes
  (4,810 tests). `make all` runs through on it with this source, every link arrives, `errors.txt` is empty, and the suite
  passes on those tables as well (4,815 tests).

## Not done here

- The compiled tables in `cldf/` and the generated checklist are left to the next rebuild. Only `cldf/sources.bib` is changed there.
- The browser database was not refreshed (gate 13).
