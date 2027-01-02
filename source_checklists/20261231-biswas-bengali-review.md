# Biswas's Bengali dictionary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and
etymological sources. Details are in the
[package README](../data/other/forms/raw_data/biswas_bengali_2000/README.md); this is the review.

| | |
|---|---|
| Source | Sailendra Biswas, *Samsad Bengali-English Dictionary*, 3rd edition, revised and enlarged by Subhas Bhattacharya with Ramen Bhattacharya, Calcutta 2000; the digital edition of Digital Dictionaries of South Asia (DSAL), 1,064 pages copied on 2026-12-31 |
| Permission | DSAL states that all rights are reserved; used with permission via the SARVA project. The page copies are not redistributed, and the audit has checksums in place of the text |
| Citation key | `biswas2000` |
| Installed | `data/other/forms/20261231-biswas-bengali.csv` (51,318 rows) and `.yaml`, `append_order` 172; its etymology sidecar (679 links) and entry texts (7,423) |
| Package | `data/other/forms/raw_data/biswas_bengali_2000/` |
| Profile | `conversion/cdial.txt`, because the importer writes Bengali in Turner's letters |
| Tests | `tests/test_biswas_2000.py` |

## From articles to rows

All 24,250 articles are in. 24,221 have a row for the word that they are about; the other 29 are about a
word that already has a row in another article. 20,622 rows are words that the book explains inside an article, 3,322
other words with the same meaning in one heading, 1,550 other spellings, 1,496 feminines and other forms, and
107 further meanings of words that refer to several homonyms. The audit has a line for every article, with its corrections, rows
and links, and the words considered for a link.

| rows | |
|---|---:|
| inherited, under an entry of CDIAL | 2,838 |
| borrowed from Sanskrit | 4,253 |
| borrowed from Persian (259), Arabic (148), Hindi (20), Portuguese (13) and other languages (10) | 450 |
| formed from a word that Turner lists | 103 |
| other spellings and forms of another row | 6,226 |
| formed from another word of the book | 22,429 |
| without a link | 15,019 |

## Decisions to review

- **All origins are Jambu's own**, made by Claude Opus 5.6, and no person has checked them. The book gives none.
  `links.csv` names for each the word that decided it: 2,832 rest on a Bengali word in CDIAL, 882 on Sen's
  dictionary and the origins that Jambu found for Sen's words, and 3,930 on a comparison with the Sanskrit words of CDIAL.
- **Loan or inherited.** Turner lists many loans without saying so. A word is a loan from Sanskrit if he or Sen
  calls it one, or if it is spelled like the Sanskrit word and has a sound that inherited words lose (ṇ, ṣ, ḥ,
  r̥, ī, ū, a single stop or *m* between vowels, a cluster).
- **Turner's own doubts.** Where he or Sen is not sure of an origin ("prob. ← Sk."), the word has the tag `uncertain` (13 words).
- **Sanskrit words that Turner names only inside an entry** (*utsuka* under \*utsukya) are linked to that entry if they
  belong to the same prefix and root. About 120 links rest on this.
- **Doubtful cases** (105) are not linked, or only to the likelier entry. `candidates.csv` marks them. Somebody who knows
  Bengali well could decide *basti* 'slum' (Sanskrit *vasati* or Hindi *bastī*), *śakta* 'hard' (Sanskrit or Persian
  *sakht*), *khād* 'alloy', *khappar*, *ḍol* and *āman* 'winter rice'.
- **Words inside an article** hang on the word that they are formed from. They have no link of their own unless
  Turner or Sen lists them.
- **`same as` and `see`.** The word takes the meaning of the other one, with a note that says so. It is a variant
  only if it is the same word in another spelling.
- **Roman spelling.** Bengali script does not show which vowels are silent, and DSAL's roman spelling writes them all. The
  importer writes those that are spoken. Wiktionary's pronunciations agree with it for 98.7% of the last vowels and 97.0% of the inner ones,
  and Sen's marks of silent last vowels for nearly every word that both books have.
- **Feminines** take over the meaning of the masculine in the same word class. 125 of these meanings were shortened by hand, because
  some senses fit only a man.
- **Register.** "High Bengali" and "formal" have the tag `formal`, "indecent" `vulgar`, "derogatory" `pejorative`.
- **2,396 corrections.** Most are DSAL's typing errors. Clear misprints of the book in English words and word classes are
  corrected as well, but its Bengali spelling is not. `corrections.csv` lists them all.
- **No page images.** DSAL has none of this book. A scan of the 2nd edition (printing of 1995) stood in, so a correction that
  the reason does not call "so in the printing of 1995" rests on the text itself.

## Languages and dialects

No new language and no new dialect. "dial." names no place in this book and is the tag `dialectal` (195 rows).

## Quality

- 21 random samples, 406 articles, were read field by field. 18 articles had a material error; the last sample, 20
  articles, has none (`sample-review.csv`). Each kind of error was searched for in the whole book.
- Systematic lists found more than the samples: every label, every word in bold type, every reference to a homonym, all
  compounds with ~, all feminines whose meaning is taken over, all words with two base words, all rare signs and spellings,
  and every English word that is not in a word list.
- Four later lists found 56 more places to correct: every label with the words beside it ("lit." is "literally" or "literary"), meanings
  whose form does not fit the word class, feminines that the book prints after the abstract noun instead of their adjective, and small words
  that fit their neighbours badly ("rate of price", "any on of"); these were compared with the scan of 1995.
- The whole text was aligned with a machine reading of the scan of 1995, and every difference that could be a typing error was
  looked at.
- Of 230 links drawn at random three were wrong. A sample of articles then showed a fourth kind of error, a loan
  from Sanskrit in place of the Bengali word that Turner lists; every word where that is possible was read, and 15 more were corrected.
- Data PR 85 gave a better reading of Turner's text when the links were finished. Every link that rests on his Bengali words was
  compared with it again, and his remarks on loans were read once more in his text: 34 links changed, one was taken out (*kerāni*,
  which he calls "very doubtful"), and three words got a link (*jhakmak*, *lei*, *benā*).
- 1,230 linked words are also in Sen's dictionary with a similar meaning and an entry of CDIAL. 1,113 lead to the same entry, and the
  other 117 were read.
- The importer refuses a correction whose text it cannot find as often as expected, a decision that has no effect, and a link
  that does not fit its row. The tests follow every row and every link into the compiled tables.

## Build and tests

All stages of `make all` were run on main at `f467ae3c` with and without this source, and the tables compared row by row. The
figures are those of the first version of pull request 93 (`c89283ac`). The corrections made after it change the meaning, tags or
base word of about 80 rows and add three rows, each derived from another word of the book.

- **Words and links.** `forms.csv` grows from 1,797,006 to 1,848,321 rows and `edges.csv` from 983,122 to 1,019,575. All
  51,315 new words, 36,453 new links and 7,423 new texts are this source's; no word, link, text, address or permanent ID of
  another source changes. Every link arrives with the relation it should have: 22,423 to the word that a word is derived
  from, 212 to the parts of compounds, 6,226 variants, 2,838 inherited and 4,703 borrowed, and 51 to a second or third
  entry. Bengali grows from 7,161 to 58,476 words.
- **Meanings.** 17,427 of the new words are linked to a concept, and seven concepts are new (ARTICHOKE, POSTCARD).
  `concepts.py` judges an ambiguous gloss by similar words of all sources, and so 64 words of other sources change, mostly
  for the better: 'lean' in ten verbs like Magahi *jʰūkal* goes from THIN (SLIM) to LEAN, 'trunk' in three Munda words like
  Mahali *śũṛ* from TREE TRUNK to ELEPHANT TRUNK, 'gum' in Hindi *gāūnd* from GUMS to RESIN.
- **Sound changes.** 3,976 derivations are new. Those of 21 older Bengali words come out differently, because `derive.py`
  chooses between noun and verb by all words of the language under an entry: 5 are closer to the word than before, 12 less close.
- **Spelling.** `errors.txt` is empty; every letter has a rule.
- **Sizes.** `form-source-keys.csv` comes to 82.5 MB and `form-id-aliases.csv` to 78.6 MB (79.7 and 76.2 without this
  source). They are not in Git LFS, and GitHub refuses a file above 100 MB; data PR 90 is open to shrink them.

The whole test suite was run on the rebuilt tables: 5,297 tests passed and 30 were skipped. One failed, in `test_burushaski_comparisons.py`:
it counts 610 rows where it wants 611. It fails on main's tables without this source too, and data PR 89 corrects it.

`make check-sources` passes. The importer, run again on the rebuilt tables, writes the same files.

The generated checklist, `source_checklists/manifest.json` and `cldf/references.csv` are left to the rebuild.

## Not done here

- The compiled tables in `cldf/` are left to the next full build, as in the other pull requests that add
  a source. Only the hand-edited `sources.bib` is changed.
- The browser database was not refreshed (gate 13).
- The appendices on the printed pages 1065–1093, among them lists of birds, animals and plants, are not in DSAL's text. They
  need a scan of the 3rd edition.
