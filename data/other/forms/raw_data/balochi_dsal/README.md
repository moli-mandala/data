# Five vocabularies of Balochi: Dames 1881 and 1922, Barker and Mengal 1969, Mumtaz Ahmad 1985, Collett 1986

| citation key | book | dialect | pages | entries | rows |
|---|---|---|---|---:|---:|
| `barker1969baluchi` | M. A. R. Barker and Aqil Khan Mengal, *A Course in Baluchi* (Montreal: McGill University, 1969), Appendix I | Rakhshani | 406–603 | 2,769 | 4,046 |
| `mumtaz1985baluchi` | Mumtaz Ahmad, *Baluchi Glossary, Elementary Level* (Kensington, Maryland: Dunwoody Press, 1985) | Rakhshani, and 227 eastern words | 1–151 | 2,085 | 2,128 |
| `collett1986baluchi` | N. A. Collett, *A Grammar, Phrase Book and Vocabulary of Baluchi (as Spoken in the Sultanate of Oman)* (2nd edition, 1986) | Kechi | 68–120 | 2,452 | 2,517 |
| `dames1922balochi` | M. L. Dames, *A Text Book of the Balochi Language* (Lahore, 1922) | Eastern Hill | 1–109 | 5,952 | 3,877 |
| `dames1881balochi` | M. L. Dames, *A Sketch of the Northern Balochi Language* (Calcutta: Asiatic Society, 1881) | Eastern Hill | 39–132 | with 1922 | with 1922 |

The vocabulary of 1922 is the second edition of that of 1881. 2,531 of their words stand in both and have one row,
whose `Source` names both books.

## Source and scope

- **Text:** the digital editions of Digital Dictionaries of South Asia (DSAL, University of Chicago), copied on 1 and
  2 January 2027 and used with permission via the SARVA project. `manifest.json` has the addresses and the SHA-256 of
  each `pages.tar.xz`. The pages are not redistributed: without them (`--copies FOLDER` or `$DSAL_COPIES`) the
  importer stops and says so.
- **Scans:** both books of Dames were completed and checked from scans at archive.org: `dli.csl.7738` (the same scan
  is `in.ernet.dli.2015.128786`) for 1881 and `textbookofbaloch00damerich` for 1922. DSAL's text of Dames lacks every
  entry whose headword is not directly followed by a comma (75 in 1881 and 140 in 1922, `lost_entries.txt`), the
  explanations that stand behind a brace for several words (163 and 223, `brace_groups.txt`) and page 52 of the Text
  Book. 256 entries come from the scans.
- **Included:** every word, phrase and compound of the five vocabularies.
- **Excluded:** grammars, texts and exercises of these books; the numbers of the lessons and sections behind Barker's
  words; one entry of Dames's that only sends to a word which his vocabulary does not have (`Tak`, "see Tāk").
- **Lost at DSAL and not restored:** the Arabic script of Barker and Dames.

## Files

| file | what it does or holds |
|---|---|
| `import_source.py` | the command: writes everything below that is not made by hand |
| `pages.py`, `entry.py` | cut DSAL's pages into entries |
| `barker.py`, `mumtaz.py`, `collett.py` | read an entry of each of the three courses; `course_rows.py` makes their rows and links |
| `dames.py`, `dames_books.py`, `dames_words.py` | read Dames's two books, put the scans' entries in, and join the two editions word by word |
| `dames_origin.py`, `dames_rows.py` | read what Dames says of a word's origin, and make his rows and links |
| `loans.py`, `tables.py`, `rows.py`, `letters.py`, `sounds.py` | source words of the loans, the small tables, a row, the letters of each book, a rough key for comparing words |
| `barker_typos.txt`, `mumtaz_typos.txt`, `collett_typos.txt`, `dames_typos.txt`, `dames_repairs.txt` | by hand: typing slips of DSAL's text and a few misprints, each with the right reading |
| `lost_entries.txt`, `lost_groups.txt`, `brace_groups.txt`, `printed_pages.txt` | by hand, from the scans: what DSAL's text of Dames lacks, and the printed pages of the Sketch |
| `dames_pairs.txt`, `dames_forms.txt`, `dames_additions.txt` | by hand: words of the two editions that are one although spelled differently, and what only the older one says |
| `dames_meanings.txt`, `dames_phrases.txt`, `dames_notes.txt`, `barker_notes.txt` | by hand: explanations that hold more than a meaning |
| `mumtaz_fricatives.txt` | by hand: words with θ and ð, which the book writes like s and z |
| `course_members.txt`, `course_parts.txt`, `dames_members.txt` | by hand: the word meant by a part of a phrase or compound |
| `course_formed.txt`, `dames_derived.txt`, `dames_references.txt` | by hand: words formed from other words, and the cross-references |
| `course_loans.txt`, `dames_loans.txt`, `dames_persian.txt`, `dames_origins.txt` | by hand: the source words of the loans |
| `same_words.csv` | 1,849 words that stand in two or more of the books (4,895 rows), by hand |
| `audit.jsonl` | every entry of DSAL's text and of the scans, and the rows that it has |
| `sample.csv`, `sample-review.csv`, `manifest.json` | the seeded sample of 80 rows and the verdicts on it, counts and checksums |

## Modelling

- `Entry_Key` is `<book>:<form>-<n>`, with `book` one of `barker`, `mumtaz`, `collett`, `dames`. Spaces of a phrase
  are written `_`, letters in brackets stand without them, and `n` counts the words of one spelling in the order of
  the book.
- `Form` is the spelling of the book, with one exception: what Dames sets in italics or underlines stands as one
  letter, kh as `x`, gh as `ɣ`, th as `θ`, dh as `ð`. Letters that only some speakers have stand in round brackets,
  `(h)əsp`. `Phonemic` gives the sounds of Barker's and Mumtaz Ahmad's letters, and their table form is made from it,
  because their `w`, `y`, `i`, `u` are short and long vowels as well as consonants. `conversion/barker-baluchi.txt`,
  `collett-baluchi.txt` and `dames-baluchi.txt` turn all of them into Jambu's letters.
- `Native` is the Arabic spelling, which only Mumtaz Ahmad's text has.
- **Dialects.** Dames writes the dialect of the eastern hills, Barker Rakhshani, Collett that of Kech (Turbat). Mumtaz
  Ahmad says that his glossary is based on Rakhshani, but 227 of its words have sounds that only the eastern dialect
  has (-əɣ for -əg, -ox, θ, ð, ph, th, kh): they come from the *Haft Zubani Lughat* of 1978. Their dialect is worked
  out from the sounds, and their note says so. Barker marks 28 words as Makrani and 4 as Panjguri.
- Each book has rows of its own, also for a word that the others have. `same_words.csv` tells which are the same word.
- **Phrases** (2,020) and compounds have a row of their own. A phrase that stands under two words has one.
- `Etymology` is what Dames and, in ten places, Barker say about the origin, with the names of the languages written
  out. "compare" stands where Dames only compares a word.

## Links

| kind | rows | rule |
|---|---:|---|
| `Borrowed_From_Key` | 3,871 | the word of the source language in another dictionary of Jambu: Steingass for Persian and Arabic (2,510), Mewaram for Sindhi (832), McGregor for Hindi, Urdu and English words that came through them (338), Singh, Jukes, Raverty, and 57 records of `data/other/params` |
| `Derivation_Parent_Keys`, one | 1,540 | the word that it is formed from |
| `Derivation_Parent_Keys`, several | 2,739 | the members of a phrase or compound |
| `Variant_Of_Key` | 563 | another form of the same word in the same book and dialect |
| none | 3,855 | |

- **Loans.** Dames names a language for 1,376 words, but seldom the word. The word in the dictionary was chosen by
  hand. The 2,417 loans that no book names were worked out from sound and meaning, and only where both are clear. An
  origin found for a word passes to the same word in the other books, unless one of them has an inherited form.
- **Loan or inheritance.** Balochi is an Iranian language, so that many Persian words resemble inherited ones. Taken
  as loans were words with sounds that Balochi changed or never had: *h* for old *ć* (māhī 'fish', dah 'ten'), *l* for
  *rd* (sāl 'year'), *rd* for *rt* (mard, dard), *z* for *č* (roz 'day'), *b- d- g-* for *p t k* between vowels, *b-*
  for *gw-*, *f*, *q*, *x*, and in the eastern dialect a plain *p t k* beside inherited *ph th kh*. Words whose sounds
  do not tell, such as darmān 'medicine', rāz 'secret', kār 'work', have no link. Neither have inherited words that Dames
  compares with Persian (*phanch* 'five', *buz* 'goat'): Jambu's Proto-Iranian and Proto-Indo-Iranian entries have not
  been searched for them yet.
- **Who stands behind a link** is in `Link_Source`: the book alone where it says so itself; the book and
  `claude-opus-5-6` where it names the language or the phrase and Claude chose the word; `claude-opus-5-6` alone where
  Claude worked it out from the words.
- Some 100 phrases whose only known part is the helping verb (*kanag* 'to do', *būag* 'to become') have no link.

## Checks

- Every entry of DSAL's text has a row, or `audit.jsonl` says which word it stands with.
- The two editions of Dames were compared word by word: the differences showed some 60 typing slips. Mumtaz Ahmad's
  transcription was compared letter by letter with his Arabic spelling: some 140 slips on either side.
- Rows of all pairs (loan and source word, compound and members, derived word and base, same words of two books) were
  read one by one.
- `sample.csv`: 20 rows of each book drawn by a seeded hash and read beside the text. In the last sample none of 80
  was wrong; three earlier samples had shown kinds of error that were then looked for in all rows;
  `tests/test_balochi_dsal.py` keeps them out.

```
uv run python data/other/forms/raw_data/balochi_dsal/import_source.py --copies dsal            # dry run
uv run python data/other/forms/raw_data/balochi_dsal/import_source.py --copies dsal --install
uv run pytest tests/test_balochi_dsal.py
```
