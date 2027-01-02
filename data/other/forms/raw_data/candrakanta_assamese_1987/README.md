# *Candrakānta Abhidhāna*, the Assamese dictionary (3rd edition, 1987)

*Candrakānta Abhidhāna: A Comprehensive Dictionary of the Assamese Language*, 3rd edition, chief
editor Maheswar Neog, editor Upendranath Goswami (Guwahati: Gauhati University, 1987; xlvi + 922
pp.). First published by the Assam Sahitya Sabha in 1933. Citation key `candrakanta1987`.

## Source and scope

- **Text:** the digital edition of Digital Dictionaries of South Asia (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/candrakanta/>, 922 pages copied on 31 December 2026.
  The pages are not redistributed: `pages.tar.xz`, SHA-256
  `0b9591bd1dc9839561b2cceaa2a30b5ab17ab81e19377f94d0a23bf43fc061ca`. Without that file (`--pages`
  or `$CANDRAKANTA_PAGES`) the importer stops and says so.
- **Rights:** DSAL states: "Copyright 1962 by Assam Sahitya Sabha. No part of this material in the
  dictionary may be stored, transmitted, retransmitted, lent, or reproduced in any form or medium
  without the permission of Assam Sahitya Sabha." The text is used with permission via the SARVA project.
- **Edition:** DSAL calls the text the second edition of 1962. It is that of the third: it ends on page
  922, as the third does, while library catalogues give the second 925 pages, and it mentions Meghalaya,
  Bangladesh and Arunachal Pradesh, which were founded or named in 1970, 1971 and 1972. The note on the book
  that DSAL offers beside the text also describes the third edition.
- **No page images.** Neither DSAL nor archive.org has a scan. Every repair below rests on the text
  itself, on other Assamese dictionaries and texts, and on the order of the headwords.
- **Included:** all 26,619 entries of the 922 pages.
- **Excluded:** the front matter. 34 articles that only name a letter of the alphabet stay in the
  audit only.

## Files

| file | what it does or holds |
|---|---|
| `import_source.py` | the command: reads the pages, writes everything below that is not made by hand |
| `text.py`, `parse.py` | repair DSAL's text, cut the pages into articles and an article into its parts |
| `script.py`, `similar.py` | transliterate, and tell another spelling of a word from another word |
| `origin.py`, `match.py`, `link.py` | what a bracket claims, what CDIAL has, and which link follows |
| `rows.py`, `citations.py`, `outputs.py` | rows, quotations from old texts, audit, sample, manifest |
| `headwords.csv` | by hand: 2,329 headwords whose spelling had to be decided or corrected, with the evidence |
| `words.csv` | by hand: 3,548 other words in which DSAL's ব stands for the printed ৱ |
| `corrections.csv` | by hand: 1,169 repairs of single passages, with the reason |
| `english.csv` | by hand: 1,451 misspelled or mistyped English and Latin words, corrected wherever they stand |
| `translations.csv` | made for Jambu: English for 6,632 meanings that the book gives in Assamese only |
| `editorial.csv` | by hand: 2,094 decisions on single words, each with its reason (see below) |
| `origin-glosses.csv` | by hand: English for 196 Assamese meanings inside the brackets |
| `cdial-loans.csv` | by hand: 22 Assamese words that CDIAL's text calls loans, for certain or perhaps, with the lender |
| `titles.csv` | by hand: the 207 ways in which the quotations name their texts |
| `citations.csv` | which word is quoted from which old text |
| `audit.jsonl.gz` | every entry of DSAL: its text, what became of it, its words, rows, origins, links and the links not taken |
| `sample.csv`, `sample-review.csv`, `manifest.json` | the seeded sample, the verdicts on it, counts and checksums |

The import stops if a row of a table made by hand no longer fits the text.

`editorial.csv` names an article (`page`, `entry`), a word of it (blank for the headword) and a field:

| field | value |
|---|---|
| `link` | the origin: `reflex 8835`, `borrowed 9430`, `same 6906` (the word that CDIAL prints in that entry), `loan` (a loan without an entry), `own` (formed in Assamese) or `none` |
| `article` | whether a word is the `same` as an article with this spelling, or an`other` word |
| `base` | the article that the bracket means, where several have that spelling |
| `see` | the word or article that a cross-reference means |
| `gloss`, `translation`, `tags`, `notes`, `language` | what the column holds instead of what the program would put there; `language` also for a further spelling |
| `uncertain` | why a spelling or an origin is not certain: a note, and the tag of that name |
| `origin` | the bracket in a form that the program can read |
| `spelling`, `synonym` | whether a further word at the head of an article is a spelling of it or another word |
| `takes`, `back` | which of the numbered meanings behind a derived word are its own, and from which on they belong to the headword again |
| `of` | the word that a feminine form belongs to |

## DSAL's text and its repairs

- **ৱ is typed ব, and the vowel sign ৃ is typed ৱ**, everywhere. ৃ is restored by rule. The printed ব or
  ৱ is decided word by word: from the place of a headword in the alphabet, because the book files ৱ
  after ল and ব after ফ, from the letters beside it, and from counts in other Assamese texts. These were
  the Assamese Wikipedia, Wikisource and Wiktionary, the spelling list of LibreOffice, *Hema Kosha* (1900),
  Rajkhowa's *Asamīyā Khaṇḍavākya-koṣ* (2nd edition, 1961), *Asamiyā Abhidhāna* (4th edition, 1970) and
  Jagannath Sarma's dictionary of synonyms (2009). 21 words stay undecided, and their notes say so.
- **Ligatures:** স্থ is typed স্হ, ন্থ is ন্হ, স্তু is স্ত্ত, ন্তু is ন্ত্ত and ৰ্য্য is ৰ্ষ্য. These are restored
  by rule too.
- **Headwords** that stand out of the alphabet were checked one by one. 588 have a typing slip.
- **Lost articles:** 49 headwords are typed into the article before them, most of them on pages 851 to
  884, where the bold type is lost. Two articles go on at the top of the next page as if they were new
  ones (pages 288 and 611), and seven were typed twice.
- **Bold type** that the typists put on a part of a definition, or left out at a derived word or a phrase,
  is repaired (about 410 places). Where it is missing, the meaning of the derived word or phrase would go to
  the word before it.
- **Labels.** Some 70 word-class labels are typed without their full stop, with another sign or misspelled
  (বিয় for বি.), and a few labels and origins are typed into the headword. They are repaired. 32 first
  meanings without any label have their word class by hand, and so have seven verbs whose label is misprinted.
- **English and Latin.** Misspelled words and names of plants and animals are corrected. Mistyped words
  that are other real words ("trend" for "tread", "haven" for "heaven", "or" for "of") were found in two
  ways: by counting which English words go with which words of the Assamese definitions, and by comparing
  the neighbours of each English word with the meanings of Jambu's other sources. That gave about 170
  places. Where a letter or a word of the English stands in Assamese script, the meaning is completed by
  hand.

## Articles → audit → rows

| entry of DSAL | audit status | entries |
|---|---|---:|
| an article | `imported` | 26,625 |
| the name of a letter | `left out: the name of a letter` | 34 |
| an article that DSAL has twice | `typed twice` | 7 |
| the rest of the article before it | `goes on with p287:e23`, `p610:e33` | 2 |
| | | **26,668** |

26,668 are the 26,619 entries of DSAL and the 49 headwords inside other articles.

| words of the articles | rows |
|---|---:|
| headwords (`p<page>:e<entry>`), one for each article | 26,625 |
| words in bold with a meaning of their own, derived words and compounds (`:sub:<n>`) | 7,467 |
| other spellings (`:variant:<n>`) | 1,481 |
| feminine forms, and four masculine ones (`:inflection:<n>`) | 802 |
| other words given beside a word, with the same meaning (`:synonym:<n>`) | 498 |
| | **36,873** |

Words in bold that have no row: 2,116 phrases such as গুলী মাৰ্ 'to shoot', which stay in the text of the
article, and 240 words that have an article of their own or stand under another headword too. A word that
stands in bold twice in its article has one row with the meanings of both places. What the second place
says is not said of the spellings that stand only at the first.

## Modelling

- **Language.** `Language_ID` is `A`. Words that the book labels পু. অ. (Old Assamese) are `OA`, 1,660 rows.
  The label may stand before the definition, inside the bracket or at its end. It counts for the word, the
  spelling or the meaning that it stands beside and not for the words in bold after it. If only a later meaning has it, the
  word stays Assamese, and the note says "Old Assamese in the meaning ‘…’" (109 rows).
- **Keys.** `Entry_Key` is `candrakanta1987:p<page>:e<number on that page>`, `Source` gives the page and the
  headword: `candrakanta1987[p. 12, s.v. অতসী]`. The page is the one under which DSAL has the word. Its pages
  are those of the book, but the text of page 348 stands under 349, so the first half of the 53 words there
  has a number that is one too high.
- **Script and form.** `Native` is the word in Assamese script as the book prints it. `Form` is its
  transliteration without the silent final *a*, also in the first half of a doubled word (তুলতুলীয়া
  *tultulīẏā*); the sound profile turns it into Jambu's spelling of Assamese.
- **Meanings.** `Gloss` holds the English of the book, meaning by meaning, joined with `; `, without words
  that a later meaning repeats. A meaning that the book gives only in Assamese is translated by Claude Opus 5.6. The
  `Notes` then say "English translated from the Assamese definition by Claude Opus 5.6", for the whole or for the
  meaning named (7,015 rows), and the Assamese stands in the entry text of the same word. The feminine of a
  word takes its meaning, adapted where the English says "man" or "male"; the note says so too.
- **Words explained by another word** ("X চোৱাঁ", 'see X'). If X is the same word in another spelling, the
  word is a variant of it. Otherwise it has a row of its own with the meaning of X and the note "see X". Of
  the meanings of X it takes those that the reference names by number, or else those of its own word class.
  If it is the name of one kind of X, such as ক'লা-লাই of লাই 'mustard greens', it takes the scientific name of that
  kind and not those of all kinds.
- **Remarks in parentheses** that follow a definition belong to the word in bold after them, unless they name
  the text of a quotation.
- **Origins.** `Etymology` holds the square bracket with its abbreviations written out in English.
  A question mark after an origin is kept as the tag `uncertain` (2 words).
- **Tags** come from the printed labels: word class, gender, field of use, `onomatopoeia`. `loanword`
  stands on every borrowed word and `loan:<Language>` names the lender.
- **Entry texts** hold every article in full, in Assamese, with its quotations.

## Links

The first of these that applies decides (`link.py`):

1. **CDIAL prints the same Assamese word** with a compatible meaning, or a spelling that sounds the
   same. Its entry is taken over (2,674 words). The word is a loan if the bracket names a modern Indo-Aryan
   language or if Turner's text calls it one. Where the bracket names Ahom or Persian, CDIAL's entry stays
   and a note gives the origin that this book sees.
2. **The bracket names a Sanskrit word that is a headword of CDIAL** (2,699 words). The Assamese word
   continues it if its consonants show the changes of the spoken language (*hasta* > *hāt*), and is a
   loan if it keeps them.
3. **The bracket names another modern language.** The word is a loan. It hangs on that language's word
   if CDIAL prints it (28), and otherwise has tags only.
4. **The bracket names other Assamese words**, or the word stands in bold inside an article: it is
   derived from them.

`editorial.csv` decides on the origin of 1,253 words: 479 get an entry that the rules do not give, 392 are
the word that CDIAL prints although the two books explain it differently, 234 are loans (153 of them from
the Sanskrit word in the bracket), 146 have no link although a rule finds one, and two are formed in
Assamese. All links between words whose meanings share no word were read. So
were the Assamese words of CDIAL that no link reached, and the words without a bracket that look like a
headword of CDIAL. Nothing was linked because of its spelling alone.

**Learned words that look inherited.** Many Sanskrit words were adapted in speech: *yantra* > *yatan*,
*ratna* > *ratan*, *stana* > *tan*. The book often gives their Sanskrit original like that of inherited words.
Here they are loans. The signs, after Banikanta Kakati (*Assamese, Its Formation and Development*,
1941, §§ 283 f. and 494):

- a vowel parts an old group of consonants, or the group is kept;
- a single stop, *y* or *v* between vowels is kept;
- a single sibilant is kept in a modern word, where inherited words have *h*;
- of *st*, *sth* only the *s* is dropped, and no aspirate is left.

Where CDIAL lists such a word as inherited, CDIAL is followed (*thal* 'land', 13744).

| link of the row | rows |
|---|---:|
| under a CDIAL entry (`Parameter_ID`) | 3,123 |
| borrowed from a CDIAL headword (`Borrowed_From_Key`) | 2,741 |
| in the etymology sidecar | 169 |
| spelling or form of another row (`Variant_Of_Key`) | 2,805 |
| derived from other words of the dictionary (`Derivation_Parent_Keys`) | 7,379 |
| none, but tagged as a loan | 5,232 |
| none | 15,424 |

The sidecar `data/other/forms/etymologies/20261231-candrakanta-assamese.csv` holds 240 links that the
source file cannot express: 100 loans from a word of a modern language, and 69 words that CDIAL lists
under two entries or more. Run the importer again after a change of `turner_nepali_1931/match.py`, which it
uses.

Links that are added to the sidecar later, for words that have none here, follow after these, and the importer
keeps them. It stops if one of them no longer fits. That also happens to its own links as long as no rebuild has
registered the words, because until then their IDs follow from the order of the rows: if rows are added or taken
out before that, delete the old links first.

Among them are 6,306 learned Sanskrit words, which lead to Macdonell's dictionary ([review](../../../../../source_checklists/20270102-learned-words-review.md)).

Three Assamese words of CDIAL are probably misread, ৰ for ব, and are not linked to the words of this
book: 9605 *bʰerā*, *bʰeruvā* (here *bʰeba*, *bʰebuwa*), 6123 *ḍāri* (*ḍabi*), 11497 *bāyar* (*bayab*).

## Dates

The book quotes old literature and names the text after most quotations. `citations.csv` ties 2,196 words
to those texts with 2,358 citations, `data/texts/sigla.csv` says which text each name means, and
`data/texts/texts.csv` when it was written. The dates are from Birinchi Kumar Barua, *History of Assamese
Literature* (1964), and Hem Barua, *Assamese Literature* (1965). Texts that neither dates have none.

## Transcription

`conversion/candrakanta.txt`. It gives Assamese its spoken values, as in Jambu's other Assamese words:
চ ছ are *s*, জ ঝ য are *z*, শ ষ স are *x* (*s* beside a consonant), ক্ষ is *kʰy*. Long and short *i* and *u*
are kept apart as the book writes them. Every installed form tokenizes without `�`.

## Seeded audit

`sample.csv` (seed `candrakanta-r27`, 20 articles, drawn after the last change to the importer and the
decisions by hand) with the verdicts in `sample-review.csv`: **0/20 material errors**. The two rounds before
it had none either. Twenty-six earlier rounds, 580 articles, found fifteen, and each kind of error was
looked for in the whole book before the next draw (`manifest.json`, `seeded_sample_history`):

- a translation that took a word with two meanings for the wrong one, and one of a word that the book
  explains only by another word;
- typing slips in the English that make another word: "abated" for "bathed", "or" for "of", "to bundle"
  for "a bundle";
- numbered meanings behind a derived word that go on with the headword;
- two learned words counted as inherited;
- words labelled Old Assamese called Sanskrit;
- a cross-reference that led to the wrong one of two words of nearly the same spelling;
- a word of the definition typed in bold, which hid the feminine form before it;
- an origin that the book marks with a question mark given as certain;
- a word-class label typed into the headword, and a dot lost under one of its letters;
- a further word left out because the word before it stands in bold twice.

## Limits

- Without page images, a typing error that makes another real word may remain, above all ব for ৱ in rare
  words and wrong letters inside the quotations.
- 1,699 rows have no meaning. Nearly all are nouns, adjectives, adverbs and feminine forms that the book
  lists at the end of an article with their word class alone, because the article explains them.
- The translations were read against the Assamese twice more after they were made, which corrected 70 of
  them, and five are marked as uncertain. They were not checked by a speaker of Assamese.
- At three places the text has the definition of another word (392.11, 441.12, 766.6), and at four the
  first meaning is lost (585.28, 743.23, 748.6, 840.16).
- The names of kinds that stand in bold inside a bracket, such as those of the mustard greens under লাই, stay in
  the entry text and have no row.
- Most compounds and derived words that the book prints as headwords have no bracket. They are not
  linked to their parts.
- `tests/test_candrakanta_assamese_1987.py` checks the parsing on short pieces of text, because the
  pages are not in the repository.

## Commands

```bash
uv run python data/other/forms/raw_data/candrakanta_assamese_1987/import_source.py --pages pages.tar.xz            # dry run
uv run python data/other/forms/raw_data/candrakanta_assamese_1987/import_source.py --pages pages.tar.xz --install
uv run python -m pytest -q tests/test_candrakanta_assamese_1987.py
```

The importer reads `cldf/forms.csv` and `cldf/edges.csv` and needs the real files, not Git LFS
pointers. It uses only CDIAL's words and headwords, so its result does not change when its own rows are
in there.

Deferred: the compiled tables in `cldf/` and the browser database, which the next full build and
release will bring up to date.
