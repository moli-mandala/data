# Sheth's Prakrit dictionary: the first 31,501 articles compared with the book (2027-01-01)

The first part of Sheth's dictionary came in on 14 September 2026 as the digital edition has it. The second part, on
31 December, was compared with the printed book word by word, and that work showed how many errors the digital text
has. This review covers the same comparison for the first part. `SOURCE_INGESTION_CHECKLIST.md` was followed, with its
addenda for dictionaries, websites and etymological sources. The
[package README](../data/other/forms/raw_data/sheth_2026/README.md) explains the files, how an article is read, the rule
for changing a reading, and the kinds of error in the digital text.

> **Later changes (2 January 2027).** The words of the first part were compared with Turner's dictionary one by one, as
> those of the second had been; the [review of the links](../curation/etymology-lab/sheth-complex-cdial-20261231/REVIEW.md)
> has the numbers. That work also found 21 more typing errors in the Sanskrit brackets, most of them ्य read as य or द्ग
> read as द्र; three labels and a cross-reference that had been read as part of a meaning; and three places where "see
> above" does not mean the article just above. 68 lines of the four files changed, and none came or went. The numbers
> below are those of 1 January.

| | |
|---|---|
| Source | Hargovind Das T. Sheth, *Pāia-sadda-mahaṇṇavo*, Calcutta 1923–1928; the digital edition of Digital Dictionaries of South Asia (DDSA), copied on 2026-09-11, and two scans of the second edition, Varanasi 1963, on archive.org |
| Permission | via the SARVA project; neither the page copies nor the scans are redistributed |
| Citation key | `sheth1923`, unchanged |
| Changed | `20260914-sheth.csv` (42,118 → 42,605 rows) and `20260914-sheth-sanskrit.csv` (26,191 → 26,276) with their comparisons and links; 547 rows of `20261231-sheth-complex.csv` (42,210 → 42,207) |
| Importer | `data/other/forms/raw_data/sheth_rows.py` for both parts, with `sheth_segment.py`, `sheth_references.py` and `sheth_etyma.py` |
| Retired | `sheth_parse.py`, `sheth_integrate.py` and their tests; `sheth_complex.py` is now `sheth_rows.py` |
| Profile | `conversion/sheth-ddsa.txt`, unchanged |
| Tests | `tests/test_sheth_rows.py`, `tests/test_sheth_links.py`, `tests/test_sheth_etyma.py`, `tests/test_sheth_source_tags.py` |

## One importer for both parts

The importer of September took an article only when its body is one plain definition per sense. It gave a sense without
a label that of the first sense, kept remarks such as "see above" without their word, and had no way to correct a
reading. The parser of December reads an article in its printed order and corrects it from tables. It reads all 41,638
articles now.

The two files stay apart, so that a comparison with the older version shows only what changed. A word keeps its address
when it keeps its key, and no key has passed to another word. One names another sense of its word (p796:e18:s2), because
the digital edition had cut the first sense in two. 31 published rows are gone. `data/other/form_aliases/20270101-sheth.csv`
leads the addresses of 24 to the same word, mostly where the digital edition has an article twice. The other seven were
Sanskrit equivalents by mistake: five times the sign दे for a local word, a phrase of two words (चाटौ कृ), and the
equivalent of a compound (आत्मीय).

## How the first part was compared

1. **A reader for this type.** The 10,137 articles of the second part had been corrected by hand. Their printed lines
   served to train a small neural network, which then read every line of the dictionary in two scans. Where both readings
   agree against the digital text, the page was looked up; in about one of seven such places the digital text was right.
2. **Order.** Headwords that break the order of the alphabet were looked up, and so were the running titles, the first
   and last word of each column, and the second headwords of 2,060 braced groups.
3. **Lost and repeated articles.** How much of each printed line the digital text covers shows what it leaves out. A
   search for the place of each article on the page shows what it has twice.
4. **Lists.** The words after "see" were looked up among all headwords, and the cited works were compared line by line.
   Sense numbers, parts of speech, commas, joined words, Sanskrit words that do not fit the Prakrit one by the sound
   changes, and words that differ from a known one in one letter were listed and read.
5. **A second look.** Every correction that neither reading confirms was looked up once more: some 65 of them were wrong
   and were taken back or changed.

## What it changed

| Corrections in the package for the first part | |
|---|---:|
| Hindi words in definitions | 3,007 |
| headwords | 1,119 |
| words in quotations and forms | 816 |
| Sanskrit equivalents | 796 |
| lost or joined articles, senses, labels, numbers and other places | 177 |

| Prakrit rows | |
|---|---:|
| before | 42,118 |
| kept | 42,111 |
| … of them unchanged | 29,646 |
| gone (articles that the digital edition has twice, and the half of a meaning) | 7 |
| new | 494 |
| … verb forms and feminines that stood in the text of a meaning | 454 |
| … words of articles that had run into the one before | 24 |
| … other spellings, a compound and a sense | 16 |
| **now** | **42,605** |

| Changed in the 42,111 rows that stay | Rows |
|---|---:|
| meaning | 6,215 |
| … in its words, not only in its punctuation | 5,212 |
| notes: the word that "see above" means, the quotation, a remark | 4,312 |
| headword | 1,427 |
| Sanskrit bracket | 1,285 |
| part of speech | 518 |
| cited works | 485 |
| dialect or language | 36 |
| parent | 15 |

Of the Sanskrit equivalents, 13 are gone, 98 are new and 1,009 have another spelling. 37,971 rows name the texts that
they are cited from, before 37,846.

**The second part** changes in 547 rows: 53 headwords, 174 meanings, 85 notes, 51 brackets, the tags of 34 rows and 173
parents. 168 of the parents are compounds in a paragraph of their own, such as °उत्त under अग्गि, which hung on the first
compound of that paragraph. Eight rows are gone, because the digital edition has three articles twice. Five are new.

## Decisions to review

- **The printed book decides**, as in the second part. Where its own reading is odd it stays and is listed. It is
  changed only for an evident misprint or a letter that cannot be told apart, or if the order of the alphabet, the
  forms, the Sanskrit word or the headword prove it (572 readings of both parts, kind `emended` in `print-review.tsv`).
- **A label holds until the next one.** September's importer gave a sense without a label that of the first sense. 411
  rows have that of the sense before them now, and 43 that had none have one.
- **"See above" and "see below" name the word** in brackets (551 notes). The reader of a single row could not know it.
- **145 brackets that belong to the meaning are back.** September's importer took them for references.
- **Words printed in a paragraph of their own under a headword** (°राय after अगहिल्ल, 33 articles) are compounds of that
  headword, although the digital edition makes articles of them. Their rows keep their keys.

## Links to CDIAL

174 links of September belonged to a word or bracket that was corrected, and in 212 linked rows a word of the meaning
changed. All of them were read again: 14 lines lead to another entry now and 17 to none. 5,561 Prakrit and 5,725 Sanskrit
rows of the first part have a link (before 5,581 and 5,744). In the second part हल्लप्फल 'hurry' gained a link, and
so did the Sanskrit equivalents अनुजीविन् and क्रौञ्च.

Turner's own words were corrected on the same day (data PR 85), so the statements of the second part about them were
checked again. Fifteen of its words go to another numbered section now, one hangs on its verb, three lost their link and
five gained one. The [review of the links](../curation/etymology-lab/sheth-complex-cdial-20261231/REVIEW.md) has the
details.

## Quality

- **Samples.** 302 articles of the first part were drawn at random after the work and read against the page. None had a
  wrong word.
- **All corrections were tested.** Each entry of the tables changes exactly one place, and a place that is no longer
  found stops the importer. 123 places that were once read wrongly are test cases (`cases.tsv`).
- **What is left.** The numbers of the cited passages were not compared. A dot or a worn letter that is gone in both scans
  can still be wrong where nothing else in the article shows it.

## Build and tests

The full build ran on main at `0b444344` and was compared with the published tables row by row.

- **Words.** 123,444 → 124,016 in this source: 603 new, 31 gone, 18,790 changed. No word, meaning, link or address of
  another source changed.
- **Links.** All 28,449 links to Turner arrive, 11,286 of the first part and 17,163 of the second, and no word has two
  first ones. With compounds, forms and spellings, 5,805 Prakrit rows of the first part and 26,707 of the second lead to
  one of his entries.
- **Computed tables.** Three Prakrit words of Turner get another derivation, such as *ḍhakkaï* 'shuts' (5574), which
  counts as a verb now: the build tells verbs by the meanings of all words of an entry. The counts in `sound_rules.csv`,
  `sound_chains.csv` and `texts.csv` follow the new rows.
- **Tests.** 223 tests check the two files and their links. The pull request has the result of the whole suite.

## Not done here

- **Links for the first part by form and meaning.** September's pass looked up the Sanskrit equivalent only. They were
  made on 2 January 2027.
- **English meanings.** The definitions are Hindi, so no row has a concept.
- The compiled tables in `cldf/` are left to the next rebuild.
- The browser database was not refreshed (gate 13).
