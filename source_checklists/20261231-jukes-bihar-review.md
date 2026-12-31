# Jukes's Saraiki dictionary and Grierson's *Bihar Peasant Life* (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed for both books, with its addenda for dictionaries and OCR.
Details are in the package READMEs of [Jukes](../data/other/forms/raw_data/jukes_jatki_1900/README.md) and
[Grierson](../data/other/forms/raw_data/grierson_bihar_1885/README.md); this is the review.

| | Jukes | Grierson |
|---|---|---|
| Source | A. Jukes, *Dictionary of the Jatki or Western Panjábi Language*, Lahore and London 1900; read from the page images of archive.org's scan | George A. Grierson, *Bihar Peasant Life*, Calcutta 1885; read from the page images of archive.org's scan |
| Rights | public domain | public domain |
| Citation key | `jukes1900jatki` | `grierson1885bihar` |
| Installed | `data/other/forms/20261231-jukes-jatki.csv` (12,475 rows) and `.yaml`, `append_order` 161 | `data/other/forms/20261231-grierson-bihar.csv` (14,258 rows) and `.yaml`, `append_order` 162 |
| Package | `data/other/forms/raw_data/jukes_jatki_1900/` | `data/other/forms/raw_data/grierson_bihar_1885/` |
| Profiles | `conversion/jukes-jatki.txt` | `conversion/cdial.txt` |
| Tests | `tests/test_jukes_jatki.py` (30) | `tests/test_bihar_peasant_life.py` (29) |

## From entries to rows

**Jukes.** 12,221 records: 12,164 are installed, 24 are headings with the name of a letter, and 33 are
words of a list on the date palm that repeat an entry. 292 entries whose meanings belong to different
words in Turner have a row for each word, so there are 12,475 rows.

**Grierson.** 15,000 records, each a word that a passage gives a meaning to. 742 of them repeat a word
with the same meaning and are cited in the row of the first, so there are 14,258 rows for 10,347 different
words.

| rows | Jukes | Grierson |
|---|---:|---:|
| inherited, linked to Turner | 3,724 | 5,417 |
| borrowed from Sanskrit or another modern language, linked to Turner | 115 | 286 |
| another form of an entry, linked to it | 715 | |
| derived from an entry (causal, passive, noun, diminutive), linked to it | 518 | |
| the same word in Turner under two numbers, not linked | 65 | 35 |
| Turner has only another word of the same or a similar form, not linked | 4 | 1,694 |
| nothing found in Turner | 7,334 | 6,826 |

Entries that show the result: Jukes's *karṛá* '1. the common teal 2. hard' is one row under Turner's 2787 and
another under 2657. Grierson's *kakᵃhā* 'comb' stands under 2598, and his *baisākh*, the month, is borrowed
from 12149, because it keeps the *kh* that an inherited word would have lost.

## Decisions to review

- **Links.** Neither book gives etymologies. A link was made where Turner has the same word with a meaning
  that fits, and each has its basis in the audit. The words were compared with all linked Indo-Aryan words
  of the compiled tables, not only with Turner's Lahnda and Bihari ones, and doubtful pairs were read one by
  one. A program that proposes an entry for any Indo-Aryan word from its form and meaning gave a second
  opinion. Where it differed, the words were read again with Turner's text: that corrected 34 links and added
  about 430 for Grierson and 240 for Jukes. Then the words of Grierson's without a link were compared with
  the linked words of the book itself, which added about 300. Last, the links of Jukes were compared with
  those of the same words in Singh's Panjabi dictionary (1895), which were made separately: 1,784 had the same
  number and 117 another one. All that differed were read again. Three links of Jukes were wrong, and about 30
  that only Singh's words had were added.
- **Loans.** The rule is the one of the survey lists (main README, section *CDIAL*): a word is borrowed if it
  keeps a sound that the inherited words of the entry have lost or changed. `Loan_Sign` in the audit names it.
  Words that this does not decide stay inherited. 41 words of Jukes and 116 of Grierson are loans because
  Turner says so, mostly after an arrow: "P. *gaddī* (→ H. *gaddī*)" makes Grierson's *gaddī* 'pad' a loan.
  These have the number of the entry where he says it.
- **Ambiguous words.** Where Turner has a word under two numbers and the meaning fits both, it is not linked:
  65 rows of Jukes, such as *ol* 'custom, habit' (1423, 2559), and 35 of Grierson, such as *dūbh* 'a grass'
  (6203, 6501). The audits have the numbers.
- **Bihari.** Every word of Grierson is filed under Bihari, with the districts as dialects. He names no
  languages, so nothing was assigned to Maithili, Magahi or Bhojpuri.
- **Places of a word.** A word of Grierson's has places only if every mention names one. In his five
  alphabetical lists a word stands again, without a place, where another entry refers to it. Such a reference
  does not count (373 cases).
- **Marks of some senses.** A word of Jukes's has a dialect tag only if all its senses are marked. If only one
  is, the row says so in `Notes`.
- **Misprints.** 346 corrections to Jukes and 88 to Grierson, 83 of these from the book's own list, are listed
  with the printed reading. Two names are guesses: Jukes's "Baslums Sarama" is read as *Barbus sarana*, a carp,
  and his "Maerones tingors" as *Macrones tengara*, a catfish.
- **Slips in Turner's data.** His \*ḍēhmu 'hornet' (5565) stands under 5065 in `data/cdial/cdial.csv`, so
  Jukes's *ḍ̣ehmú* 'wasp' is not linked. His "L. *katr* 'cutting of a rib'" (2858) misreads Jukes's "cutting nib
  of a pen".

## Languages and dialects

No new language. 29 places are new in `cldf/dialects.csv`: 24 of Grierson's (the quarters of Bihar and of
Tirhut, and parts of districts) and 5 of Jukes's (Salt Range, Hazara, Dera Ghazi Khan, Muzaffargarh, Jhang).
Areas have the coordinates of a town in them, which the registry names. 8,279 rows of Grierson and 1,643 of
Jukes have places.

## Quality

- Seeded samples of 20 rows from each book, compared with the page images: no material error. Before that
  105 random entries of Jukes and 100 records of Grierson had been compared in the same way.
- The native words of both books were read from the page images by eye, because the text layers of the scans
  have none that can be used. Those of Grierson were compared with his transliteration and with his index
  (about 12,500 references), which brought up 176 words that the first reading had missed. In Jukes the vowel
  signs and the dots below the letters were read a second time, which completed 1,123 spellings.
- The meanings of Jukes are three readings of the page by different programs, combined and corrected by eye.
  A last spell-check found the misprints that are still in the print, and a comparison of the marks in two
  readings found 40 misplaced commas and specks.
- All 321 words that Turner marks as taken from Jukes were looked up: all but one are linked to the entry
  where he has them, and the last is not a headword of the book.

## Build and tests

All stages of `make all` were run in a trial copy on main at `60911b3f` with both books, and the tables
compared row by row with those of main at `7658f16e` without them. The one change to words in between, pull
request 60, concerns only Carter's Sinhala dictionary, whose rows were left out of the comparison.

- **Words and links.** All 26,733 rows arrive, and each of the 10,775 links leads to the word and has the
  relation that the installed file says. No word, link or permanent ID of another source changes, and
  `errors.txt` is empty. Saraiki grows from 3,606 to 16,081 words and Bihari from 2,668 to 16,926.
- **Meanings.** 5,772 of the new rows are linked to a concept, and one concept is new (MALLARD). 14 words of
  other sources move to another concept, because `concepts.py` decides what an ambiguous English word such as
  'bark' or 'live' stands for by similar words.
- **Sound changes.** 9,489 of the new rows get a derivation from an older form. The automatic derivations of
  ten older words change (seven Bihari, three Saraiki), because that step prefers the rules that more words
  follow.
- **Checklists.** In those that the last stage writes, both books pass every gate but 12 and 13, the release
  build and the browser database.
- **Tests.** In the whole suite on these tables 4,286 tests pass, 30 are skipped and none fails.

The committed tables lack both books until the next rebuild. On them, with main at `77f6a296`, the tests of the
two books and those of the tables, the checklists, the sound profiles, the dialects and the tags pass.

## Not done here

- The compiled tables in `cldf/` are left to the next rebuild, and so are the generated checklist files and
  the new lines of `cldf/references.csv`. `sources.bib` and `dialects.csv` are source inputs and are changed.
- The browser database was not refreshed (gate 13).
- The links are in the source CSVs and not in a sidecar (gate 9). The importers write them from
  `records.csv`, whose lines have the keys of the source, so they survive a new run.
- The scripts that read the scans and compared the words are not in the repository. Their results are
  `records.csv` and `corrections.csv` (gates 2 and 10).
- The principal parts of Jukes's verbs stand unchecked in `records.csv` and are not installed.
