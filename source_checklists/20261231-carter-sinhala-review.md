# Carter's Sinhalese–English dictionary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and etymological sources. The
[package README](../data/other/forms/raw_data/carter_sinhala_1924/README.md) explains the files and how an article is read;
this is the review.

| | |
|---|---|
| Source | Charles Carter, *A Sinhalese–English Dictionary*, Colombo: Baptist Missionary Society, 1924, 806 pages; the digital edition of the Digital South Asia Library (DSAL), copied on 2026-12-31. No other scan or text of the book was found online |
| Permission | via the SARVA project; the page copies are not redistributed |
| Citation key | `carter1924` |
| Installed | `data/other/forms/20261231-carter-sinhala.csv` (63,640 rows) and `.yaml`, `append_order` 136 |
| Package | `data/other/forms/raw_data/carter_sinhala_1924/` |
| Profile | `conversion/carter-sinhala.txt`, new |
| Tests | `tests/test_carter_sinhala_1924.py` |

All rows are Sinhala (`Si`), of which Jambu had 5,920 words, nearly all from CDIAL. No language, dialect or tag is new.

## From articles to rows

DSAL's text has 56,837 entries. The 71 of page 259 are missing there and were typed from the page image. Repairs
add 29 that DSAL runs together with another one or leaves out, which gives 56,937 articles.

| articles | |
|---|---:|
| installed | 56,825 |
| audit only: a reference without a meaning and without one clear target | 29 |
| audit only: held twice by DSAL (page 278) | 67 |
| the rest of the article before, joined to it | 16 |

| rows | |
|---|---:|
| inherited, linked to CDIAL | 2,948 |
| borrowed, linked to CDIAL | 221 |
| variants of another article | 1,559 |
| derived from another article | 827 |
| further spellings in the same heading | 6,815 |
| all | 63,640 |

1,086 rows are tagged as loanwords: Pali 302, Portuguese 206, Tamil 199, English 162, Dutch 122, Sanskrit 102, Indo-Aryan 2,
Dravidian 1, Malay 1 (14 rows name two languages, 3 none).

## Decisions to review

- **The links to CDIAL are Jambu's.** Carter names a source word for few entries. A word is linked if Turner quotes the same
  Sinhala word with the same meaning (3,011 articles, 845 of them read by hand) or if Carter names the source and one
  headword fits (174). The other words got their origin in a second pass (see [below](#origins-added-on-1-january-2027)).
- **A loan in either book is a loan.** Turner calls 218 of these words loans, nearly all of them with a remark such as "←
  Pa." among the inherited words; they are borrowed here (`turner-loans.tsv`). Where he writes "perhaps" or "or ← Pa.", the
  word stays where he puts it.
- **The link stands on the word that Turner quotes.** In 131 headings with several words that is not the first one printed; it
  is the first row here, and the others are its variants.
- **The spelling follows the printed page**, not DSAL and not today's spelling. The exceptions are misprints: 150 headings
  where the book's alphabetical order, the meaning and the standard spelling all speak against the printed letter, and Sanskrit
  words in which only the book's *i* or *u* has the wrong length (listed below).
- **Word classes** follow the print, except 46 where the label contradicts the entry's own meaning, such as "a." for 'to go
  about begging' (`class` in `repairs.tsv`).
- **Sinhala synonyms** are not glosses and stay in the audit.
- **Inflected forms** (past tense, verbal noun, plural) stay in the notes and have no row.
- **Compounds.** Carter names the parts of many compounds. The importer writes them in `Etymology`; the component links come from
  the second pass.
- **Verbal nouns of two verbs.** A noun that Carter derives from an intransitive and a transitive verb together ("v. n. of X and
  Y") is linked to the first; the notes name both. The build would read two bases as the parts of a compound.
- **References.** "See X" takes over the meaning of X if one article fits. 257 targets were chosen by hand (`references.tsv`).

## How DSAL's text was compared with the book

- **Two line readers**, small networks trained on DSAL's text and the page images, each on every second page, read the pages of
  the other. On text held back they mistake 5 or 6 letters in 1,000. Every heading and every Sinhala word inside an article that
  they read differently was weighed by program or looked at: 5,603 corrections in headings and 2,616 inside articles.
- **Alphabetical order.** About 350 headings that stand out of order were read on the page image; 225 were slips, such as
  *vinaya* for *cīnaya* 'China'.
- **Sanskrit.** Words one letter away from a headword of Monier-Williams with another meaning: 115 viewed, 59 corrected
  (*devadanta* for *devadatta* 'given by the gods').
- **Width.** The printed width of all headings was compared with their letters and about 1,000 were viewed. This finds lost
  letters (*yodanavā* for *yodavanavā*) and headings that DSAL took from a neighbour.
- **Vowel length** was read again from the picture of the single letter: 103 more headings corrected.
- **Headings with several words** (6,252). DSAL often types a comma inside a compound or a dot for the comma between two
  words, and leaves out the part that the book shortens in the second word (*annāsi·koṭuva, ·maḍuva, ·vatta* 'pinery'). About
  1,300 that look unusual or that a reader reads differently were viewed, and about 135 corrected.
- **Word classes.** A network read all 56,611 printed labels; the 473 that it doubts were viewed, and 195 slips of DSAL and
  46 of the book corrected.
- **English.** All pages were read a second time with Tesseract. 1,342 words were corrected, about 430 of them slips of the
  book itself. Where DSAL lacks the semicolon after a synonym, the two senses are kept apart (about 120 entries).
- **Lost text.** Besides page 259, two articles (pp. 534 and 772) and five short ends of articles were missing in DSAL's text
  and are added. The book prints such ends after a bracket in the line above. Footnotes that DSAL leaves out (pp. 9, 12, 170,
  415, 427, 484, 486, 591, 617 and 641) are not. A remark printed once on page 345 stood in 62 entries and is removed.
- **What is left.** In about 2,700 places inside articles a reader differs from DSAL and nothing decides it. Most are Sinhala
  synonyms cut at the end of a line, which only the audit shows. DSAL's text stands there.

## Single entries

So that nobody "corrects" them back (page:entry):

- **Print damaged or a letter unclear;** the reading follows the meaning, the order or the neighbours: 178:90, 209:51,
  224:48, 228:18–19, 353:45, 409:5, 412:68, 434:22, 456:26, 468:1, 568:5, 592:4, 628:45, 790:35, 798:4; labels 186:7, 236:31,
  404:31, 513:22; English and Latin 4:38, 98:59, 171:62, 286:34, 342:25, 683:31, 739:62, 742:66, 765:14, 783:15, 788:48,
  804:50.
- **The book has a wrong or missing letter,** the row the right one: 6:13–14, 6:37, 182:22, 202:37, 205:81, 266:75, 352:36,
  533:30, 560:66, 672:50, 763:19, 793:20, and those with `misprint` in `spellings.tsv`.
- **The book has the wrong vowel length;** the standard spelling, which DSAL also has, is kept: words in *-nīya* printed with
  a short *i* (49:23, 55:15, 90:6, 199:52, 207:39, 221:63, 408:34, 421:34, 530:54, 566:38, 606:65, 706:44), *ī* printed for
  *i* (212:28, 231:29, 238:6, 368:13, 516:51, 699:75, 722:15, 724:61, 732:16, 765:51, 803:35), *asū* 'eighty' (82:20), and
  the *kleśa* and *pañcendriya* groups on pp. 193 and 348.
- **Unusual, but printed so:** 22:71, 28:51, 50:69, 51:40, 57:7, 88:49, 98:49, 144:14, 166:12, 179:9, 202:70, 240:47–48,
  269:9, 309:32, 327:21, 341:41, 354:41–42, 361:54, 389:29, 419:4, 446:39, 463:31, 472:10, 521:48, 563:6, 564:12, 584:29,
  599:25, 605:25, 608:68, 619:40, 622:20, 626:79, 631:28, 670:3, 675:26, 692:32, 734:42, 737:55, 738:45, 746:75, 750:7,
  761:46, 761:85, 765:42, 767:24, 787:31, 791:28, 795:61; and in the English *knol, rubal, extrageneous, tumify, tarentula,
  eakle, proniflora, nervifolia, cowach*.
- **No meaning in the book:** 356:21, 679:14, 701:64, 739:28, 746:33, 753:76. They are in the audit only.

## Quality

- Six random samples of 20 finished entries were compared with the page images (`sample.tsv`). The first five, drawn while
  the corrections went on, had one wrong heading, one wrong vowel length, one wrong word class and one lost semicolon in 100
  entries. All are corrected, and the last two led to a check of all entries. The sixth, drawn when the corrections were
  finished, has no error, and none of its entries has changed since.
- Of 170 random headings, 2 were wrong (corrected) and 2 are unclear in print.
- In random samples of the corrections that the program made on its own, about 97 of 100 inside articles and 99 of 100 in
  headings are right.
- The importer refuses a repair or a correction whose text it does not find.

## Build and tests

All stages of `make all` were run on main at `f053e321` with this source, and the tables compared row by row with those of the
same commit without it, which are the ones that main has committed since (byte for byte, pull request 45):

- **Words and links.** `forms.csv` grows from 1,234,811 to 1,298,447 rows and `edges.csv` from 567,971 to 580,334. All new rows
  are from this source, and no word or link of another source changes. Every link of the installed file arrives, with the
  relation it should have. Sinhala grows from 5,920 to 69,556 words. Every old address leads to the same word.
- **Meanings.** 22,681 of the new rows are linked to a concept; 31 concepts are new. No word of another source gains or loses a
  link.
- **Sound changes.** 3,561 of the new rows get a derivation from an older form. The automatic derivations of 11 older Sinhala
  words (such as *kaḷā* 'made') change, because that step prefers the rules that more words follow.
- **Spelling.** `form_lint.py` flags no row of this source.
- **Site.** The site's database made from these tables takes 74.47 MB in packed form, 3.9 MB more than the live version 41,
  which has the tables of main. In a local copy of the site a word, a loan, a CDIAL entry, the page of Sinhala and the page
  of this source show the new words as they should.

The whole test suite on these tables has 4,067 tests. 4 fail, and the same 4 fail on main's tables; none of them is about this
source. Its own 104 tests pass. `make check-sources` and `profile_policy.py check` pass.

The corrections of headings with several words, five of the loans and the order of the words in a heading came after that build.
With them the stages that make words and links (`make forms`) were run again on main at `3ce26882`: all 63,640 rows arrive with
their meanings and tags, and all 12,370 links lead where the installed file says.

The committed tables lack this source until the next rebuild. `tests/test_source_checklists.py` would have failed for every
new source until then, so it now checks a source that `manifest.json` does not list in its own files and in
`cldf/sources.bib`. What only the tables can show is checked once they contain it: that its grammar tags arrive, its line in
`references.csv` and its checklist.

## Origins added on 1 January 2027

Of Carter's 55,266 headwords (the other rows are variants) the importer had linked 3,166 to CDIAL. Claude Opus 5.6 went through the
rest, gave 45,553 an origin and corrected 75 of the importer's links. The links are in `data/other/forms/etymologies/20261231-carter-sinhala.csv`; the
[package README](../data/other/forms/raw_data/carter_sinhala_1924/README.md#origins-added-later) explains its columns.

| | words | lead to |
|---|---:|---|
| compounds | 20,176 | their parts: 15,765 to words of the book only, 1,618 to words outside it only, 2,793 to both |
| formed from another word | 16,107 | 11,163 to a word of the book, 723 of these as Carter says himself; 4,944 to CDIAL |
| borrowed from Sanskrit or Pali | 7,459 | CDIAL; 76 of them came through Tamil |
| borrowed from Tamil | 675 | the word in the Madras *Tamil Lexicon* or in DEDR |
| inherited | 1,211 | CDIAL |

238 of them are marked `uncertain`, 140 of these because they may be loans from Tamil. Nine words that Turner lists have a Tamil word as a
second link.

### How they were found

- **Single words** were compared with the Sinhala words that Turner quotes, with the headwords of CDIAL in their Sanskrit form
  and with the forms that regular sound change gives. Turner's articles decided between entries of the same spelling. For learned
  words Monier-Williams's Sanskrit dictionary and the Pali Text Society's dictionary show what they are made from.
- **Compounds** were divided at Carter's own raised dot. For those that he prints without one, a program trained on the
  dotted ones ranked the possible divisions into two of his headwords, and these were read.
- **Words with an ending, a prefix or a helping verb** (*-kama*, *-tāva*, *-karanavā*, *-venavā*) lead to the word without it, and
  verbal nouns, causatives and participles to their verb.
- **The 7,700 words that were still open then** were read from A to Z beside Turner's text.
- **Loans from Tamil.** Carter marks 199 words as Tamil and names few of their sources. All words without an origin were compared by
  sound and meaning with the 117,000 words of the *Tamil Lexicon* and with DEDR, in two rounds, and the proposals were read. To see what
  this had missed, the result was compared with Wikipedia's list of Sinhala words of Tamil origin, which nowhere served as
  evidence: one in ten of its words was still open. So the 5,100 words open by then were read once more, which gave 130 further
  loans. A word with a plain correspondence in sound and meaning is `accepted`, one with a looser one `uncertain` ("perhaps a loan
  from Tamil"). If the Tamil word is itself a loan from Sanskrit, the link leads to the Sanskrit word and the note names the Tamil
  one: *koṭārama* 'granary' < *kōṣṭhāgāra*, through *koṭṭāram*.
- **Loan or inherited.** A word is a loan if Carter or Turner says so, or if it has a sound that inherited Sinhala words have lost:
  aspirates, *ś*, *ṣ*, *r̥*, *ai*, *au*, groups of consonants, long vowels, or *k c t ṭ p* between vowels. `Notes` names the sound.
  Where no sound decides, learned words of Sanskrit shape count as loans ("a learned word, though no sound shows it").

### How they were checked

Samples drawn at random showed few errors from the start; lists that put the doubtful cases together showed many more. About 1,700
links were corrected or dropped in these checks:

- Every base word was read together with all words that lead to it, the most used first.
- 255 links to numbered sections of CDIAL were looked up in Turner's text.
- The meanings of all 13,900 links that lead straight to CDIAL were compared with Turner's, and the least alike quarter was read.
- The division of 3,174 compounds was compared with that in Monier-Williams: 349 differ, and in about 70 his was the right one.
- **Words spelled alike** are the main source of errors. Carter often joins two of them in one article (*sak* 'conch', 'wheel' and
  'eye'), and a compound then leads to the wrong old word. Each compound was compared with the separate senses of its base (816 bases,
  about 110 with wrong compounds), and then every base that fits none of its compounds was read beside the words of nearly the same
  spelling (2,360 cases, 198 corrected): *kam-pala* 'result of merit' is made with *kæma* 'deed' and not with *kam* 'desire'.
- All 153 articles of Turner in which he calls a Sinhala word a loan ("← Tam.", "prob. ← Pa.") were compared with the links: some 80
  words that stood as inherited are loans now.
- When a word got its origin late, the compounds made with it were looked up again: 770 of them led to only one of their two parts.
- The consonants of each loan were compared with those of the word it leads to. 664 differ, mostly by a Sanskrit ending; 33 of them
  were formed from that word and not the word itself, or came through Tamil.
- Inherited words that keep a *k*, *t* or *p* which should be lost between vowels were looked up in Turner. Five of them are loans
  (*upā* 'device'). This also showed that 49 compounds with Sanskrit *ēka* 'one' hung on the pronoun *ēka* 'that one', which is *ē*
  'that' + *eka*.
- No link leads in a circle, also together with those of the importer, and every word of the book that a link names has an origin
  itself.
- In the last two random samples, 330 words together, one link was of the wrong kind (*anu-gata*, which led to the check of the
  consonants).

### Changes to the importer's links

- **14 links are replaced** by one to another word: *æs* 'eye' (43 *ákṣi*, not 919), *aṭuva* 'barn' (180), *kata* 'woman; lustre'
  (3029, as Turner himself prefers to 3033), *kohu* 'coir' (3539), *dahasa* 'thousand' (13307), *nu-* 'not' (6906), *baduru* 'good' (9145),
  *maru* 'Cupid' (10063), *vadana* 'mouth, face' (11246), *vaka*, a tree (9115), *sara* 'reed' (12324), *sala*, a tree (12412),
  *dalaya* 'petal' (6214) and *aḍaya* 'prop' (Tamil *aṭai*, as Turner says).
- **61 words stay with their entry but are loans,** by Turner's own remark ("prob. ← Pa.") or because they keep a sound that inherited
  words have lost: *mituru* 'friend', *adasa* 'mirror', *samuduraya* 'sea'.
- **Four references** of Carter's led to the wrong one of two words that are spelled alike (20:66, 81:65, 172:4 and 209:71). They are
  in `references.tsv` now.

### What stays open

6,547 headwords. 377 are loans from Portuguese, English and Dutch. Most others are names of plants and animals, learned Sanskrit words
that CDIAL lacks, and words that neither CDIAL, Tamil nor a word of the book explains.

## Not done here

- The compiled tables in `cldf/` and the generated files in `source_checklists/` are left to the next rebuild. Only
  `cldf/sources.bib` is changed.
- The live site gets the new words with the next release of the data after that rebuild (gate 13).
