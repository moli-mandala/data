# Sheth's *Pāia-sadda-mahaṇṇavo* (Prakrit–Hindi dictionary)

Hargovind Das T. Sheth's dictionary (Calcutta, 1923–1928; citation key `sheth1923`), read in the digital text
of Digital Dictionaries of South Asia (DDSA, https://dsal.uchicago.edu/dictionaries/sheth/), as copied on
11 September 2026: 952 pages, 41,638 articles. All of them are in Jambu, in two files, and all were compared with
scans of the printed book:

| | `20260914-sheth` | `20261231-sheth-complex` |
|---|---:|---:|
| articles | 31,501 | 10,137 |
| … that give rows | 31,496 | 10,131 |
| Prakrit rows | 42,605 | 42,207 |
| … for headwords and their senses | 42,149 | 20,007 |
| … for compounds | 1 | 11,785 |
| … for verb forms and feminines | 455 | 10,415 |
| Sanskrit equivalents | 26,276 | 12,928 |
| comparisons of the two | 27,588 | 13,652 |
| rows that name the texts cited | 37,971 | 33,583 |

**Why there are two files.** The first import, on 14 September 2026, took an article only when its whole body is one
plain definition per sense. It held back every article that also has verb forms, compounds behind a ring (°), senses
that run on, or loosely punctuated quotations and references; among those are nearly all verbs of the dictionary. They
came on 31 December 2026, with a parser that follows the running order of the book and with a comparison of every word
with the page. On 1 January 2027 the first part was read again with that parser and compared with the book in the same
way, and the first importer was retired. One importer makes both files now. They stay apart so that a comparison with
the older version shows only what changed.

Reviews: [14 September](../../../../../source_checklists/20260914-sheth-review.md),
[Sanskrit equivalents](../../../../../source_checklists/20260914-sheth-sanskrit-review.md),
[31 December](../../../../../source_checklists/20261231-sheth-complex-review.md),
[1 January](../../../../../source_checklists/20270101-sheth-comparison-review.md). Links to CDIAL:
[both parts](../../../../../curation/etymology-lab/sheth-complex-cdial-20261231/REVIEW.md), and the
[pass of September](../../../../../curation/etymology-lab/sheth-cdial-20260921/REVIEW.md) that they replace.

## Files

| File | What it is |
|---|---|
| `audit.jsonl.gz` | all 41,638 articles with their raw markup. This is the only text that the importer reads. It also has the rows, or the reason for exclusion, of the first import, and its `status` says to which file an article belongs |
| `../sheth.py` | copy of the pages from DDSA |
| `../sheth_segment.py` | the parser, with the repairs of single articles |
| `../sheth_rows.py` | the importer: rows, Sanskrit equivalents, comparisons, audit, reports, samples |
| `../sheth_etyma.py` | reads the Sanskrit bracket of a row |
| `../sheth_references.py`, `sheth_sources.tsv`, `sheth_sources.py` (in the root) | reader and list of the cited works |
| `plain-audit.jsonl.gz`, `complex-audit.jsonl.gz` | one record for each article of the two files: rows, repairs, what was left out and why, every cited work. Written without compression, so that git keeps only what changes between two versions |
| `plain-report.json`, `complex-report.json`, `plain-sample.json`, `complex-sample.json` | their counts and the last seeded samples |
| `headwords.tsv` | 1,421 headwords that DDSA misreads or drops (`article`, `nth` headword, DDSA's reading, the book's, remark); "emended" in the remark means that the book itself has another spelling |
| `joint-vowels.tsv` | 1,001 compounds whose first vowel DDSA dropped (`article`, number of the ring, DDSA's reading, the book's) |
| `definition-words.tsv` | 5,357 misread Hindi words in definitions; `nth` tells equal words of an article apart, `scans` says how many of six OCR texts have the new reading |
| `quotation-words.tsv` | 1,823 misread words in Prakrit quotations and forms |
| `sanskrit-words.tsv` | 836 misread words in the Sanskrit brackets of the first part; those of the second are among the repairs in `../sheth_segment.py` |
| `cited-works.tsv` | 810 odd spellings of cited works, for one article or (`*`) for all |
| `cases.tsv` | 125 places that were once read wrongly, with the right value; the tests compare them |
| `print-review.tsv` | 1,515 odd readings that were looked up in the printed book; see below |

## How an article is read

An article runs: headword, label, `[Sanskrit]`, `१` definition (works), `२` label. definition; 'quotation'
(works). Verb forms (works). `वकृ.` participle (works). `°compound` label `[°Sanskrit]` definition …

- **Senses** are rows `sheth1923:p{page}:e{article}:s{sense}:v{spelling}`. The second and later spellings of a
  headword are variants of the first. Rows of an article that DDSA has twice are left out (eight articles).
- **A label holds until the next one.** In "वसु न. १ … ३ पुं. … ४ …" the fourth sense is masculine too. Only
  `ब.` (plural) belongs to a single sense.
- **Compounds** (`…:sub:{n}:s…`) are written out in full and derived from the headword that the ring stands
  for. The ring stands for the first headword unless the compound itself shows another one. The spelling that
  the book prints is in the locator. Where the book gives a compound a paragraph of its own (`°राय` after अगहिल्ल),
  DDSA makes an article of it. The row keeps the key of that article, but the word is written out and derived in the
  same way (`CONTINUED` in the parser, 33 articles).
- **Verb forms** (`…:paradigm:{n}`) and feminines have a row each, without a gloss, derived from the sense
  under which they stand. `Etymology` names the form ("present participle").
- **"See X"** stays a source note, without a gloss. "See above" and "see below" name the word in brackets. Where the
  book writes "the same meaning" (वही अर्थ), the meaning is repeated and a note says so.
- **Two or more headwords run together** in one article of DDSA are separate words (`…:article:{n}:s…`). So are the
  some twenty short articles that DDSA left out; each is added to the article before it.
- **Three articles are only the end of the article before**, and give no row: p133:e24 (a reference), p281:e20
  (a compound of p281:e19) and p636:e41 (the end of a quotation).
- **Sanskrit equivalents.** A headword with one clear equivalent in its bracket gives a row of the language `Sk` and a
  `related` comparison, which does not assert descent. Brackets with several equivalents, with a ring or with a root
  and a prefix give none, and compounds give none; their bracket stands in `Etymology`.
- **Language.** (अप) is Apabhraṃśa, (अशो) Aśokan Prakrit. (शौ), (मा), (पै) and (चूपै) are the dialect tags
  Śaurasenī, Māgadhī, Paiśācī and Cūlikāpaiśācī of Prakrit. A bare दे in the bracket means that Sheth takes the
  word as deśī, a word without a Sanskrit source.

## Repairs to DDSA's text

DDSA typed the book by hand and without proof-reading. These steps found the mistakes:

- the second part was read word by word against the page, and all words were compared with six machine-read texts of
  three scans;
- a small reader (a neural network that reads whole lines) was trained on the lines of the second part, once they
  were right, and read the whole book in two scans. It knows the type and the ring, and its mistakes are not those of DDSA.
  Every word on which both of its readings agree against the text was looked up on the page;
- the headwords were checked by the order of the alphabet, by the running titles and at the edge of each column, the
  second headwords of 2,060 braced groups by eye;
- the words after "see" were looked up among all headwords, the cited works line by line, the numbers of the senses,
  the parts of speech and the Sanskrit words by lists of what is odd;
- every correction that neither reading confirms was looked up once more.

The audits name every repair. Of the 302 articles of the first part that were drawn at random afterwards and read
against the page, none had a wrong word.

The rule: **follow the printed book.** Where DDSA agrees with the book, the reading stays, slip or not, and odd ones
are listed. There are two exceptions, both `emended` in the list below if the letters of the book are clear. Where the
book has an evident misprint, worn type or letters that cannot be told apart (घ/ध, ब/व, a lost hook or dot), the row
has the regular word. Where the book has another legible reading and it is wrong, it is changed only if the order of
the alphabet, the cited forms, the Sanskrit word or the dictionary's own headword prove it.

What DDSA gets wrong, for whoever reads its text elsewhere. In the articles of the first part it misreads 2.8 % of the
Hindi words in definitions (3,007 of 106,000), 2.3 % of the Sanskrit words (814 of 34,700), 3 % of the headwords (some
1,100 of 33,800) and 7 % of the words in quotations (816 of 11,300); in the second part the shares are about the same.

- letters that look alike: इ/ह, ब/व, भ/म, ल/स, म/स, घ/ध, न/म, न/त, म/य, य/प/थ, ट/च, ट्ट/ट्ठ, ड्ड/ड्डु, च/व, प/ष, ण/णा, द्र/द्ग,
  प्र/ग्र, ख/रव, श/स, ृ/ू/ु, ए/ो, े/ो, ी/ो, and the old झ read as भ;
- a dropped long vowel after the ring: `°पन्न` for `°ापन्न` (1,000 places); lost rings and lost sense numbers;
- a false or lost anusvara, above all after र् (पर्वंत for पर्वत); a lost virama at the end of a word (भगवान);
- **the dot on an i-sign** (हिं, सिं, विं, भिं, लिं), lost in one place of fifteen. The type has two shapes
  for "i with a dot", and typists and most machine readings take the second for a plain i. Only the page shows it;
- ण्ण, ण्ह, ज्ज read as णण, णह, ज in quotations and verb forms, and doubled letters lost in compounds (त्ति as ति).
  In the type of the quotations ण्ण looks like "एण";
- a word of the definition read as another real word (अमृत for अनृत, जूठा for झूठा);
- **the long ॄ of the roots** तॄ, जॄ, गॄ, कॄ "scatter" and पॄ, with the short sign in 30 of 31 places. The book
  prints two hooks under the letter; the short sign is one ligature with it (तृ, कृ "do");
- in the Sanskrit brackets (चरय् for चिरय्, क्लिम् for क्लम्, हृद् for ह्रद्) vowel signs, rings and viramas, the old
  ligatures क्ल and दृ, स्त्र for स्र;
- ा read as the full stop ।, commas and full stops read as स, ष or a semicolon, words cut in two or run together;
- labels misread or lost (वकृ, कृ, संकृ; the bracket's दे read as द), a wrong part of speech in two of a thousand
  places;
- abbreviations of cited works misread, and the `;` between two works lost;
- omitted words, lines and senses, short articles left out or run into the one before, and eight articles typed twice.

Three habits of the type are not misprints: क्व has the form of क्क, णण and णह stand for ण्ण and ण्ह in many quotations,
and र्त stands beside र्त्त. The rows have क्व, ण्ण and ण्ह; र्त and र्त्त, ँ and ं stay as DDSA has them.

## The printed book

**DDSA's pages are those of the second edition** (ed. V. S. Agrawala and D. Malvania, Varanasi: Prakrit Text
Society, 1963), not of the first of 1923–1928. The articles of the printed pages 546, 658, 678, 679 and 687 stand
on neighbouring pages at DDSA; none is missing. On some thirty pages on which a letter of the alphabet begins, DDSA's
articles stand in another order than in the book. Scans on archive.org:

| Item | Page *n* is image | |
|---|---|---|
| `Tyxh_paia-sadda-mahannavo-a-comprehensive-prakrit-hindi-dictionary-of-haragovind-das-` | *n* + 79 | clean; the one to look at |
| `PaiaSaddaMahannavoOCRPlusBookmarks` | *n* + 69 | worn, and some dots are gone; never decide from this one alone |
| `cxmi-paia-sadda-mahannavo-a-comprehensive-prakrit-hindi` | *n* + 76 | reprint of 1986, with more dots gone (p. 287 गंतुं, p. 658 भोउं) |

The list of cited texts that is in DDSA's front matter lacks two of its ten pages. They are images 23 and 24 of the
first of these scans.

## Cited works

`sheth_sources.tsv` has the 277 abbreviations of the printed list, each with its title and the page of the list. The
plays that Sheth cites through "नाट" have a scope of their own, because the same letters mean another work
there. "टी" and "भा" after a work mean its commentary (`…:commentary`), "टि" a footnote of the edition.
"(मा)" alone is the label of Māgadhī; the play with the same letters is always cited with a number.

Of the references, 57,014 are resolved in the first file and 53,973 in the second; 30 are not,
because the book names no work there or one that its list does not have. A reference below a sense number belongs to
that sense. Only the works were compared with the book, not the numbers of the passages.

Where the book cites the commentary of उप with the letters उव (p74:e21, p141:e10, p238:e6, p350:e7, p397:e35, p417:e36,
p542:e27, p593:e17, p606:e10, p756:e28, p814:e13, p883:e1) or उ (p786:e3, p919:e18), the rows have उप: the number and
"टी" show the work.

## Odd readings that were looked up

`print-review.tsv` (`article`, `kind`, `reading`, `note`) lists what is odd and was checked, so that nobody has
to look it up again. `reading` is what the row has, and "print X" in the note what the book has instead:

| Kind | Rows | Meaning |
|---|---:|---|
| `emended` | 572 | the book has a misprint, or another reading that is proved wrong, and DDSA the same or a third; the row has the regular word |
| `printed-so` | 236 | an odd reading that the book itself has; kept |
| `target-missing` | 135 | the book sends the reader to a word that the dictionary does not have in this spelling; kept |
| `hindi-as-printed` | 112 | an odd Hindi word that the book itself has; kept |
| `no-label` | 98 | the book gives no part of speech |
| `number-missing` | 68 | the book leaves out the number of a sense; the sense has a row of its own |
| `quotation-as-printed` | 68 | an odd reading in a quotation that the book itself has; kept |
| `numbers-irregular` | 64 | the numbers of the senses are out of order in the book itself; kept |
| `word-as-printed` | 50 | an odd headword, compound, form or Sanskrit equivalent that the book itself has; kept |
| `one-meaning` | 22 | two sentences without numbers in the book; kept as one sense |
| `work-supplied` | 18 | a cited work that DDSA dropped, supplied from the book |
| `abbreviation-unknown` | 15 | an abbreviation that is in the book but not in its list of works |
| `reference-unresolved` | 15 | the book names no work here |
| `form-queried` | 14 | the book itself puts a question mark after this word; the row has the tag `uncertain` |
| `slip-followed` | 11 | DDSA has a third reading; the row follows the book, slip or not |
| `verb-label` | 10 | the book labels this verb as an adjective or a noun; the row has the tag `verb` and a note |
| `reference-odd` | 7 | an odd reference that the book itself has, read as the note says |

## Running it

From the root of the data repository:

```sh
# both parts: rows, Sanskrit equivalents, comparisons, audits, reports, samples (half a minute)
uv run python data/other/forms/raw_data/sheth_rows.py                 # writes to tmp/sheth; look first
uv run python data/other/forms/raw_data/sheth_rows.py --install

uv run python sheth_sources.py                                        # cldf/tags.csv, after a change of sheth_sources.tsv
uv run python -m pytest -q tests/test_sheth_*.py
```

`source_checklists/20260911-sheth-acquisition-manifest.json` has the checksums of the pages that `sheth.py` copied;
neither is needed to run the importer.

The permanent address of a word follows the key of its row, not its spelling or its place. When a published row goes,
`data/other/form_aliases/20270101-sheth.csv` leads its address to the row of the same word.

The sound profile `sheth-ddsa` keeps Sheth's long ē and ō, nasals and the ring. `Phonemic` is blank, because the
dictionary gives no pronunciation.

## Not done

- The numbers of the cited passages, and whether ँ or ं stands in a Hindi word, were not compared with the book.
- A dot that is missing on an i-sign in both scans, or a letter that is worn in both, can still be wrong where no other
  word of the article shows it.
