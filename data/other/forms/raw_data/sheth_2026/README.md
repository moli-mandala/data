# Sheth's *Pāia-sadda-mahaṇṇavo* (Prakrit–Hindi dictionary)

Hargovind Das T. Sheth's dictionary (Calcutta, 1923–1928; citation key `sheth1923`), read in the digital text
of Digital Dictionaries of South Asia (DDSA, https://dsal.uchicago.edu/dictionaries/sheth/), as copied on
11 September 2026: 952 pages, 41,638 articles. All of them are in Jambu, in two parts:

| | 14 September 2026 | 31 December 2026 |
|---|---:|---:|
| articles | 31,501 | 10,137 |
| … that give rows | 31,501 | 10,134 |
| Prakrit rows | 42,118 | 42,210 |
| … for headwords and their senses | 42,118 | 20,009 |
| … for compounds | 0 | 11,787 |
| … for verb forms and feminines | 0 | 10,414 |
| Sanskrit equivalents | 26,191 | 12,925 |
| comparisons of the two | 27,484 | 13,649 |
| rows that name the texts cited | 37,846 | 33,579 |

**Why there are two parts.** The first import took an article only when its whole body is one plain definition
per sense. It held back every article that also has verb forms, compounds behind a ring (°), senses that run
on, or loosely punctuated quotations and references. These articles are not damaged, and among them are nearly
all verbs of the dictionary: the first part has 203 rows with the tag `verb`, the second 10,360.

Reviews: [14 September](../../../../../source_checklists/20260914-sheth-review.md),
[Sanskrit equivalents](../../../../../source_checklists/20260914-sheth-sanskrit-review.md),
[31 December](../../../../../source_checklists/20261231-sheth-complex-review.md). Links to CDIAL:
[September](../../../../../curation/etymology-lab/sheth-cdial-20260921/REVIEW.md),
[December](../../../../../curation/etymology-lab/sheth-complex-cdial-20261231/REVIEW.md).

## Files

| File | What it is |
|---|---|
| `audit.jsonl.gz` | all 41,638 articles with their raw markup, and the rows or the reason for exclusion of the first import. This is the only text that both importers read |
| `../sheth.py`, `../sheth_parse.py`, `../sheth_integrate.py`, `../sheth_etyma.py` | the first import: copy of the pages, parser, rows, Sanskrit equivalents |
| `report.json`, `integration-manifest.json`, `sample.json`, `etymology-*.json*` | its counts, checksums, samples and the audit of the equivalents |
| `../sheth_segment.py` | the parser of the second import, with the repairs of single articles |
| `../sheth_complex.py` | the second import: rows, Sanskrit equivalents, audit |
| `complex-audit.jsonl.gz` | one record for each of the 10,137 articles: rows, repairs, what was left out and why, every cited work |
| `complex-report.json`, `complex-sample.json` | its counts and the last seeded sample |
| `joint-vowels.tsv` | 1,000 compounds whose first vowel DDSA dropped (`article`, number of the ring, DDSA's reading, the book's) |
| `definition-words.tsv` | 2,201 misread Hindi words in definitions; `scans` says how many of six OCR texts have the new reading |
| `quotation-words.tsv` | 955 misread words in Prakrit quotations, forms and headwords |
| `cited-works.tsv` | 753 odd spellings of cited works, for one article or (`*`) for all |
| `../sheth_references.py`, `sheth_sources.tsv`, `sheth_sources.py` (in the root) | reader and list of the cited works |
| `complex-cases.tsv` | 95 places that were once read wrongly, with the right value; the tests compare them |
| `print-review.tsv` | 1,096 odd readings that were looked up in the printed book; see below |

## How an article is read (31 December)

An article runs: headword, label, `[Sanskrit]`, `१` definition (works), `२` label. definition; 'quotation'
(works). Verb forms (works). `वकृ.` participle (works). `°compound` label `[°Sanskrit]` definition …

- **Senses** are rows `sheth1923:p{page}:e{article}:s{sense}:v{spelling}`, as in the first part. The second
  and later spellings of a headword are variants of the first.
- **A label holds until the next one.** In "वसु न. १ … ३ पुं. … ४ …" the fourth sense is masculine too. Only
  `ब.` (plural) belongs to a single sense. The first part does not do this (see "Not done").
- **Compounds** (`…:sub:{n}:s…`) are written out in full and derived from the headword that the ring stands
  for. The ring stands for the first headword unless the compound itself shows another one. The spelling that
  the book prints is in the locator.
- **Verb forms** (`…:paradigm:{n}`) and feminines have a row each, without a gloss, derived from the sense
  under which they stand. `Etymology` names the form ("present participle").
- **"See X"** stays a source note, without a gloss, as in the first part. Where the book writes "the same
  meaning" (वही अर्थ), the meaning is repeated and a note says so.
- **Two or more headwords run together** in one article of DDSA are separate words (`…:article:{n}:s…`).
- **Three articles are only the end of the article before**, and give no row: p133:e24 (a reference), p281:e20
  (a compound of p281:e19) and p636:e41 (the end of a quotation).
- **Sanskrit equivalents** follow the rules of the first part: a headword with one clear equivalent in its
  bracket gives a row of the language `Sk` and a `related` comparison, which does not assert descent. Brackets
  with several equivalents, with a ring or with a root and a prefix give none, and compounds give none; their
  bracket stands in `Etymology`.
- **Language.** (अप) is Apabhraṃśa, (अशो) Aśokan Prakrit. (शौ), (मा), (पै) and (चूपै) are the dialect tags
  Śaurasenī, Māgadhī, Paiśācī and Cūlikāpaiśācī of Prakrit. A bare दे in the bracket means that Sheth takes the
  word as deśī, a word without a Sanskrit source.

## Repairs to DDSA's text (31 December)

DDSA typed the book by hand and without proof-reading. Every reading that looked odd was looked up in scans of
the printed book, and all words were compared with six machine-read texts of these scans. About 2,400 places were
repaired by hand, besides the tables above. The audit names each of them.

The rule: **follow the printed book.** Where DDSA agrees with the book, the reading stays, slip or not, and odd ones
are listed. There are two exceptions. Where the book has an evident misprint, worn type or letters that cannot be
told apart, the row has the regular word, which DDSA has as a rule (`regular-kept` below). Where the book has another
legible reading and it is wrong, it is changed only if the order of the alphabet, the cited forms, the Sanskrit word
or the dictionary's own headword prove it (`emended`).

What DDSA gets wrong, for whoever corrects the first part or reads the text elsewhere:

- letters that look alike: इ/ह, ब/व, भ/म, ल/स, म/स, घ/ध, न/म, न/त, म/य, य/प/थ, ट/च, ट्ट/ट्ठ, ड्ड/ड्डु, च/व, प/ष, ण/णा, द्र/द्ग,
  प्र/ग्र, ख/रव, श/स, ृ/ू/ु, ए/ो, े/ो, ी/ो, and the old झ read as भ;
- a dropped long vowel after the ring: `°पन्न` for `°ापन्न` (1,000 places); lost rings and lost sense numbers;
- a false or lost anusvara, above all after र् (पर्वंत for पर्वत); a lost virama at the end of a word (भगवान);
- **the dot on an i-sign** (हिं, सिं, विं, भिं, लिं), lost in some 140 places, one in fifteen. The type has two shapes
  for "i with a dot", and typists and all machine readings take the second for a plain i. Only the page shows it. All
  50,000 i-signs were checked with a small classifier trained on the page images, which finds nine dots of ten, so
  about fifteen may still be missing;
- ण्ण, ण्ह, ज्ज read as णण, णह, ज in quotations and verb forms, and doubled letters lost in compounds (त्ति as ति);
  about 3 % of the words of the quotations are misread;
- about 1.7 % of the Hindi words in the definitions, sometimes as another real word (अमृत for अनृत);
- **the long ॄ of the roots** तॄ, जॄ, गॄ, कॄ "scatter" and पॄ, with the short sign in 30 of 31 places. The book
  prints two hooks under the letter; the short sign is one ligature with it (तृ, कृ "do"). No machine reading shows it;
- about 550 of the 25,126 words in Sanskrit brackets (चरय् for चिरय्, क्लिम् for क्लम्, हृद् for ह्रद्): vowel signs, rings
  and viramas, the old ligatures क्ल and दृ, स्त्र for स्र;
- ा read as the full stop ।, false or lost commas and full stops, words cut in two or run together;
- labels misread or lost (वकृ, कृ, संकृ; the bracket's दे read as द), 35 of 19,900 parts of speech, 28 of 2,126 words
  after "see";
- abbreviations of cited works misread, and the `;` between two works lost in about 185 places;
- omitted words, lines and senses, and short articles run into the one before.

What is left: a misreading that gives another word of the language, where all machine readings share it. Of the last
60 articles that were drawn at random and read against the page, none had an error; earlier samples had one in twenty.

## The printed book

**DDSA's pages are those of the second edition** (ed. V. S. Agrawala and D. Malvania, Varanasi: Prakrit Text
Society, 1963), not of the first of 1923–1928. The articles of the printed pages 546, 658, 678, 679 and 687 stand
on neighbouring pages at DDSA; none is missing. Scans on archive.org:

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
there. "टी" and "भा" after a work mean its commentary (`…:commentary`), "टि" another reading of the text.
"(मा)" alone is the label of Māgadhī; the play with the same letters is always cited with a number.

On 31 December the list was completed (195 entries before) and the first part was tagged again with it: 13,086 of
its rows have better `Sheth:` tags, and nothing else in them changed. Of the claims there, 56,862 are resolved and 286
are not; in the second part 53,962 and 30. A reference below a sense number belongs to that sense.

## Odd readings that were looked up

`print-review.tsv` (`article`, `kind`, `reading`, `note`) lists what is odd and was checked, so that nobody has
to look it up again:

| Kind | Rows | Meaning |
|---|---:|---|
| `printed-so` | 220 | an odd reading that the book itself has; kept |
| `emended` | 210 | the book has another reading, and so has DDSA (the same or a third); changed because the order of the alphabet, the forms, the Sanskrit or the headword prove it |
| `hindi-as-printed` | 119 | an odd Hindi word that the book itself has |
| `installed` | 94 | a mistake in a row of the first part, found on the way and not changed |
| `quotation-as-printed` | 62 | an odd reading in a quotation that the book itself has; kept |
| `number-missing` | 59 | the book leaves out the number of the last sense; the sense has a row of its own |
| `no-label` | 57 | the book gives no part of speech |
| `regular-kept` | 48 | the book has a misprint, worn type or letters that cannot be told apart (घ/ध); the row has the regular reading, as a rule DDSA's |
| `word-as-printed` | 48 | an odd headword, compound, form or Sanskrit equivalent that the book itself has; kept |
| `numbers-irregular` | 38 | the numbers of the senses are out of order in the book itself; kept |
| `reference-unresolved` | 24 | the book names no work here |
| `one-meaning` | 23 | two sentences without numbers in the book; kept as one sense |
| `target-missing` | 19 | the book sends the reader to a word that the dictionary does not have in this spelling |
| `work-supplied` | 18 | a cited work that DDSA dropped, supplied from the book |
| `abbreviation-unknown` | 16 | an abbreviation that is in the book but not in its list of works |
| `form-queried` | 14 | the book itself puts a question mark after this word; the row has the tag `uncertain` |
| `slip-followed` | 11 | DDSA has a third reading; the row follows the book, slip or not |
| `verb-label` | 10 | the book labels this verb as an adjective or a noun; the row has the tag `verb` and a note |
| `reference-odd` | 6 | an odd reference that the book itself has, read as the note says |

## Running it

From the root of the data repository:

```sh
# second part: rows, Sanskrit equivalents, comparisons, audit, report, sample (half a minute)
uv run python data/other/forms/raw_data/sheth_complex.py --output tmp/sheth-complex            # look first
uv run python data/other/forms/raw_data/sheth_complex.py --output tmp/sheth-complex --install

# first part. Always give this seed: with another one sample.json is no longer the sample that was read
uv run python data/other/forms/raw_data/sheth_integrate.py --output tmp/sheth-review --seed 20260916
uv run python data/other/forms/raw_data/sheth_etyma.py --output tmp/sheth-sanskrit

uv run python sheth_sources.py                                                                  # cldf/tags.csv, after a change of sheth_sources.tsv
uv run python -m pytest -q tests/test_sheth_*.py
```

`sheth.py` copies the pages from DDSA, and `source_checklists/20260911-sheth-acquisition-manifest.json` has their
checksums; neither is needed to run the importers. After a change that adds, drops or reorders rows of the second
part, run `curation/etymology-lab/sheth-complex-cdial-20261231/build_links.py --install` too: the links name a row
by its key and its place in the file.

The sound profile `sheth-ddsa` keeps Sheth's long ē and ō, nasals and the ring. `Phonemic` is blank, because the
dictionary gives no pronunciation.

## Not done

The rows of the first part were not compared with the printed book. What the work on the second part showed about them:

- In some 300 articles the gender or part of speech of an earlier sense was not carried on to the later ones, or
  the label of a later sense is missing.
- The rates of misread words are probably the same as above: 1 to 2 % of the Hindi words, 3 % of the words in
  quotations.
- In about 110 rows a word of the definition that stands in brackets was taken for a reference.
- 336 rows have groups of letters that Prakrit does not have, and in 1,863 definitions र् is followed by a false
  anusvara.
- 544 notes "see above" or "see below" do not name the word they mean.
- The 94 rows of kind `installed` in `print-review.tsv` are single mistakes with the right reading.
