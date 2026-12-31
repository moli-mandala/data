# Minegishi and Murmu 2001, Santali Basic Lexicon

Makoto Minegishi and Ganesh Murmu, *Santali Basic Lexicon with Grammatical Notes* (Asian and African Basic Lexicon Series 38, ILCAA, Tokyo University of Foreign Studies, 2001). The book is open access under CC BY 4.0: record <https://tufs.repo.nii.ac.jp/records/2000648>, DOI 10.15026/0002000648, PDF SHA-256 `1818db0e0305e8ef03389384be35b339b9c0734524b50a64185d32e402c058de`. It is an image-only scan of 265 pages (printed page = PDF page − 18).

The words are Ganesh Murmu's own, from East Singhbhum, collected between 1989 and 2000. They cover the first thousand items of the ILCAA questionnaire and other words found on the way. The rows use the registered Singhbhum dialect of Santali.

`keyed.txt` holds the whole lexicon, pp. 1–199: 1,156 entries and 110 further sections (the book's ◇). It was keyed by eye and then checked in four ways:

- each phonetic form against the book's own Devanagari spelling;
- the number of ◇ signs on every page, found by template matching;
- the headwords against the index labels in the page margins;
- every form and sense against SEAlang's digital copy. `sealang-comparison.json` lists 19 forms that the copy misreads, 11 words that it leaves out and 28 entries where it has fewer senses.

## What is installed

One row for each headword and part of speech, with numbered senses joined by a semicolon. Seven cross-references become variants of the entry they point to.

- `Native` is the printed Devanagari.
- `Notes` gives the *kana* form (the progressive, which the authors print because its formation is irregular), synonyms and antonyms.
- Part-of-speech labels become tags. Six labels that contradict the gloss are corrected in `LABELS`.
- Five misprinted phonetic forms, three wrong English glosses and the misspelt English words are corrected in the importer. The audit keeps the print.

The example sentences, the Japanese glosses and the grammatical notes were not keyed. A few compounds appear only as examples; of those, only *sẽṇa hoṛ* 'adult', which has its own index number, is included.

## Transcription

The book uses ṭ ḍ ṛ ṇ ṅ ñ, ʔ, ə, and ˺ for an unreleased stop; its consonant table lists *ph th ṭh ch kh* and the voiced series as aspirated stops, but treats *ṛh* as two sounds. ṃ is a nasal with the place of the next consonant. The authors say that a final stop without ˺ marks a loan from Hindi or a neighbour; the rows do not tag this.

## Rebuild

```sh
uv run python data/other/forms/raw_data/santali_minegishi_murmu_2001/import_source.py --install
```

All 20 rows of the seeded sample (`minegishi-santali-sample.json`) were compared with the printed page: no errors.
