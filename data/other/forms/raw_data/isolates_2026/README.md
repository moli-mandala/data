# Two word lists of isolates: Mohan's Nihali and de Silva's Vedda

| | Mohan 2018 | de Silva 1972 |
|---|---|---|
| Book | *Nihali Dictionary*, Endangered Languages Archive, 38 pages | *Vedda Language of Ceylon (Texts and Lexicon)*, Munich, the lexicon on pp. 69–96 |
| Copy read | [archive.org](https://archive.org/details/20240404_20240404_1326), a PDF made by a dictionary program | [archive.org](https://archive.org/details/m-w-sugathapala-de-silva-1972-vedda-language-of-ceylon-texts-and-lexicon), a scan of the typescript |
| Language | Nihali of Jamod, Buldana district, recorded in December 2012 | Vedda |
| Table | `mohan-nihali.tsv`, 897 records | `desilva-vedda.tsv`, 550 records |
| Rows | 897, of which 45 are variants of another | 514, of which 13 are variants; 34 names of people, clans and places are left out, and two words that the lexicon has twice stand once |
| Key | `mohan2018nihali` | `desilva1972vedda` |

Correct a reading in the table and run

    python3 data/other/forms/raw_data/isolates_2026/import_source.py --install [mohan-nihali | desilva-vedda]

The script writes the CSV, `…-audit.jsonl` with every record, `…-manifest.json` with the checksums, and
`…-sample.json` with 20 rows drawn at random. It needs neither the network nor the PDFs, which are not here:
neither book states a licence that would allow it.

## Mohan's Nihali

The text of the PDF can be copied, but it loses the nasal vowels and *š* of the headwords without a trace.
All headwords were therefore compared with the page images, and 25 were put right. One entry (*pãso* ‘five’,
p. 28) shows only on the image.

Mohan defines words as a learner's dictionary does (“the action of asking for sth formally or politely”) and
adds a Hindi equivalent. The meaning in Jambu is a short wording that agrees with both (*manʈiŋka* ‘to
request, to beg’); the printed definition stands in the audit. Word classes are Mohan's, except in six
entries whose meaning shows another one, with a note.

Where the book prints two spellings with a slash, each is a row, and so is a synonym that has no entry of its own.

## De Silva's Vedda

The lexicon was typed from the page images, since the text layer of the scan is of no use. `aa ää ee ii oo uu`
are long vowels, and `ňg ňd ňḍ m̌b` the half nasals of Sinhala (`conversion/desilva-vedda.txt`). The numbers of
his declensions and conjugations are in the notes.

Of the phrases under a headword those are in that have a meaning of their own (*hinaapojjak mandokaranavaa*
‘to smile’, literally ‘to make a smile’); they derive from the headword. Sentences are left out, and so are
the texts on pp. 1–67.

## Origins

Neither book gives any. The origins of the Nihali words are in `../nihali_links_2026/`, together with those of
the five other Nihali sources. 322 Vedda words lead to the Sinhala words that they come from and 35 to a
Vedda word of another list, 33 of them with doubt (`data/other/forms/etymologies/20261231-desilva-vedda.csv`). Most names of things are a Sinhala word
with an ending that Sinhala does not have, *-pojja* (154 words) or *-tana* (22); the ending has no origin here.
