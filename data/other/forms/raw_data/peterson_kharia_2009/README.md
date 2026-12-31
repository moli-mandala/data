# Peterson 2009, A Kharia-English Lexicon

John Peterson, "A Kharia-English Lexicon", *Himalayan Linguistics Archive* 5 (2009): i–xv, 1–212, DOI 10.5070/H90023672. The PDF is free to read at <https://escholarship.org/uc/item/4566c4bw> (SHA-256 `88713cf50516eb7dd26f750cd38b2d880b21c5037ef27af1230d840ac80a1d7f`), but it says "© 2009 All rights reserved". **Neither the PDF nor its text is kept here.** The audit has the printed headword of each entry and only a checksum of its definition.

## How it was read

The PDF has a text layer, so there is no OCR. `extract.py` puts the two columns in order and uses the fonts to tell headwords, phrases, raised glottal stops and homonym numbers apart. `repairs.tsv` rewrites 198 entries whose definition mixes the meaning with discussion or cannot be split by rule. Printed page 1 is page 16 of the file.

## What is installed

7,285 rows from all 212 pages. Of the 6,754 records, 5,943 are entries or phrases with a meaning. 809 only refer to another entry; they add a variant where the other entry does not already have the form. Two are left out, because one has no headword in print and one has no meaning.

- **Variants and phrases.** Headwords printed side by side are variants. A phrase listed under a headword is a row of its own that names the headword as its parent, or its etymon if it is linked to one. A phrase printed under two headwords is one row that cites both pages and names both parents.
- **Loans.** Peterson's `<` means that a word has a closely related form in the other language and possibly comes from it. These rows say "Probably borrowed; compare …" and have the tag `loanword`. Where he adds a question mark they say "Perhaps …" and have no tag.
- **Sources.** His sigla are written out in `Notes`: Pinnow 1965a and 1965b, Biligiri 1965, Roy and Roy 1937, Floor et al. 1934, and his own texts.
- **Not taken over.** Example sentences, the longer comments on grammar (about 210 entries), and the tables on pp. 142–143, whose words have entries of their own.

Rau 2019 cites 93 words from this lexicon under Proto-Munda etyma. 88 of them were found here and carry that link (`../munda_batch_2026/links.tsv`), and the excerpts that Jambu had for them in `data/munda/forms.csv` are gone. Five stay there: *juŋ* ‘foot’ and *gaˀɖ* ‘cut’ are not headwords, *laʔ* ‘scrape’ could be either of two entries, *dab* ‘cover’ is a Hindi loan for Peterson, and *biru* can be linked to only one of the two etyma ‘hill’ and ‘forest’.

```sh
pdftohtml -xml -i -hidden -f 16 -l 227 lexicon.pdf lexicon
python3 -I data/other/forms/raw_data/peterson_kharia_2009/extract.py lexicon.xml lines.jsonl.gz
uv run python data/other/forms/raw_data/peterson_kharia_2009/import_source.py --lines lines.jsonl.gz --install
```
