# Munda Lexical Archive: Sora, Gutob, Korku, Juang and Remo

Patricia J. Donegan and David Stampe, *Munda Lexical Archive* (2004). Jambu already had the archive's Gorum, Kharia, Gtaʔ and Ho files; this package adds the other five dictionaries. `LICENSE` has the archive's own terms, which allow reuse under the same terms.

The archive's site is offline. Its ASCII files are reprinted in `IndianLexicon.pdf` (<https://lakshminarayanlenasia.com/articles/IndianLexicon.pdf>, 5,111 pages, SHA-256 `b78a33a4c42f88852c299cabd3807c71a2014d6efd8051ff8c9ccedea99304f0`). `extract.py` cuts the five files out of its text layer without OCR. They are the `.txt` files here, with the PDF page numbers as `=== page N`.

| File | PDF pages | Key | Records | Read as entries | Copies | Left out | Rows |
|---|---|---|---:|---:|---:|---:|---:|
| Sora | 4333–4651 | `DSSO` | 7,955 | 5,259 | 2,329 | 367 | 6,073 |
| Gutob | 3458–3603 | `DSGU` | 3,227 | 2,243 | 742 | 242 | 2,558 |
| Korku | 3964–4101 | `DSKO` | 3,258 | 2,575 | 467 | 216 | 2,913 |
| Juang | 3604–3812 | `DSJU` | 3,897 | 1,607 | 1,040 | 1,250 | 1,948 |
| Remo | 4102–4332 | `DSRE` | 4,922 | 1,279 | 976 | 2,667 | 1,447 |

## How a record is read

    <form>(witness),,<variant>(witness) {POS} ``gloss''. |analysis. *comparison. !remark. #1234.

- **Copies.** The archive prints a compound under its own headword and again under each of its parts. The copies have the same number except for its last digit, so they are one entry here, read from the fullest copy.
- **Left out.** Example sentences (`{S}`), records whose gloss is empty or a placeholder (`X`, `G`, `F`, `di`), and in two files the forms that Jambu has from the original source: `(P)` in Juang is Pinnow 1960, and `(B)` in Remo is Bhattacharya 1968.
- **Several forms.** Forms joined by commas are variants. `/`, `//`, `\` and `\\` separate a full form from its combining form, and `|` a masculine from a feminine form.
- **Commentary.** `*…` goes into `Etymology`, `|…` into `Notes` as an analysis, and `??` gives the tag `uncertain`, unless it is only about the layout. Labels such as `NCF` are written out, and remarks of the editors to themselves (“CHECK HEADWORD”) are dropped. The audit keeps each record whole.
- **Witnesses.** Letters after a form stay in `Notes`. In the Juang file M is Matson 1964, and K and D are the Keonjhar and Dhenkanal dialects in Dasgupta 1978. In the Remo file F is Fernandez 1968 and H is not explained. The Sora file does not explain its letters.

## Letters

Each file has its own sound profile, `conversion/mla-<language>.txt`, because the capitals do not mean the same thing everywhere. The values were not guessed: they come from the articles that the Sora file has on its own letters (PDF pp. 4334–4618), and from words of the other files that SEAlang prints in IPA. For Gutob, 1,824 records could be matched by their numbers. Korku was compared with Girard's list (2,654 words), Remo with Fernandez (359), and Juang with Matson (1,094) and Dasgupta (683).

Some values stay doubtful: Gutob `Y` is shown as *y*, and Sora `+` as ɨ and `U` as *u*.

Rau 2019 cites 28 of these records under a Proto-Munda etymon. They carry that link here (`../munda_batch_2026/links.tsv`), and the excerpts that Jambu had for them in `data/munda/forms.csv` are gone. Three of his citations stay there: Korku *(bor)* has no gloss in the file, Juang *ij* occurs only in compounds, and Gutob *biroŋ/buroŋ* can be linked to only one of his two etyma, ‘hill’ and ‘forest’. The other new rows are not linked.

```sh
uv run python data/other/forms/raw_data/munda_lexical_archive_2004/import_source.py --install
```
