# Osada 1991, Father Ponette's Turi vocabulary

Toshiki Osada, "Father Ponette's Field Note on Turi with a Comparative Vocabulary", *Journal of Asian and African Studies* 42 (1991): 175–189, DOI 10.15026/21782. The article is free to read at <https://tufs.repo.nii.ac.jp/records/1835> (PDF SHA-256 `37efdb569f0135d1f07a5f8f302b64dd0df50ca2ce41052ae90e85e3d03079e6`); it is in copyright and is not kept here.

The words are those of Ernest Turi of Nawni village, Raigarh district, written down by Father Ponette. Osada added the cognates in the last column: S. = Santali (Bodding), M. = Mundari, Ho (Deeney 1978), Sd. = Sadri (Blain 1975), K. = Kurux, Mu = the page in Munda 1968, Pi = the entry in Pinnow 1959.

`keyed.txt` is the whole vocabulary, pp. 176–189, keyed from the print: 515 lines of `gloss|form|remark`. `sealang-comparison.json` lists the 25 lines where SEAlang's copy differs. In most of them a reference or a remark has slipped into the form; one entry, *alum rage* 'to lament, weep', is missing there.

All 515 lines are installed, as 525 rows, because some lines give two words. Osada's comparisons go into `Etymology`, with the sigla written out. Rows with only a Sadri comparison are not tagged as loans, because the article does not say which way a word was borrowed.

126 rows are linked to an etymon that Jambu has, on Osada's own references: 37 through a Pinnow set that Rau 2019 lists under a Proto-Munda etymon, and 89 to the Proto-Kherwarian reconstruction on the page of Munda 1968 that he cites. `../munda_batch_2026/links.tsv` lists them. A reference was not followed where the meaning or the form did not fit, such as V-315 for *keted* 'hard', or where the word is a compound.

```sh
uv run python data/other/forms/raw_data/turi_osada_1991/import_source.py --install
```
