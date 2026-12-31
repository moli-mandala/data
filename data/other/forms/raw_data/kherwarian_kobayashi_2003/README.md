# Kobayashi, Murmu and Osada 2003, survey of Kherwarian dialects

Masato Kobayashi, Ganesh Murmu and Toshiki Osada, "Report on a Preliminary Survey of the Dialects of Kherwarian Languages", *Journal of Asian and African Studies* 66 (2003): 331–364, DOI 10.15026/20195. The article is free to read at <https://tufs.repo.nii.ac.jp/records/1980> (PDF SHA-256 `c38838a9170fd46474bd58318c75f8e30bfb24160b2c2fbed5c589c10277da71`); it is in copyright and is not kept here.

The tables on pp. 347–364 give 275 nouns in narrow IPA as spoken by three speakers of Ho, four of Mundari and five of Santali, recorded in February 2003. Every speaker's village is a registered dialect in `cldf/dialects.csv`. The report gives no coordinates, so the dialects have none.

## How it was read

`checked.tsv` has one line for each prompt and one column for each speaker. Its text started from SEAlang's copy, and all 3,300 cells were then compared by eye with the printed tables. `sealang-comparison.json` lists the cells that had to be corrected; the most serious slip there is that the answers for item 61, 'egg', are shifted by one Mundari speaker. SEAlang also gives wrong villages for three Mundari speakers. `prompts.tsv` has the English prompts, with the sense of the Hindi prompt where the English one is repeated or misleading.

## What is installed

3,517 rows: 1,411 Santali, 1,145 Mundari and 961 Ho. Fifteen cells are blank in print. A cell with several answers gives several rows.

Round brackets in the tables hold a sound that the speaker wrote but that was not heard in the recording. In such words the form as heard is the main row, and the full spelling is a variant of it (15 words).

The transcription is kept in `Original`; `conversion/kobayashi-kherwarian.txt` reduces it to Jambu's letters. Stress marks are dropped. The raised vowel after a final glottal stop is the release that the authors describe, and it stays a raised letter. The authors leave out the length of final stressed open syllables, which they say are always longer.

```sh
uv run python data/other/forms/raw_data/kherwarian_kobayashi_2003/import_source.py --install
```
