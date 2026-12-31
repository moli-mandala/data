# Linguistic Survey of India: Orissa (2002), eleven Munda word lists

*Linguistic Survey of India, Special Studies: Orissa* (Language Division, Office of the Registrar General, India, Kolkata, 2002) has a chapter on each of eleven Munda varieties, and each chapter ends with the same list of 250 prompts. The scan is at <https://archive.org/details/PARI.linguistic-survey-of-india---orissa> (SHA-256 `93620cdb9ae81dfeff5182d3f7f7a36bcf8872e53a149fe7b71b9be1ec2b7ea2`). The book is an Indian government publication with no explicit redistribution licence, so the scan is not kept here.

| List | Pages | Language in Jambu | Citation key |
|---|---|---|---|
| Bhumij | 267–269 | Mundari | `suresh2002bhumij` |
| Bonda | 279–281 | Remo | `gopalakrishnan2002bonda` |
| Didei | 295–297 | Gtaʔ | `vedamanickam2002didei` |
| Gutob | 311–313 | Gutob | `mukherjee2002gadaba` |
| Ho | 331–333 | Ho | `suresh2002ho` |
| Juang | 366–368 | Juang | `rajendran2002juang` |
| Kharia | 394–396 | Kharia | `rajendran2002kharia` |
| Mundari | 415–417 | Mundari | `suresh2002mundari` |
| Parengi | 437–439 | Gorum | `senkuttuvan2002parengi` |
| Santali | 452–454 | Santali | `suresh2002santali` |
| Savara | 471–473 | Sora | `anand2002savara` |

Each list has its own registered dialect tag. The survey names no village, so the tags carry no coordinates of their own.

## How it was read

`keyed/<list>.txt` has all 2,750 cells as printed, in the survey's typewriter notation (`T D N R L` retroflex, `S` ʂ, `M` ŋ, `O` ɔ, `A` a mid central vowel, `?` a glottal stop or checked consonant, `:` length). The cells were keyed from the page images. Ten lists were then compared cell by cell with SEAlang's copy; `sealang-comparison.json` has the 25 cells that differ, nearly all of them slips or added words in the copy. SEAlang prints *j* for the survey's *y* as well as for its *j*, so its text cannot replace the print. Parengi is not on SEAlang; its list was read twice, and 25 doubtful cells were read again at a higher resolution.

## What is installed

2,826 rows. Cells with two answers give two rows, and an answer repeated for the same meaning is merged. Two cells are blank in print. Eight rows are tagged `uncertain`, mostly because the print is smudged. The grammatical sketches and their examples are not extracted.

`conversion/orissa-munda.txt` turns the notation into Jambu's letters. *A* stands for the mid central vowel in the Kharia and Savara lists. A stop with *h* is an aspirate, as in the survey's own tables for Kharia and Santali. *ch* stays as printed, because several lists also write it for plain *c*: Bhumij *che:ne:* 'bird' is /ceNe/ in its own chapter.

```sh
uv run python data/other/forms/raw_data/orissa_munda_2002/import_source.py --install
```
