# Published proto-forms quoted from STEDT

The database of the *Sino-Tibetan Etymological Dictionary and Thesaurus* (STEDT, University of California, Berkeley) quotes the proto-forms of many publications that are not online. Each table here has all forms of one publication as STEDT quotes them, with the entry of Jambu that a form belongs to. `build.py --install` writes the forms that have an entry into `data/other/forms/20270101-stedt-proto-forms.csv` and the entries into `data/other/params/20270101-stedt-proto-forms.csv`.

| Table | Publication | Forms | With an entry |
|---|---|---:|---:|
| `RB-PB.csv` | Robbins Burling, “Proto-Bodo”, *Language* 35 (1959), 433–453, <https://doi.org/10.2307/411231> | 112 | 87 |

## `RB-PB.csv`

Read on 2027-01-01 from STEDT's page of the source, <https://stedt.berkeley.edu/~stedt-cgi/rootcanal.pl/source/RB-PB>. The article itself was not compared. STEDT names no licence for its data; the forms and their page numbers are cited here as facts from Burling's article.

- `Record`: the number of the form in STEDT (its `rn`).
- `Form`, `Gloss`, `Page`: as in STEDT, without the star and without the signs `|` that STEDT puts between the parts of a word. `V` and `C` are a vowel and a consonant that Burling leaves open, and brackets hold what is uncertain. An apostrophe, as in *gre'ŋ*, stays as STEDT has it.
- `Entry`: the entry of Jambu, with the meaning of the whole set in `Entry_Gloss`. The IDs are those of `data/reconstructions/bodo-garo.csv` and `bodo-garo-words.csv`, which have the words.
- `Note`: why a form has no entry. Jambu's word lists of these languages ask for some 400 meanings, and most of these forms have another one.

Burling compared Garo with what was known in 1959 of Boro, Dimasa and the other languages, and calls their ancestor Proto-Bodo. Later work, and Jambu, call it Proto-Bodo-Garo.
