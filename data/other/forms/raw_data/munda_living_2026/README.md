# Living Dictionaries: Gutob, Gtaʔ, Remo, Ho, Sora, Santali and Korku

Seven dictionaries of the Living Tongues Institute for Endangered Languages, from the public snapshots `https://snapshots.livingdictionaries.app/dictionaries/<name>.db.gz` retrieved on 2026-12-31. The collectors, speakers and snapshot checksums are in the `living-<name>2026` entries of `cldf/sources.bib`.

Reuse rests on the permission recorded in this repository on 2026-09-27 ("living dictionary is allowed per sarva"). The dictionaries state no Creative Commons licence. No recordings, pictures or speaker records are copied.

`export_snapshot.py` cuts the lexical fields out of a snapshot into `<name>-entries.jsonl.gz`, which holds every entry, also those that are not installed.

| Dictionary | Entries | Read as words | Repeats | Sentences | Without a gloss | Other | Rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gutob | 13,338 | 7,175 | 2,738 | 3,425 | 0 | 0 | 7,518 |
| Gtaʔ | 6,378 | 6,027 | 145 | 68 | 138 | 0 | 6,279 |
| Remo | 5,138 | 946 | 7 | 1,381 | 6 | 2,798 | 950 |
| Ho | 3,029 | 2,578 | 443 | 5 | 3 | 0 | 2,856 |
| Sora | 1,417 | 1,293 | 20 | 13 | 91 | 0 | 1,303 |
| Santali | 463 | 457 | 5 | 1 | 0 | 0 | 480 |
| Korku | 69 | 68 | 1 | 0 | 0 | 0 | 68 |

The Bhumij dictionary has only two entries and is left out.

## What is installed

- **Words and phrases only.** Sentences, commands of more than one word and glosses that are a full clause are left out, and the audit marks them.
- **Repeats.** Several recordings of one word with the same form and gloss are one row that cites every entry.
- **Remo.** 2,798 entries are copied from Bhattacharya 1968, as their notes say. Jambu has that dictionary from its own source, so they are not installed again.
- **Variants.** Forms joined by `~`, `/` or a comma are variants. Letters in brackets give the form with them and the form without them.
- **Grammar and loans.** Grammar labels inside a gloss become tags. The dictionaries' own remarks on Oriya, Hindi and English origin go into `Etymology` with the tag `loanword`.
- **Dialects.** The dialect labels of the Gtaʔ, Remo, Sora and Santali dictionaries are kept as registered dialect tags.

## Transcription

The forms are IPA and stay as typed in `Original`, apart from the typing errors listed in `TYPING` and `FORM_REPAIRS` and spaces beside a hyphen or `=`. Where a dictionary gives a separate pronunciation (Ho, Sora, Remo), it is in `Phonemic`. The field of the same name in the Gutob dictionary holds word-by-word glosses instead, and it only serves to recognise sentences there.

935 entries of the Gtaʔ dictionary have no dialect label. They come from another transcriber, who writes *j* for the affricate that the other entries write as *dʒ*, for example *joŋgukʰoʔɽeʔ* beside *dʒongu koʔɽeʔ* 'purple heron'. The importer gives these entries a `Phonemic` form with *dʒ*.

```sh
python3 -I data/other/forms/raw_data/munda_living_2026/export_snapshot.py gutob gutob.db.gz gutob-entries.jsonl.gz
uv run python data/other/forms/raw_data/munda_living_2026/import_source.py --install
```
