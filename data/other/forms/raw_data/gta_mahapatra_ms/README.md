# Mahapatra, Gtaʔ word list (manuscript)

Khageswar Mahapatra, *Gta' Word List*, unpublished manuscript, Santiniketan, without a date; keyed by David Stampe. `sealang.tsv` is SEAlang's digital copy (<http://sealang.net/munda/dictionary/search.pl?caller=database&include=mahapatra0000gta>, retrieved 2026-12-31, HTML SHA-256 `654a9df1e4fe36d39b39ad4a4f879364fff4a6e7bb1146b11fa4a314b0bb5019`). The page states no separate reuse licence. The manuscript itself is not online, so the copy could not be checked against it.

**The copy stops at the letter ɖ.** It has 1,345 records; the rest of the alphabet is missing.

## What is installed

1,304 rows. 58 records have no gloss and are left out. 248 rows are tagged `uncertain`, because the copy marks the form or the meaning with a question mark.

The notes of the copy are sorted as follows: comments (`!`) stay in `Notes`; words marked as Desia, Oriya or simply loans go into `Etymology` with the tag `loanword`; partner words (`[+ x]`) become “used with x”. `M:` quotes the glosses of a second source that the copy does not name, and they are kept as notes. Some notes were left in the copy's ASCII notation; the importer converts them.

```sh
uv run python data/other/forms/raw_data/gta_mahapatra_ms/import_source.py --install
```
