# Memoni Living Dictionary

*Memoni*, by Aleena Yousuf, Living Tongues Institute for Endangered Languages, <https://livingdictionaries.app/memoni>. Read from the public snapshot <https://snapshots.livingdictionaries.app/dictionaries/memoni.db.gz>, taken on 2026-12-31 (last modified 2026-10-23, SHA-256 `fef3ed78b9d331fe9f86f43f381f308c12ab4fad3c67f2c8d786526b9033e2df`).

Reuse rests on the permission recorded in this repository on 2026-09-27 (“living dictionary is allowed per sarva”). The dictionary states no Creative Commons licence. No recordings, pictures or speaker records are copied.

| | |
|---|---:|
| entries | 444 |
| that repeat a word with the same or another meaning, cited in one row | 31 |
| not installed: an entry without a meaning, and *petti* as “telephone” | 2 |
| words of the entries | 411 |
| words and spellings from the grammar lessons | 75 |
| **Rows** | **486** |

`entries.tsv` has the entries as typed. Its columns `Gloss` and `Tags` are how they are read: spelling mistakes of the English are corrected (“strenght”), and the word class is changed where it cannot be right (most adjectives are typed as nouns).

`lesson-words.tsv` has the words that stand only in the dictionary's sixteen grammar lessons, and the pronouns, the postpositions and the forms of “to be” from there. The example sentences and the tables of verb endings are not installed.

## Spelling

The words are in an informal, English-based spelling. The profile `memoni-living` converts only what is clear in it:

- `aa ee oo` are long vowels, `ei` is a long *e*, and a capital `N` marks a nasal vowel. Length and nasality are often left out (*raat* ‘night’, but *rasi* ‘rope’).
- `th` stands for t, tʰ and ṭʰ alike (*thel* ‘oil’, *thando* ‘cold’), so it stays `th`.
- `t d r n` do not tell dental from retroflex, and implosives are not marked.
- A final `h` is mostly silent (*neh* ‘and’).

A sound that is missing in this spelling is therefore no evidence that Memoni lacks it.

`links.csv` holds the origins: the entry of Turner's *Comparative Dictionary* for an inherited word, the lender for a loan.

```sh
make ingest SOURCE=20261231-memoni-living
```
