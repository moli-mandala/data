# Caughley's Chepang dictionary (2000)

Caughley, Ross C. 2000. *Dictionary of Chepang: A Tibeto-Burman Language of Nepal*. Pacific Linguistics 502.
Canberra: Research School of Pacific and Asian Studies, Australian National University.
[DOI 10.15144/PL-502](https://doi.org/10.15144/PL-502), [open copy](http://hdl.handle.net/1885/146100) under CC BY-SA 4.0
(the same page links to CC BY 4.0).

Chepang is spoken in the hills west of Kathmandu. Ross Caughley, a linguist of SIL, also made the Chepang lists that SIL
printed in [1970](../pike_1970/README.md) and [1973](../hale_1973/README.md).

## Where the text comes from

The book could not be reached from here, so the text is that of the
[STEDT database](https://stedtdb.johnblowe.com/) in Berkeley, which has the whole dictionary as typed text (its source
`RC-DOC`, language 1977). It was fetched on 2 January 2027 as one page,
`https://stedtdb.johnblowe.com/gnis?lexicon.lgid=1977`. STEDT names no licence. `stedt.csv` keeps the record number, the
form, the meaning, the word class and the numbers that STEDT gives to roots of Tibeto-Burman. Two signs that STEDT
puts into a form to cut it (`◦` and `|`) are left out. The pages and the example sentences of the book are not in
STEDT's text.

As a check, the 306 Chepang words that Zoller (2023) quotes were looked up: 271 stand in STEDT's text with the same
letters, and 265 of these with the same or a similar meaning.

## The tables

- `stedt.csv`: 9,286 records.
- `corrections.csv`: 113 typing slips, such as `lam.baw?-` for `lam.bawʔ-`, "seight years ago" and brackets that are not
  closed.
- `origins.csv`: the 381 remarks of the dictionary on a word's origin, `(<N bəDhnu increase)`, and the same in plain
  words, "from Nepali bəḍhnu ‘increase’". They stand in the column Etymology.
- `alternatives.csv`: 40 entries give two or more forms with a stroke, `gu.mi.pa/ma` 'sky god (male), earth goddess'. They
  are written out, each with its meaning where the forms differ in it. The first is the main form.
- `meanings.csv`: 385 meanings written by hand, where the rules below would go wrong, or where a list of objects after a
  comma would pass for further meanings (`fill container, stomach` is "to fill (a container or the stomach)").
- `same.csv`: 331 records that repeat another one. The dictionary lists many compounds under each of their parts, such as
  `ram.suyʔ` 'sickle' under both words, with other wording. The fuller record is kept and cites both, and the other
  wording stands in its notes.
- `links.csv`: the origins.
- `audit.csv`: a line for each record, with what became of it. One is left out: in `krən.j?k-` a vowel cannot be read.

8,954 records and 43 second forms make 8,997 rows.

## Meanings

`glosses.py` writes the meanings in plain words:

| In the dictionary | Here |
|---|---|
| `plant (sp.), vine, with edible seed` | a kind of plant, vine (with edible seed) |
| `evil spirit (sp.), wife of Tawʔlan` | name of an evil spirit (wife of Tawʔlan) |
| `have smell (sp.), sour` | to have a certain smell (sour) |
| verbs: `hunt`, `be stunted` | to hunt, to be stunted |
| verbs: `hot`, `free, at ease` | the same, and the tag `adj` |
| `(ch.)`, `(ext.)`, `(met.)`, `(gen.)` | (in chants), (by extension), (metaphorically), (in general) |
| `(arch.)`, `(myth.)`, `(cos.)`, `(euph.)`, `(obsc.)` | (archaic), (in myths), (in cosmology), (euphemism), (obscene) |
| `{-caʔ}` | the note "form of the morpheme -caʔ" |

What describes a plant or an animal stands in brackets after its name, so that "ant, black" is not taken for a word for
'black' when Jambu looks for the meaning of a word. Words "in chants" belong to the language of the shamans' songs and prayers.

The marks of dialects are tags: Bujheli (B), Western (WD), Eastern (ED), South-western (SW), North-eastern (NED) and Far
eastern (FE), 233 words in all. In five entries the mark belongs to one of several meanings only and stands there in words.

## Spelling

`Form` keeps the dictionary's spelling. `conversion/caughley-chepang.txt` turns it into Jambu's: `a` is the low vowel
(`ā`), `ə` the mid one (`a`), `w` is `v`, a consonant with `h` is aspirated or breathy (`gʰ`, `mʰ`, `ŋʰ`), and the point between
syllables goes. Brackets enclose a part that can be left out, `gay.(syaʔ)`. Before `hl`, `hm`, `hr` and so on the
dictionary writes the `h` first, and it stays so.

## Origins

451 words have an origin. The dictionary itself marks 377 records as borrowed, nearly all from Nepali; 78 more loans, and
words made with them, were found by Claude Opus 5.6.

| | Words |
|---|---|
| borrowed, with the source word | 355 |
| borrowed, where Jambu does not have the source word | 28 |
| made of a borrowed and another word | 68 |
| of all these, uncertain | 62 |

Most loans lead to Turner's Nepali dictionary of 1931. Who says so stands in `Source`: the dictionary alone where it
names the source word, both the dictionary and Claude where it names only the language, and Claude alone where it says
nothing. In 16 words the dictionary names another word or none, and Turner's entry decides. All links were read twice
beside their source word.

The native words have no old forms yet. STEDT's numbers for the roots in 1,015 records (`Roots` in `stedt.csv`) would be
a start for that.

## Running it

```
uv run python data/other/forms/raw_data/caughley_2000/import_source.py --install
```

It needs nothing from the net. `sample.csv` holds 50 rows, drawn with the seed 2000.
