# Word lists of Ladakh (Keller 1986)

Keller, Barb. 1986. *Ladakh survey report*. Unpublished typescript, 24 pp.
[Scan](https://archive.org/details/ladakh-survey-report), put online by the Forum for Language Initiatives.

The report names neither its author nor its year. A list of the "South Asia Survey Library" of 1990 has it
under "Keller, Barb", and the text tells of fieldwork in the summer of 1985 and "this summer", 1986. It calls
itself an addition to the author's thesis on the languages of Ladakh, which could not be found. The record says
nothing about a licence. Jambu takes only the words, and the scan is not in this repository.

After ten typed pages come fourteen handwritten ones (11–24 of the scan) with 210 English words and the word for
each in eight columns. They follow the questionnaire of the *Sociolinguistic Survey of Northern Pakistan* (1992).

| Column | In Jambu | Words |
|---|---|---|
| Purik | Purik | 201 |
| Balti | Balti | 201 |
| Shamskat ("the Shamma dialect") | Ladakhi, Shamskat | 195 |
| Amdo | Amdo Tibetan | 193 |
| Zanskari | Zanskari | 131 |
| Tibetan | Tibetan, Lhasa | 136 |
| Leh | Ladakhi, Leh | 142 |
| Nubra | Ladakhi, Nubra | 130 |

The report compares Ladakhi with "standard spoken Tibetan (i.e. Lhasa variety)", so the column headed Tibetan is
taken for that. It says nothing of the speakers, the villages or the Amdo list. The points on the map are
therefore modern ones. Amdo is not spoken in South Asia and stays because the source has it beside the others.

## The tables

- `cells.csv`: the lists as written, a line for each English word and a column for each variety.
- `notes.csv`: 73 words that need more than their line says.
- `links.csv`: the origins of 71 words.
- `audit.csv`: what became of each word, and of the 30 places without one. 23 of these have only a U, which
  probably stands for an Urdu word: they are potatoes, mangoes, tomatoes, cabbage, the hammer and the week, and
  the Amdo column has the word "Chinese" in some of the same lines.

The pages were read twice from enlarged images, and each reading was compared with the Balti and Purik lists of
1992 and with the other columns. 55 places changed in the second reading. Braces in `cells.csv` tell where the
ink is blotted or a letter struck out.

**Words in the wrong line.** 25 answers belong to another English word than the one in their line. Some columns
are one line off for a while (Shamskat has 'sky' under 'sun' and 'sun' under 'sky'), and some questions were
misheard: 'eggs' for "axe", 'aunt' for "ant", 'heavy' for "wet" (weight). Such a word has its real meaning in
Jambu and a remark that says where it stands. Nine more answers repeat what another line has with the same
meaning, and both lines are one row. Jäschke's *Tibetan–English Dictionary* of 1881 and the survey of 1992 served
as the check. Where neither decides, the meaning of the line stays and the remark begins with "perhaps".

**Verbs** stand in the form that the speaker used, which differs from word to word. They are given as 'to eat' and
so on, as the line has them.

## Spelling

`Form` keeps the signs of the source, which are those of American linguists of the time.
`conversion/keller-ladakh.txt` turns them into Jambu's:

| In the lists | In Jambu |
|---|---|
| `č`, `š`, `ƶ` (z with a bar) | `c`, `ś`, `ź` |
| `ts` or `tz`, `dz`, `dj` or `dƶ` | `ʦ`, `ʣ`, `j` |
| `ṣ`, `ṣ̌` | `ṣ` |
| `ny`, `nʸ` | `ñ` |
| `ḳ` | `q` |
| `ǥ`, `đ`, `ƀ` (letters with a bar) | `ɣ`, `ð`, `β` |
| `ꝁ`, `ħ` | `x` |
| `ṙ`, `ř`, `r̃`, `r̄`, `ɍ` | `r` |
| `h` or `ʰ` after a stop | `ʰ` |
| small raised letters, as in `ʳgo` 'head', `ᵊmök` 'eye' | full letters |
| hook below a vowel, dot behind it | nasal vowel, long vowel |
| `ʌ`, `ɩ`, `ʊ`, `ï`, `u̇` | `a`, `i`, `u`, `ɨ`, `ʉ` |

A circle with a slanting stroke in two words for 'axe' is read as `θ`. `(H)` behind a word is taken for
"honorific", and `(f)` behind two words for 'to eat' for "familiar".

## Origins

The words are Tibetan for the most part, and Jambu has no old forms for them yet. Where a remark names the
written Tibetan word, it is in Wylie's spelling. `links.csv` has

- 15 loans. Five go back to Turner's entries (Balti and Shamskat 'tomato' to Sanskrit *vātiṅgaṇa* 'egg-plant',
  'buffalo' in three columns to *mahiṣa*), the others to Urdu, Persian, Kashmiri, English and Chinese. Purik and
  Balti *šadi* 'monkey' is Persian *shādī* 'joy', which Steingass also gives as 'an ape';
- 56 words made of others in the lists, such as the numbers 11 and 12, or *mar-nag* 'oil', 'black butter'.

The origins were worked out by Claude Opus 5.6, and three of them are marked as uncertain.

## Running it

```
uv run python data/other/forms/raw_data/keller_1986/import_source.py --install
```

It needs no scan. `sample.csv` holds 40 rows, five of each column, drawn with the seed 1986. All were compared
with the page images in January 2027 and agree with them.
