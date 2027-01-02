# Biddulph's nine other vocabularies of 1880

John Biddulph, *Tribes of the Hindoo Koosh* (Calcutta: Office of the Superintendent of Government Printing, 1880),
Appendices B–J, pp. xl–clxix, from the same [scan](https://archive.org/details/dli.pahar.0973) as the [Burushaski of
Nager](../biddulph_nager_1880/README.md) in Appendix A. The book is in the public domain. For Chilisso, Gowro, Kalami,
Gawar-Bati and Yidgha these are among the oldest word lists that exist.

| Appendix | Biddulph's name | in Jambu | pages | words |
|---|---|---|---|---:|
| B | Shina (Gilgit dialect) | Shina, dialect Gilgit | xl–lxiv | 698 |
| C | Chiliss | Chilisso | lxv–lxxvi | 245 |
| D | Torwâlâk | Torwali | lxxvii–xci | 568 |
| E | Bushkarik | Kalami (Bashkarik) | xcii–ciii | 337 |
| F | Gowro | Gowro | civ–cxv | 349 |
| G | Narisati | Gawar-Bati | cxvi–cxx | 173 |
| H | Khowar | Khowar | cxxi–cxliv | 648 |
| I | Bushgali | Katë | cxlv–cliii | 336 |
| J | Yidghah | Yidgha | cliv–clxix | 590 |

`words.tsv` has a line for each word and `links.tsv` one for each word with an origin outside its own list. Correct a
reading or an origin there and run

    python3 data/other/forms/raw_data/biddulph_hindukush_1880/import_source.py --install
    python3 data/other/forms/raw_data/biddulph_hindukush_1880/build_links.py --install

The first writes the CSV, `biddulph-hindukush-audit.jsonl`, `biddulph-hindukush-manifest.json` with the checksums and
`biddulph-hindukush-sample.json` with 20 rows drawn at random, the second the file of links in
`data/other/forms/etymologies/`. Neither needs the network or the scan.

## Rows

- A word that stands under several English headwords is one row, and its `Printed` column names them all. Two words
  that are written alike are two rows, `gah:1` ‘also’ and `gah:2` ‘valley’.
- Shina, Chilisso, Torwali and Kalami have Biddulph's gender, `m` or `f`. The feminine, the plural and other spellings
  of the word are in the note, and so are the cases of a pronoun and the imperative of a verb.
- `Printed` has each mark after the form that it belongs to. In the lists of Chilisso and Kalami the book puts *pl.*
  before the plural and the gender last: “kân pl., kunné m.” is a masculine *kân* with the plural *kunné*, as the
  declension of *gôt*, plural *gôté*, shows (p. lxv).
- Phrases and compounds lead to their parts where the list has them. Biddulph does not say what a word is made of, so
  these links name Claude as their source.
- The numerals and some pronouns, verbs and postpositions come from the sketches of grammar. Sentences, and inflected
  forms of words that the list has, are left out.

## Reading and spelling

The 82 pages were typed from the images, and every word was read against its page a second time at full size. The dot
under *j* (French *j*, Jambu's *ź*) is so faint that it was the most frequent mistake of the first reading. Three
misprints have a note: Chilisso *nyoo* ‘heart’ for *hyoo*, Yidgha *ielt* ‘swift’ for *jelt*, and “Been” for “Bean” in
the Torwali list.

Biddulph writes “according to simple English pronunciation, eked out with signs”; the table in the [notes on
Nager](../biddulph_nager_1880/README.md#reading-and-spelling) has Biddulph's letters. The column `Original` keeps the print.
What a few of them stand for depends on the language, so there are three profiles in `conversion/`:

| Print | `biddulph-khowar` (Khowar, Kati, Yidgha) | `biddulph-torwali` (Torwali, Kalami) | `biddulph-shina` (Shina, Chilisso, Gowro, Gawar-Bati) |
|---|---|---|---|
| kh, gh | x, ɣ | x, ɣ; gʰ in ‘horse’ and ‘mare’ | kʰ, gʰ; ɣ between vowels in Shina; x, ɣ in loans |
| lh | – | ɬ | ɬ |
| thr | θr in one Kati word, for which Biddulph names the English *th* | – | – |

Newer lists of the same languages settled these values. Like the list of Nager, these do not tell retroflex consonants
from others and mark only some of the aspirates: Shina *dâki* ‘back’ is *ḍāki*. In Gawar-Bati *sh* and *s* can stand
for *ɬ* (*shê* ‘three’).

## Origins

| | Turner or a set of Jambu's own | old Iranian or Nuristani form | loan | same word in a newer dictionary | formed from a word elsewhere | another word of the list | none |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shina | 380 | | 37 | 123 | 17 | 55 | 86 |
| Chilisso | 166 | | 22 | 6 | 4 | 13 | 34 |
| Torwali | 324 | | 89 | 43 | 13 | 24 | 75 |
| Kalami | 216 | | 38 | 10 | 7 | 23 | 43 |
| Gowro | 210 | | 40 | 19 | 12 | 20 | 48 |
| Gawar-Bati | 121 | | 16 | 8 | 3 | 3 | 22 |
| Khowar | 257 | | 96 | 150 | 11 | 71 | 63 |
| Kati | 216 | 15 | 14 | 9 | 24 | 23 | 35 |
| Yidgha | | 171 | 167 | 32 | 25 | 55 | 140 |
| **together** | 1,890 | 186 | 519 | 400 | 116 | 287 | 546 |

The book gives no origins. Claude Opus 5.6 worked them out, and every link names it after the work that it rests on.
Only where Turner quotes Biddulph's own word (45 words) does Turner's dictionary stand alone. A program listed for each
word Turner's entries, and words of the same and of neighbouring languages, that are near it in form and meaning;
Claude chose among them and read each link once more beside its entry.

- A word leads to Turner's entry where a neighbouring or newer form of it stands there or the sound laws of the
  language lead to it. A word that a newer dictionary of the language has without an origin leads to that word
  (`variant`).
- Four words for ‘short’ and ‘low’ and Khowar *loliko* ‘to see’ lead to sets of Jambu's own (j477, j478), which take
  these words of the north-west out of Turner's entries 3895 and 10922.
- **Kati** words lead to the same entries of Turner's as the Katë words that Strand collected, or where Turner has none to
  an old form of Nuristani alone. Whether a Nuristani word below an Indo-Aryan entry is inherited or borrowed is
  decided for all sources together (`nuristani_origins.py`).
- **Yidgha** is Iranian. Its words lead to the Proto-Indo-Iranian entries, or to the Proto-Iranian forms of Cheung
  (2007) and of Rastorgueva and Ėdel'man (2000–).
- **Loans** lead to the word of the language that they were borrowed from, mostly Persian or, through it, Arabic.
  124 of them lead to Steingass's dictionary (1892), which no release has yet. In their lines of `links.tsv` the target is
  the key of Steingass's row, and `build_links.py` works out its address.
- A link is `uncertain` (146 words) where a sound, an ending or the meaning is not explained, or where a neighbour can
  have the word from the other side, and `Note` says what.

The 546 words without an origin are mostly verbs and words that only these lists have. Some have a counterpart in a
neighbouring language, but no entry that covers them, such as Shina *muchâr* ‘proud’, which Burushaski has too.
