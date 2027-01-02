# Hayward's word table of 1871

George W. Hayward, “Letters … on his Explorations in Gilgit and Yassin”, *Journal of the Royal Geographical Society* 41
(1871): 1–46, has a table “Vocabularies of the Dialects of Dardistan, Wakhán, Shignán, and Roshnán” on pp. 18–30
([scan](https://archive.org/details/dli.pahar.0699); printed page = PDF page − 5). The volume is in the public domain.
The two Burushaski lists and the Khowar one are nine years older than Biddulph's. Hayward was in Gilgit and Yasin in
February and March 1870 and never got to Wakhan, Shughnan or Roshan; the letters do not say who gave the words.

| List | Hayward's name | in Jambu | pages | words |
|---|---|---|---|---:|
| `shina` | Gilgit, Chilás, Dilail, &c. | Shina, dialect Gilgit, Chilas, Darel | 18–28 | 337 |
| `hunza-nager` | Hunza and Nagar | Burushaski, dialect Hunza and Nager | 18–28 | 324 |
| `yasin` | Yassin | Burushaski, dialect Yasin | 18–28 | 287 |
| `khowar` | Chitrál | Khowar | 18–28 | 274 |
| `wakhi` | Wakhán | Wakhi | 29–30 | 89 |
| `shughni` | Shignán and Roshnán | Shughni, dialect Shughnan and Roshan | 29–30 | 89 |

`words.tsv` has a line for each word. `links.tsv` has one for each word with an origin outside its own list, except for
the two Burushaski lists: their links stand with those of all Burushaski sources in `../burushaski_links_2026/`. Correct
a reading or an origin there and run

    python3 data/other/forms/raw_data/hayward_1871/import_source.py --install
    python3 data/other/forms/raw_data/hayward_1871/build_links.py --install
    python3 data/other/forms/raw_data/burushaski_links_2026/build_links.py --install

The first writes the CSV, `hayward-dardistan-audit.jsonl`, `hayward-dardistan-manifest.json` with the checksums and
`hayward-dardistan-sample.json` with 20 rows drawn at random, the others the file of links in
`data/other/forms/etymologies/`. None needs the network or the scan.

## Rows

- The table goes by 450 English headwords. A word that stands under several is one row, and its `Printed` column names
  them all. Two words that are written alike are two rows, `gol:1` ‘throat’ and `gol:2` ‘valley’.
- The commas and apostrophes of the print (“Po, ye”, “’Achi”) are left out, and so are the capitals; `Printed` keeps
  them. A second spelling in brackets is in the note.
- Under a verb the table often has another form of it, such as “I sent” or “he died”. Where the newer dictionaries show
  which, the note says so.
- Compounds lead to their parts where the list has them (Khowar *zhesh-poonj* ‘fifteen’). The book does not say what a word is
  made of, so these links name Claude as their source.

## Reading and spelling

The 13 pages were typed from the images and read against them a second time at larger size. 37 words that the print has
with a wrong letter, mostly *u* for *n*, are corrected, and the note has the print: Shina *kón* ‘ear’ for “Kóu”. Four
others that are probably misprints stand as printed, with a note.

Hayward does not explain the spelling. Compared with newer lists of the same words it is this; the column `Original`
keeps the print.

| Print | Jambu | |
|---|---|---|
| á é í ó ú | ā ē ī ō ū | 59 of the 68 accents in the Persian and Arabic loans stand on a long vowel (*kitáb* ‘book’) |
| ee, oo; aou, áou | ī, ū; au, āu | |
| ch or tch, chh, sh, zh | c, cʰ, ś, ź | |
| ts or tz | ʦ | |
| jh | j in Burushaski, ź in the others | *jha* ‘I’; Khowar *jhen* ‘bed’ |
| kh | kʰ in Burushaski and Shina, x in the others and in Persian loans | |
| gh | ɣ, but gʰ in Shina *ghí* ‘butter’ | |
| th, dh | tʰ, dʰ, but θ and ð in Wakhi *hath* ‘eight’ and Shughni *kúdh* ‘dog’ | |
| ng | ŋ; before a vowel ŋg, apart from Burushaski | |
| u before a vowel at the beginning | v | Wakhi *uez* ‘I’ |

Retroflex consonants are not told apart from dental ones, and only some of the aspirates are marked. The three profiles
are `hayward-burushaski`, `hayward-shina` and `hayward-khowar` (also for Wakhi and Shughni) in `conversion/`.

## What to know about the lists

- **The two Burushaski columns are mixed.** 142 of the 308 lines with a word in both have the same one, letter for
  letter, and some of these are words of one dialect only. *Anamús* ‘knee’, *gúyek* ‘name’, *destul* ‘awake’ and
  *kárkamosh* ‘fowl’ have the form of Yasin and stand under Hunza and Nagar too; *usko* ‘three’, *úyam* ‘sweet’ and
  *chinh* ‘bird’ have that of Hunza and Nager and stand under Yasin too. So a word here says little about a dialect
  unless another source has it.
- Three words in the column of Yasin are Khowar: “’Ispa hasar” ‘our’, which is a row of the Khowar list, and probably
  *hasa* ‘his’ and *het* ‘they’.
- Burushaski names of body parts and relatives have a possessive prefix (*anamús* ‘my knee’, *gúyek* ‘your name’).
- In the Wakhi and Shughni lists *l*, *r* or *t* can stand for *ð* (Wakhi *las* ‘ten’, *wúlk* ‘today’). Some Shughni
  words seem to stand in a wrong line: *haray* ‘two’ is the word for ‘three’ in other lists, *úz* ‘thou’ that for ‘I’,
  and *yet* ‘I’ is also given for ‘to come’.

## Origins

| | Turner | old Iranian form | loan | same word in a newer dictionary | formed from a word elsewhere | another word of the list | none |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shina | 215 | | 38 | 53 | 6 | 15 | 10 |
| Hunza and Nager | | | 18 | 260 | 17 | 13 | 16 |
| Yasin | | | 13 | 245 | 19 | 2 | 8 |
| Khowar | 130 | | 43 | 54 | 16 | 15 | 16 |
| Wakhi | | 40 | 20 | 14 | 2 | | 13 |
| Shughni | | 23 | 32 | 9 | 2 | | 23 |
| **together** | 345 | 63 | 164 | 635 | 62 | 45 | 86 |

The book gives no origins. Claude Opus 5.6 worked them out, and every link names it after the work that it rests on. A
program listed for each word the words of newer dictionaries that are near it in form and meaning; Claude chose among
them and read each link once more beside its entry.

- **Burushaski** words lead to the same word in Berger's dictionary, or in Lorimer's, Yoshioka's or Biddulph's where
  Berger lacks it. A word from Yasin leads to the Yasin form that Berger cites, where there is one.
- **Shina** and **Khowar** words lead to the entry of Turner's that the newer form of the word has. One that a newer
  dictionary has without an origin leads to that word (`variant`).
- **Wakhi** and **Shughni** are Iranian. Their words lead to the Proto-Indo-Iranian entries, or to the Proto-Iranian
  forms of Cheung (2007) and of Rastorgueva and Ėdel'man (2000–).
- **Loans**, 131 of them Persian or, through it, Arabic, lead to the word in Steingass's dictionary (1892).
- A link is `uncertain` (62 words) where a sound, an ending or the meaning is not explained, or where a neighbour can
  have the word from the other side, and `Note` says what.
