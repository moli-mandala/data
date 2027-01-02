# Biddulph's Burushaski of Nager (1880)

John Biddulph, *Tribes of the Hindoo Koosh* (Calcutta: Office of the Superintendent of Government Printing, 1880),
Appendix A, “Boorishki (Nager dialect)”, pp. iii–xxxix. The [scan](https://archive.org/details/dli.pahar.0973) is of the
photomechanical reprint of Graz 1971. The book is in the public domain. Biddulph was at Gilgit from 1877 to 1881,
and the list is one of the oldest of Burushaski.

748 words are in Jambu:

- 669 from the vocabulary, pp. xxv–xxxviii;
- 79 that only the grammar has, pp. iii–xxiv, and the numerals on p. xxxix.

`words.tsv` has a line for each word. Correct a reading there and run

    python3 data/other/forms/raw_data/biddulph_nager_1880/import_source.py --install

The script writes the CSV, `biddulph-nager-audit.jsonl`, `biddulph-nager-manifest.json` with the checksums and
`biddulph-nager-sample.json` with 20 rows drawn at random. It needs neither the network nor the scan.

## Rows

- A word that stands under several English headwords is one row, and its `Printed` column names them all.
- Nouns have Biddulph's gender, `m` or `f`, and the plural is in the note. The genders are the noun classes of Burushaski:
  animals, fruits and things made of wood are masculine, and most metals, cloth, trees, grain and liquids feminine
  (p. iii). They agree with Berger's classes in 73 of the 78 words for which both give one.
- Nouns and verbs that cannot stand without a prefix are in the form for ‘he, his’ or ‘him’, as he lists them. Where the grammar
  has the other persons, they are in the note (pp. vi, vii, xvi, xvii, xix).
- Phrases and verbs made with *etuss* ‘to do’ or *manâss* ‘to become’ lead to their parts, if the list has them.

Left out are names, the sentences on pp. xxii–xxiv and inflected forms of words that the list has.

## Reading and spelling

The pages were typed from the images and the vocabulary was read against them a second time. Two misprints are put right from
the grammar: *amé* ‘bow’ is *jamé* (p. iii), and *erootus* ‘to cause to sit’ has the ending *-uss* (p. xix).

Biddulph writes “according to simple English pronunciation, eked out with signs”. `conversion/biddulph-nager.txt` turns
that into Jambu's spelling, and the column `Original` keeps the print:

| Biddulph | Jambu | his explanation |
|---|---|---|
| a, á, ah | a | “have”, short *a* in “America” |
| u | a | “gun” |
| â | ā | “dark” |
| ù | u | “full” |
| oo | ū | |
| i; î, ee | i; ī | “kill”; “feet” |
| e, é, eh, è; ê | e; ē | “shell”, French “était”, “where”; “way” |
| o, ò, oh; ô, ō | o; ō | French “votre”, “knot”; “hole”, “for” |
| ai, ow | ai, au | “my” |
| th, ph | tʰ, pʰ | “Trentham”, “up-hold” |
| gh, kh | ɣ, x | “much less gutturally than in Persian” |
| j̣ | ź | French “jamais” |
| ṇ | nasal vowel | French “non, long” |

*ng* is *ŋ*, *ch* *c*, *sh* *ś*, *ts* *ʦ* and *w* *v*; doubled consonants are single. The spelling does not tell retroflex
consonants from others, marks only some of the aspirates, and has *kh* mostly where Berger has *qh*. Some words
have an *n* with a bar below for the one with a dot; both are typed *ṇ*.

## Origins

| | words |
|---|---:|
| the same word as one of Berger's | 634 |
| formed from one or more of Berger's | 27 |
| formed from, or a variant of, another word of the list | 58 |
| from Shina, Urdu or Persian | 23 |
| without a link | 6 |

The links to Berger's dictionary and the loans are in `../burushaski_links_2026/words.tsv` and `loans.tsv`, and the
relations within the list under `Kind` and `Of` in `words.tsv`. 29 links to Berger's words are uncertain and say why.

Biddulph's own Shina list (pp. xlix–lxiii) shares several words with this one that Berger lacks (*muchâr* ‘proud’). They lead
there where no other Shina source has the word. Those links are uncertain, because either
language may have the word from the other. Eight words come from Urdu (*shimâl* ‘north’). The six without a link are *ghol*
‘air’, *ilut* ‘alongside’, *nâ* ‘and’, *praiyish* ‘clean’, *jool* ‘gentle’ and *dowom* ‘stern’.

The nine other vocabularies of the book, of Shina, Chilisso, Torwali, Kalami, Gowro, Gawar-Bati, Khowar, Kati and Yidgha,
are in [`../biddulph_hindukush_1880/`](../biddulph_hindukush_1880/README.md).
