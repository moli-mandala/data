# Sadaf Munshi's Burushaski of Srinagar (2019, 2006)

- *Srinagar Burushaski: A Descriptive and Comparative Account with Analyzed Texts* (Leiden: Brill, 2019,
  [doi](https://doi.org/10.1163/9789004387898), [copy](https://archive.org/details/srinagar-burushaski-a-descriptive-and-comparative-account-by-sadaf-munshi)).
- *Jammu and Kashmir Burushaski: Language, Language Contact, and Change* (dissertation, University of Texas at Austin,
  2006, [copy](https://archive.org/details/jammu-and-kashmir-burushaski-language-language-contact-and-change-by-munshi-sadaf)).

Some three hundred people at Hari Parbat Fort in Srinagar speak this dialect. Their forebears came from Nager in 1891–92, so
it stands near Berger's Nager words and has had Kashmiri and Urdu beside it for more than a century.
Jambu had nothing of it. Neither work has a word list: the words stand in the examples, tables and texts of a grammar.

`words.tsv` has a line for each word. Correct a reading there and run

    python3 data/other/forms/raw_data/munshi_srinagar_2019/import_source.py --install

The script writes the CSV, `munshi-srinagar-audit.jsonl` with every line, `munshi-srinagar-manifest.json` with the
checksums and `munshi-srinagar-sample.json` with 20 rows drawn at random. It needs neither the network nor the PDFs.

**Rights.** Brill and the author reserve all rights. Neither the PDFs nor their text is here. The table holds facts about the words:
form, plural, word class, the meaning in a short wording of our own, and remarks on origin. Sentences and texts are
left out.

## What is in

869 words, 794 from the book and 75 that only the dissertation has, mostly loans from its chapter 7.

| Kind | Lines | Example |
|---|---:|---|
| `word` | 758 | *chil* ‘water’ |
| `derived` | 63 | *ṭuṭaŋkuṣ* ‘darkness’ from *ṭuṭaŋ* ‘dark’ |
| `compound` | 27 | *tam delas* ‘to swim’ from *tam* and *-del-* ‘to hit’ |
| `variant` | 21 | *haari* beside *hari* ‘sparrow’ |

The kinds are ours. A word is cited with one or two of the pages that have it with its meaning, by preference from
outside chapter 7, which compares the dialects.

Left out are

- words that the book gives only for Hunza, Nager or Yasin, and its Urdu and Kashmiri examples,
- names of people and places, and the names of weekdays in the dissertation (p. 253), which stand there for Burushaski in general,
- nine words whose form or meaning the book leaves unclear: *kuc* ‘old’ (p. 58), *delu* (p. 187), *yeč-* (p. 242),
  *yool* (p. 256), *ḍak* (p. 259), *xaamaxaa* (p. 274), *phut* ‘turn’ (p. 275), *taxpaiŋ* (p. 284) and *ḍiḍkhaḍ* (p. 294).

## Reading and spelling

Both PDFs carry a clean text. In the texts and examples the meaning of a word stands below it, so a script paired the two by their
place on the line; all pairs, and the words in the running text and tables, were then read and chosen by eye.
At the end a script looked up every word with its meaning on each page that the table cites.

The book is not always at one with itself. The table follows the meaning that most places have, and `Note` names the other
(*khuulto* has both in its meaning):

- *sabuur* is ‘yesterday’ on pp. 57, 85, 125 and 138 and ‘tomorrow’ on pp. 33, 35 and 46,
- *doɹ̣* ‘right’ and *ɣaɹ̣* ‘left’ change places on pp. 30 and 32,
- *khuulto* is ‘today’ on p. 23 and ‘now’ on pp. 258, 281, 285 and 286,
- *ya* is glossed ‘beer’ on p. 31, for ‘bear’.

The spelling is Munshi's own, and `conversion/munshi-srinagar.txt` turns it into Jambu's: *č* becomes *c*, *c* ʦ, *c̣* ʦ̣,
*ǰ* *j*, *š* *ś*, *ɹ̣* *ỵ*, and double vowels long ones. *ẓ* stays; it is the sound that Berger writes *j̣*. *ɨ* occurs in
words from Kashmiri. The dissertation writes otherwise (*a:*, *ć*, *ś*, *t̪*, *ċ*, *γ*); its words stand here in the spelling of the
book, with the printed one in `Printed`. Stress is not marked in either.

## Origins

751 of the 869 words have a link:

- 592 lead to the same word in Berger's dictionary, by preference to the Nager form
  ([`../burushaski_links_2026/words.tsv`](../burushaski_links_2026/README.md)); 14 of them are uncertain, such as
  *ṣaqal* ‘bee’, which is ‘wasp’ there. Loans that Berger has too lead to Berger's word and through it to the source.
- 4 lead to a word of Lorimer's Yasin vocabulary (1962) that Berger lacks.
- 111 lead to another word of this table, as `Kind` and `Of` say.
- 44 are loans that Berger lacks (`../burushaski_links_2026/loans.tsv`): 20 from English, 19 from Kashmiri, such as
  *bat* ‘cooked rice’ from *bata* and *tele* ‘then’ from *teli*, and 5 from Shina.

81 more are loans from Urdu, such as *kitaap* ‘book’, and wait until Platts's dictionary is in Jambu. 37 words have
no origin yet.

What Munshi says about the origin of a word stands in its `Etymology` field.
