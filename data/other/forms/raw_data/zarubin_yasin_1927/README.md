# Zarubin's Burushaski of Yasin (1927)

I. I. Zarubin, “Вершикское наречие канджутского языка. Очерк по диалектографии Гиндукуша” (The Vershik dialect of the
Kanjuti language: a sketch of the dialects of the Hindu Kush), *Записки Коллегии Востоковедов* II, 2 (Leningrad 1927),
pp. 275–364 ([PDF](https://www.orientalstudies.ru/rus/images/pdf/journals/zkv_2_1927_23_zarubin.pdf), Institute of Oriental
Manuscripts, St Petersburg). Vershik is the Burushaski of Yasin.

The words were written down in the autumn of 1915, twenty years before Lorimer's. The speaker, Said-Mursa, came from a village between
Yasin and the Darkot pass, and spoke Khowar and Shina as well. Zarubin met Said-Mursa for a week in Shergin, a
Wakhi village, and asked through a speaker of Wakhi who knew Khowar and Persian.

`words.tsv` has a line for each form. Correct a reading there and run

    python3 data/other/forms/raw_data/zarubin_yasin_1927/import_source.py --install

The script writes the CSV, `zarubin-yasin-audit.jsonl` with every line, `zarubin-yasin-manifest.json` with the checksums and
`zarubin-yasin-sample.json` with 20 rows drawn at random. It needs neither the network nor the PDF.

**Rights.** Zarubin died in 1964. Neither the PDF nor its text is here. The table holds facts about the words: form, plural, forms of
the verb, the meaning in our own English, and remarks on origin.

## Rows

645 rows: 615 words and 30 further forms that the book gives beside a headword.

| Kind | Lines | |
|---|---:|---|
| `word` | 588 | |
| `variant` | 30 | a further form of a headword |
| `compound` | 21 | two words of the list, such as *behḗ-nya* ‘she-bear’ |
| `derived` | 6 | formed from another word of the list |

- They come from the vocabulary, pp. 327–341. Four compounds stand only in the Russian index, pp. 342–349.
- Headwords that only refer to another (*yast*, see *ayást*) have no row.
- A word of the body or the family has a prefix: *ayást* is ‘my sister’. The note says which.
- The note has the plural, and beside a verb the first form of the present-future and of the past that the book gives.
- Words with an adjective's meaning are sometimes past forms of a verb: *ɣási* ‘rotten’ is ‘it rotted’.

Left out are the grammar (pp. 284–315), the two tales with their notes (pp. 315–326) and the parable of the prodigal son after Grierson
(pp. 350–364).

## Reading and spelling

The text layer of the PDF is useless for Zarubin's letters. The words were typed from the page images at 600 dpi and read a second
time, enlarged and against the book's index, which repeats every word.

`conversion/zarubin-yasin.txt` turns the letters into Jambu's, and the column `Original` keeps the print:

| Zarubin | Jambu | |
|---|---|---|
| ä | æ | between *a* and *e*, nearer to *e* (§ 5); Berger mostly has *e* |
| ə | ə | a short vowel of its own |
| c, č, č̣ | ʦ, c, ʦ̣ | |
| j, ǰ | ʣ, j | *j* only at the end, after *n* |
| š, ž, w, ł | ś, ź, v, ḷ | |
| ng | ŋg | *n* is velar before *g* (§ 9) |
| ḱ, g̀, ǹ | kʸ, gʸ, nʸ | palatal |
| š́, ž́ | ś, ź | palatal too; only `Original` has the difference. *ž́* stands between *z* and *ž*, and at first sounded to Zarubin like an affricate (§ 10) |
| ẹ | e | the book does not explain the dot, which stands in three words |

Two differences that Berger and Lorimer hear are not marked: *k*, *p*, *t* stand for the aspirates too, and *š* for
*ś* and *ṣ*. Zarubin calls the length of vowels uncertain (§ 7).

## Origins

| | words |
|---|---:|
| the same word as one of Berger's | 436 |
| the same word as one of Lorimer's or Sunny's that Berger lacks | 108 |
| formed from one or more of those | 15 |
| formed from other words of the list | 27 |
| borrowed: 17 from Persian, 6 from Khowar, 1 that Pashto has too | 24 |
| without an origin | 5 |

The links are in [`../burushaski_links_2026/`](../burushaski_links_2026/README.md). The five without an origin are *čiš* ‘wild,
hot-tempered’, *das* ‘cave’, *ɣōp* ‘mud’, *púštin* ‘sour’ and *wec* ‘calf after its first year’.

Zarubin's remarks on origin stand in the `Etymology` field of 157 rows. “Loan” (заимств.) names no language, except Turkic once, and the words of
the Pamir languages are only compared.

**What the list adds.** A second witness for Yasin showed seven links of Lorimer's words that were wrong, missing or too cautious, such as
*æya* ‘my own’, which had been led to ‘my father’. And *wec* stands alone only here: Lorimer has it in *wɛts
bo·ṣ̌o* ‘last year's calf’, and Zoller quotes *veċ* ‘cow half a year after calving’.
