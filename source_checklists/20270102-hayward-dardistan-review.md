# Hayward's word table of 1871 (2027-01-02)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addendum for dictionaries. Details are in the
[package README](../data/other/forms/raw_data/hayward_1871/README.md); this is the review.

| | |
|---|---|
| Source | George W. Hayward, “Letters … on his Explorations in Gilgit and Yassin”, *Journal of the Royal Geographical Society* 41 (1871): 1–46; the table of vocabularies on pp. 18–30 |
| Copy | [archive.org](https://archive.org/details/dli.pahar.0699) |
| Licence | public domain by age; Hayward died in 1870 |
| Citation key | `hayward1871`; entry keys begin with `hayward1871:shina:`, `hayward1871:yasin:` and so on |
| Installed | `20270102-hayward-dardistan.csv` (1,400 rows), `append_order` 224 |
| Origins | 1,320 words have an origin or belong to another word, 80 stay open. Burushaski: `raw_data/burushaski_links_2026/`; the others: `raw_data/hayward_1871/links.tsv` |
| Profiles | `conversion/hayward-burushaski.txt`, `hayward-shina.txt` and `hayward-khowar.txt`, new |
| Tests | `tests/test_hayward_1871.py` |

## Decisions to review

- **Names.** “Gilgit, Chilás, Dilail, &c.” is Shina; Dilail is the valley of Darel, which the letters name beside Tangir,
  between Gilgit and Swat. “Chitrál” is Khowar, “Hunza and Nagar” and “Yassin” are Burushaski. “Shignán and Roshnán” has one column for
  two languages and goes to Shughni, with both names in the dialect.
- **Accents are length.** In the Persian and Arabic loans 59 of 68 accents stand on a long vowel, so *á* is *ā* in Jambu's
  spelling. In words that only this table has, an accent can also be a stress.
- **One word or two.** The table goes by English headwords. A form under several is one row with all its meanings when they
  can belong to one word, and two rows when they cannot.
- **Misprints.** A letter is corrected only where another list of the language, or another line of the table, shows the right
  one. The note has the print.
- **Columns that are mixed up.** Words stay in the column where they are printed, also where the Hunza and Nager column has a Yasin
  form. “’Ispa hasar” ‘our’ alone has moved, from Yasin to Khowar.
- **Links of the Burushaski words.** They are `variant`, `derived` or `component` links to Berger's dictionary, as for the other
  Burushaski sources, and never lead to an entry of Turner's.
- **Loans between neighbours.** A link to a Shina, Khowar or Burushaski word is `uncertain` unless that word has an origin of its
  own or a third language has it too.
- **Persian and Arabic.** These loans lead to Steingass's dictionary, which is in Jambu since data PR 147. No new records of
  source words were needed.

## Languages and dialects

Four new dialects: `hayward1871-gilgit` (Shina), `hayward1871-hunza-nager` and `hayward1871-yasin` (Burushaski) and
`hayward1871-shughnan-roshan` (Shughni). No new language.

## Quality

The pages were typed from the images and read against them a second time at larger size. The 20 rows drawn at random
(`hayward-dardistan-sample.json`) were compared with their pages once more, and nothing was wrong. All links were read once more
beside Turner's article, Berger's entry or the word that they lead to.
