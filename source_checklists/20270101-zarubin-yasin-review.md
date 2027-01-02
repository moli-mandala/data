# Zarubin's Burushaski of Yasin (2027-01-01)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addendum for dictionaries. Details are in the
[package README](../data/other/forms/raw_data/zarubin_yasin_1927/README.md); this is the review.

| | |
|---|---|
| Source | I. I. Zarubin, “Вершикское наречие канджутского языка”, *Записки Коллегии Востоковедов* II, 2 (Leningrad 1927), pp. 275–364; the vocabulary is on pp. 327–341 |
| Copy | [PDF of the Institute of Oriental Manuscripts](https://www.orientalstudies.ru/rus/images/pdf/journals/zkv_2_1927_23_zarubin.pdf), 91 pages with a text layer that loses the letters; SHA-256 in `zarubin-yasin-manifest.json` |
| Licence | none stated; Zarubin died in 1964. Only facts about the words are in, with the meanings in our own English |
| Citation key | `zarubin1927`; entry keys are `zarubin1927:` and the printed form without its accent |
| Installed | `20270101-zarubin-yasin.csv` (645 rows), `append_order` 216 |
| Origins | `raw_data/burushaski_links_2026/`, with the other Burushaski sources: 559 words that lead to another Burushaski word and 24 loans with their foreign words. 27 more words belong to another word of the list, and 5 have no origin |
| Profile | `conversion/zarubin-yasin.txt`, new |
| Tests | `tests/test_zarubin_1927.py` |

## Decisions to review

- **Meanings.** They are translated from Russian. Where the Russian word is wider or narrower than the English one, the meaning says
  so in a few words.
- **Keys.** An entry key is the form without its accent. It stays as it is when a reading is corrected.
- **Words of the body and the family.** They stand as in the book, with the prefix of ‘my’ or ‘his’, and the note says which.
- **Aspirates and *ṣ*.** Zarubin does not mark them. The rows have what is printed and do not take them over from Berger.
- **Loans.** The book marks 87 words as loans, nearly always without the language. Where neither Berger nor Lorimer has the word, the foreign
  word is ours: 17 Persian words, with the page of Steingass's dictionary (1892), 6 Khowar and one Pashto. Five of these links are `uncertain`.
- **Lorimer's links.** Seven were corrected with this list beside them. *æya* ‘my own’ had been led to ‘my father’; *phʌŋ* ‘falsehood’,
  *pfəṭɛk* ‘headcloth’ and the particle *tsɛk* are words of Berger's, though the last two had passed for loans; *u·l-* ‘to be able’ and
  *awʊḻʊm* ‘ill’ are no longer uncertain; *wɛts bo·ṣ̌o* ‘last year's calf’ leads to *wec* too.

## Languages and dialects

One new dialect, `dialect:Bur:zarubin1927-yasin:Yasin`. No new language.

## Quality

- Every entry was read twice against the page images at 600 dpi, the second time enlarged and against the book's Russian index
  (pp. 342–349), which repeats the words without accents. Four compounds that only the index has were added.
- The 20 rows drawn at random (`zarubin-yasin-sample.json`) were compared with their pages once more: forms, plurals, forms of the verb and meanings
  were all right.
- No letter is without a rule in the profile, and no form has one that shows as “�”.
