# Lorimer's Burushaski of Yasin (2027-01-01)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addendum for dictionaries. Details are in the
[package README](../data/other/forms/raw_data/lorimer_yasin_1962/README.md); this is the review.

| | |
|---|---|
| Source | D. L. R. Lorimer, *Werchikwar–English Vocabulary (With a few Werchikwar Texts)*, Oslo 1962, pp. 1–272 |
| Copy | [archive.org](https://archive.org/details/werchikwar-english-vocubalry), 204 images without text; SHA-256 in `lorimer-yasin-manifest.json` |
| Licence | copyright of The Institute for Comparative Research in Human Culture, Oslo. Only facts about the words are in, with meanings in a wording of our own |
| Citation key | `lorimer1962`; entry keys are `lorimer1962:` and the printed form |
| Installed | `20270101-lorimer-yasin.csv` (3,665 rows), `append_order` 205 |
| Origins | `raw_data/burushaski_links_2026/`, with the other Burushaski sources: 2,179 words that lead to another Burushaski word, nearly all of them Berger's, and 580 loans with their foreign words. 90 more words belong to another word of the list |
| Profile | `conversion/lorimer-yasin.txt`, new |
| Tests | `tests/test_lorimer_1962.py` |

## Decisions to review

- **Keys.** An entry key is the printed form and not a number, because the book has no numbers. It stays as it is when a reading is
  corrected, which the README says too.
- **Further forms.** A second form beside a headword (*ʌlta·* and *ʌḻta·*, or a second vowel) is a `variant` row of its own, so that a
  search finds it. 441 rows are of that kind.
- **Classes of nouns.** They are the book's own. A class that Lorimer doubts has no tag and a note.
- **Words of S.Y.** They are in, with a note, though some may be from the dialect of Hunza. A word that the book gives only for Hunza is not in.
- **Loans from Khowar.** Yasin lies next to Chitral, and Lorimer compares 467 words with Khowar. A loan is accepted where the Khowar word
  is Persian, Arabic or Indo-Aryan, or where Kalasha or another neighbour has it too. Otherwise the link is `uncertain` (159 words), because Khowar can have
  the word from Burushaski. Lorimer's “Cp. Kho.” does not say which.
- **Persian words** that Jambu lacks are records of their own in `data/other/params/20270101-burushaski-loan-donors.csv`, with
  the page of Steingass's dictionary (1892). They should lead to its rows once that dictionary is in.

## Languages and dialects

One new dialect, `dialect:Bur:lorimer1962-yasin:Yasin`. No new language.

## Quality

- Every entry was read twice against the images, the second time in enlarged pictures and against the English index of the book (pp. 343–391). 410 entries changed
  then, and 66 words were added that the first reading had missed. 54 words that were typed last were read at normal size only.
- The 20 rows drawn at random (`lorimer-yasin-sample.json`) were compared with their pages once more. Forms, classes, plurals and meanings were all
  right; in one remark on origin the sign for length stood after the wrong vowel and is corrected (*ata·liq*).
- No letter is without a rule in the profile, and no form has one that shows as “�”.
