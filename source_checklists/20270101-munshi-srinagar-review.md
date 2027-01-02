# Munshi's Burushaski of Srinagar (2027-01-01)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addendum for dictionaries. Details are in the
[package README](../data/other/forms/raw_data/munshi_srinagar_2019/README.md); this is the review.

| | |
|---|---|
| Sources | Sadaf Munshi, *Srinagar Burushaski: A Descriptive and Comparative Account with Analyzed Texts* (Leiden: Brill, 2019), and *Jammu and Kashmir Burushaski: Language, Language Contact, and Change* (dissertation, University of Texas at Austin, 2006) |
| Copies | archive.org, [2019](https://archive.org/details/srinagar-burushaski-a-descriptive-and-comparative-account-by-sadaf-munshi) and [2006](https://archive.org/details/jammu-and-kashmir-burushaski-language-language-contact-and-change-by-munshi-sadaf), SHA-256 in `munshi-srinagar-manifest.json` |
| Licence | all rights reserved by Brill and by the author; only facts about the words are taken, with meanings in our own wording and without sentences or texts |
| Citation keys | `munshi2019burushaski` (794 rows), `munshi2006burushaski` (75) |
| Installed | `20270101-munshi-srinagar.csv` (869 rows), `append_order` 211 |
| Origins | `raw_data/burushaski_links_2026/`, with the other Burushaski sources: 593 words of Berger's, 4 of Lorimer's, 125 loans |
| Profile | `conversion/munshi-srinagar.txt`, new |
| Tests | `tests/test_munshi_srinagar_2019.py` |

## Decisions to review

- **A word list made from a grammar.** Neither work has one. The words were taken from the examples, tables, running
  text and glossed texts. Inflected forms are not rows of their own; where the book shows only an inflected form, the row has its
  stem, with a hyphen, as in the book's own tables (*-yeec-* ‘to see’).
- **Only Srinagar.** Chapter 7 sets the dialects side by side. Words that it gives only for Hunza, Nager or Yasin are left out.
- **Two works in one list.** The dissertation uses other letters. Its 75 words stand in the spelling of the book, with the printed
  one in the column `Printed`.
- **Contradictions in the book.** Four words have two meanings that exclude each other, such as *doɹ̣* ‘right’ and, on p. 30,
  ‘left’. The meaning that most places have stands, and a note names the other.
- **Loans.** A loan that Berger has too leads to Berger's word and through it to the foreign one. The 125 others lead to it
  directly, 81 of them to the Urdu word in Platts's dictionary; 3 from Shina and 3 from Urdu are `uncertain`, each with its reason.

## Languages and dialects

All words are Burushaski with the new dialect tag `munshi2019-srinagar`, placed at Hari Parbat Fort in Srinagar, where the community
lives. No new language.

## Quality

A script found every word with its meaning on each page that the table cites; the words and meanings were chosen and read through by
eye. The 20 rows drawn at random (`munshi-srinagar-sample.json`) were compared with their pages once more, and nothing was wrong.
