# Srinivasa Varma's Vaagri Boli dictionary, read again (2027-01-02)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, for sources read from images and for
etymological sources. The source was in Jambu since 2022; this is the review of the new reading.

| | |
|---|---|
| Source | G. Srinivasa Varma, *Vaagri boli, an Indo-Aryan language* (Annamalai University, 1970); the dictionary is chapter 5, pp. 172–269 |
| Copy | [scan of the Tamil Digital Library](https://tamildigitallibrary.in/assets/docs/uploads/primary_files/book/TVA_BOK_0018267_Vaagri_Boli.pdf), 320 pages without usable text; PDF page = printed page + 14. SHA-256 `55eedeb61b65eb3bf3c418a496d01d8f2efbce29fe6a16dda1cc6a7f16c54676` |
| Licence | none stated. Only the words, their short meanings and the comparisons are in |
| Citation key | `srinivasa`; entry keys are `srinivasa:` and the printed number, with `:v2` for the second word of an entry |
| Installed | `20220913-vaagri.csv` (2,492 rows from 2,441 entries; 2,456 rows before) |
| Origins | `raw_data/vaagri_links.csv`: 1,575 entries, 169 of them `uncertain`; one more, *lo:kaḍɨ* 'jackal', is in Jambu's own set j283. Before, 155 words had one |
| Profile | `conversion/vaagri.txt`, new, after the sound chapter of the book (pp. 1–13) |
| Tests | `tests/test_vaagri.py` |

## Decisions to review

- **The old text.** It came from an OCR that read almost no dot below a letter and lost the sign of length at the end of
  543 headwords. The new reading replaces it. About 380 meanings are different too, because a comparison had run into
  them ("box (Ta potti DED 3600)") or because they belong to the entry before (*uḍɨ* 'fly' stood as "cause to fly"). The
  155 rows that were typed by hand are entries of the book too, so they are not kept beside it.
- ***J*.** It is printed in six words (*kañJi* 'gruel'). The sound chapter does not know it, so it is taken for another
  shape of *j*.
- ***ɨ*.** Many words end in it where the consonant would otherwise stand last (*dātɨ* 'tooth'). It stays as it is written.
- **Two words in one entry.** In 49 entries the second is another form of the first and has a link to it. Entries 836 and
  2116 give two different words.
- **Misprints.** They are set right, and the note of the word says what the book has. 14 entries have a wrong number in
  the print, and their key has the number that the order demands.
- **Printed origins.** A number of Turner's or of Burrow and Emeneau's was taken over where the sounds and the meaning
  agree with that article, and then the link cites the article alone. 70 of Turner's 444 numbers are missing or wrong.
  A corrected one names `claude-opus-5-6` too.
- **Loans.** The book compares Tamil, Telugu, Hindi or Marathi words without saying whether the word is a loan. A word is
  a loan here if its sounds are not those of the inherited words, or if only the other language has it. The link leads to
  the word of the lending language where Jambu has it, and to its Persian or Arabic source if both could have given it.
- **Entries without an origin.** 865 have none, among them 92 for which the book compares a word. They stay unlinked.

## Languages and dialects

No new language or dialect. `VB` is Vaagri Boli, the speech of the Narikkuravar.

## Quality

- All letters but the marks below and above were compared with those of the OCR of 2022. That showed one wrong reading,
  *agiliva:ḍi* 'front legs of a goat' (entry 152), which is corrected.
- 190 headwords drawn at random were set under their printed line, with length and dots: all were right.
- The words of the meanings were looked up in an English word list. What is not there is a name or a word of Indian
  English (*brinjal*, *pandal*).
- Every letter has a rule in the profile, and no form has one that shows as “�”.

## Gates left open

- The full build and the whole test suite on its tables follow with the next rebuild of the data. A small build with this
  source, Turner, the DEDR and the dictionaries that lend words has every link of the table.
- The browser database is made only on request.
