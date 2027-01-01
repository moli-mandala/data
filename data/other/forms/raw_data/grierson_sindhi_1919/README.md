# Linguistic Survey of India VIII.1: Sindhi, Lasi, Lari, Kachchhi and Khetrani

George Abraham Grierson, *Linguistic Survey of India*, vol. VIII, part I, *Sindhī and Lahndā* (Calcutta, 1919). The book is in the public domain. Scan: <https://archive.org/details/in.ernet.dli.2015.227024>. All words were typed from the page images; the text layer of the scan was only used to look for gaps.

| File | What it is | Pages |
|---|---|---|
| `list.tsv` | the Survey's 241 words and sentences in standard Sindhi (Vicholi of Hyderabad), Lasi, Lari and Kachchhi | 214–231 |
| `additions.tsv` | the words of the standard, Lari and Kachchhi columns that Jambu lacked | 214–231 |
| `sentence-words.tsv` | words taken out of the sentences 220–241, and the postpositions | 214–231 |
| `vocabulary.tsv` | 174 Lari words from Shirt's dictionary and 24 Lasi words | 173–177, 162–163 |
| `khetrani.tsv` | M. Longworth Dames's Khetrani vocabulary, 465 entries | 373–379 |

## The list and the volume of 1928

The Survey's volume I, part 2 (1928) prints the standard, Lari and Kachchhi columns again for 168 of the 241 prompts, and Jambu has these from there (`grierson-lsi1928`). `additions.tsv` therefore names only what is new: forms for the other prompts, second forms, and the words where the 1928 volume has another spelling. In these cases the later volume mostly misprints the earlier one, and the note gives its form. The Lasi column is not in the 1928 volume and is installed for all prompts.

Not installed, with the reason in `grierson-sindhi-audit.jsonl`: prompts that repeat another one (“mine” after “of me”), the cases of “daughter” and “good man”, which end like those of “father”, comparisons, compound tenses and whole sentences.

The Lasi list came to Grierson in Perso-Arabic letters with few vowel signs, so some of its vowels are uncertain (p. 214, note). The Lari list did not always write the short final vowels.

## Khetrani

Several words of one entry are rows of their own, because the book lists synonyms and different spellings in the same way. Seven spellings that clearly belong to another word of the same entry are linked as its variants. The numerals between two and fifty are missing in the book, which says that they are those of Lahnda. The sentences and the song on pp. 379–380 are not installed.

## Spelling

Grierson writes the implosives of Sindhi as `bb jj ḍḍ gg` (pp. 22–23). The profile `grierson-sindhi-1919` turns them into ɓ ʄ ᶑ ɠ in Sindhi and Lasi. In Khetrani and Kachchhi these are ordinary double consonants, and the profile `grierson-lsi` keeps them. The very short final vowels stay raised. The printed form is in `Original`.

`links.csv` holds the origins: the entry of Turner's *Comparative Dictionary* for an inherited word, the lender for a loan.

```sh
make ingest SOURCE=20261231-grierson-sindhi
```
