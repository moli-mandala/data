# Ramamurti 1938, Sora-English Dictionary

G. V. Ramamurti, *Sora-English Dictionary*, Madras: Superintendent, Government Press, 1938, xxxi and 318 pages. The scan is <https://archive.org/details/in.ernet.dli.2015.98075> (page *p* of the book is page *p* + 43 of the PDF). Ramamurti died in 1940, so the book is in the public domain in India and wherever copyright ends 70 years after an author's death. In the United States it may be protected until the end of 2033.

Ramamurti learnt Sora, or Savara, in the Parlakimedi Agency, the hills between the Oriya and the Telugu country, and worked on the language for some forty years. His dictionary is the largest one of it. Rau 2019 cites it as `RSED`, and Jambu had the 110 Sora words that he takes from it.

The book also compares words of Gutob, Gorum and Remo, which it calls Gadaba, Pareng and Remo. The author's son G. V. Sitapati had collected them at Jeypore, so they are first-hand records of these three languages too.

## How it was read

The text layer of the scan is of no use for Sora words. Claude read the page images and wrote the dictionary down, entry by entry, with the letters, labels and remarks of the book. `records.csv` is the result: 8,904 entries, and 1,129 words that stand inside another entry (`003-10.1` inside `003-10`). ` | ` separates variants.

Barred *ɟ* and plain *j* look almost alike in the print and tell words apart: *ja:ŋ-ən* is ‘mother’ and *ɟa:ŋ-ən* ‘bone’. So a small program learnt the letters from one half of Claude's copy and read the images of the other half, and the other way round. Every letter that it read in another way was looked at again in the image, and so were all parts of words that the copy spelt in both ways. About 520 letters were corrected, most of them *j* and *ɟ*. In 20 rows drawn at random after that, nothing was wrong (`ramamurti-sora-sample-review.csv`).

The other tables hold what was decided by hand:

| Table | Lines | What it has |
|---|---:|---|
| `readings.csv` | 160 | meanings that a rule would cut in the wrong place |
| `remarks.csv` | 83 | remarks that a rule would take for something else |
| `links.csv` | 566 | the entry that a reference such as “*see* ba:r” means, where several are spelt alike or none is |
| `parts.csv` | 2,436 | the words of which a compound or a derived word is made, where the book does not say it |
| `plants.csv` | 268 | the plant names of appendix III with their Latin names |
| `neighbours.csv` | 385 | the Gutob, Gorum and Remo words of the entries, and of a table in the preface (pp. xviii–xxxi) |

`records.csv` also names 62 misprints, in the column *Misprint* as the book has them: *flatter* for *flutter*.

## What is installed

12,809 rows: 12,378 of Sora, 162 of Gutob, 136 of Remo and 133 of Gorum.

- **Variants.** 3,161 rows are other forms of another row. Where the book calls an entry the short form of another one, the full word is the main one: *'kina:-n* ‘tiger’, and not *kid-ən*.
- **Compounds and derived words.** 4,118 rows name the words that they are made of: *ər-uma:-daŋ* ‘a pot for bath-water’ has *uma:-* ‘to bathe’ and *daŋ-ən* ‘pot’. For some 1,700 of them this follows from what the book says. Claude read the others. Where only one part is known, only that one is named, as *ne:b-ən* ‘tree’ for the tree called *dippa:di:-ne:b-ən*. Affixes are not counted as parts. These rows have no origin of their own.
- **Meanings of “see …”.** About 400 entries give no meaning and only name another entry. They have its meaning.
- **Comparisons** with other languages stand in the column *Etymology*, under the names that the languages have today: Gutob for Gadaba, Gorum for Pareng, Korku for Kurku, Kui for Khond.
- **Word classes** are tags. “Impersonal” is the book's own term.
- **Plants.** The Latin names of appendix III are added to the entries that say only “a kind of tree”. The other 176 names of the appendix are rows of their own.

Left out are 238 entries without a meaning, the articles on single letters, most example sentences, and appendices I and II, which are names of persons and villages. Of the table in the preface, what the entries have already is not repeated, and endings without a language are left out, as is *oggoi* ‘to kill’, which the table gives to Pareng but which must be Gutob.

## Spelling

`conversion/ramamurti-sora.txt` turns the letters into Jambu's.

- *ə* is the weak vowel; *ʊ* and *ɪ* are short and open and become *u* and *i*; *ü* is an unrounded *u*, here *ɨ*. `:` marks a long vowel and `·` a half-long one.
- *d* is alveolar. It stands for *ḍ*, *ṛ* and sometimes *ṇ* of Indo-Aryan words: *'kadu:-* ‘blind’ (*kāṇa*), *kərada:-'mar-ən* ‘accountant’ (*karaṇam*).
- A ring below a letter marks a checked sound, here `'`. In *r̥* it is the flap *ṛ*, and *d̥* is a flap too in the words for ‘dog’ and ‘basket’ (p. 67). `ˀ` is the glottal check, before or after the vowel.
- *ɟ* is *j* as in *join*, and the book's *j* is *y*.
- *'* stands before a stressed syllable. At the end of a syllable it marks a checked sound.
- *-ən* or *-n* is the ending of nouns. A hyphen at the end marks a verb root or the form that is used in compounds.

In a few places Claude set a letter against the print, because other places of the book show it: among them *ɟə'loɟ-* (p. 115), *ɟakaŋ* (p. 119), *'aɲɟa:-'mar* (p. 38), *'sənabɟa:-* (p. 229), *'barrij-* (p. 54) and plurals in *-ɟi*. Where the book itself varies, both forms stay, such as *anəb-biɟo* and *an-ab-'bijo*, or *ar-ra'peɟ* and *ab-ra'pej*.

## Munda etyma

792 words stand under a Munda etymon, 34 of them as uncertain.

- 109 are the very words that Rau 2019 cites. They take the place of the excerpts that Jambu had, and the old addresses lead to them. One of his citations stays separate: he has *bəru:* under both ‘hill’ and ‘forest’. Six words that he puts in parentheses are uncertain.
- For the others a set of Stampe, Pinnow, Munda 1968, Rau or `data/reconstructions/` has the same word of Sora or of a sister language. The note names that word. A program proposed some 2,200 words, and Claude read each of them. 145 of the words stand under a form that `data/reconstructions/` has for Sora and Gorum, or for Gutob and Remo, alone.

## Loans

614 words are linked as borrowed, 88 of them as uncertain, in `../../etymologies/20270101-ramamurti-sora.csv`. The book marks 391 rows as loans or gives the source word. The other links are Jambu's own, and the note of each says so.

| Words | The link leads to |
|---:|---|
| 353 | 270 entries of Turner's *Comparative Dictionary of the Indo-Aryan Languages* |
| 133 | 123 Telugu words, most of them from Gwynn's dictionary |
| 53 | 41 words of Praharaj's Odia dictionary that Turner does not have |
| 32 | 31 source words that Jambu did not have, in `../../../params/20270101-ramamurti-loan-donors.csv`, with the page in Platts's Urdu dictionary (9) or, for English words, in this book (22) |
| 43 | source words that other lists had brought in already, most of them Persian, Arabic or English |

- Oriya loans lead to the old word in Turner, and not to the Oriya word itself. Telugu loans lead to the Telugu word, also where that is a Sanskrit loan in its turn.
- In a compound such as *gudia:-mar* ‘confectioner’, with *mar* ‘man’, the origin is that of the first part, and the note says so.
- Without a link are words for relatives that may as well be native, sound imitations, names from the Bible, and some words that look borrowed but whose source was not found.

Every origin that Claude worked out names the version, `claude-opus-5-6`, as its source, after the work that it rests on.

## Rebuild

```sh
make ingest SOURCE=20270101-ramamurti-sora
```

The importer reads only the seven tables beside it. `ramamurti-sora-audit.jsonl` says for every entry what became of it.
