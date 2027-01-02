# Majhi 1995, Santali Odia Abhidhan

Lasa Majhi, *Santali Odia Abhidhan* ('Santali–Odia dictionary'), edited by Chaitanya Prasad Majhi. First edition:
Academy of Tribal Dialects and Culture, Bhubaneswar, 1995. Second edition: Special Development Council, Mayurbhanj,
for the Planning and Convergence Department, Government of Odisha, November 2018. It is the largest book of the series
whose other dictionaries are in [`odia_tribal_2018`](../odia_tribal_2018/README.md), and the only one that goes from
the language to Odia.

The introduction of 1995 calls the compiler a speaker of Santali, educated and a creative writer, who took the words
from all Santali dictionaries he could get and from his own speech. He died before the book came out. It does not say
where he lived, only that the Santals of Odisha live mostly in Mayurbhanj, Keonjhar, Sundargarh and Balasore. So the
words have no dialect in Jambu.

| | |
|---|---:|
| entries | 18,391 |
| rows | 19,245 |
| of these further spellings of the word above them | 836 |
| words with an origin | 7,488 |

Citation key: `majhi2018santali`.

## Source and scope

- **Scan:** <https://archive.org/details/in.gov.tribals.74230>, from the repository of the Ministry of Tribal Affairs,
  downloaded on 31 December 2026. `import_source.py` has its SHA-256. The dictionary is in it as pictures of the
  pages, without text. The PDF is not in this repository.
- **Licence:** CC BY 4.0, which the state has declared for its dictionaries and courses in tribal languages
  (<https://globalvoices.org/2019/10/19/the-indian-state-of-odisha-publishes-online-dictionaries-in-21-indigenous-languages/>).
  The page at archive.org names none.
- **Included:** every entry, pp. 1–418. A page of the book is eight pages further on in the PDF.
- **Missing:** page 307. The PDF has page 308 twice instead, so the words between *māṇḍiāw* and *māsul* are lacking.
- **Missing in the printing of 2018:** the key to the signs, which the introduction mentions. What they stand for was
  worked out here, see below.
- **Left out:** the 1,313 sentences and phrases that 1,204 entries add. They are in `examples.csv`, with an English
  translation.

## Files

| file | what it is |
|---|---|
| `entries.csv` | every entry: printed page, its number on the page, the headword as printed, its single spellings if it has several, which of its letters ଳ are an *l*, the part of speech, the Odia explanation, the English meaning, a remark |
| `examples.csv` | the sentences and phrases, in Santali, Odia and English, with the number of their entry |
| `import_source.py` | makes the rows from `entries.csv`; has the rules for the letters |
| `majhi-santali-audit.jsonl` | every entry with its rows |
| `majhi-santali-manifest.json`, `majhi-santali-sample.json` | counts and checksums; the sample that the seed draws |
| `sample-review.csv` | what the comparison of that sample with the page images found |
| `campbell-words.csv` | words of Campbell's dictionary that got an origin from this book, each with the word here |

```sh
make ingest SOURCE=20270102-majhi-santali
```

This needs neither the network nor the scan. The two tables were read once from the page images and are now edited by
hand. An `Entry_Key` is the citation key, the printed page and the number of the entry on it
(`majhi2018santali:p120:17`), with `:v2` for the second word or spelling of an entry. It must not change any more.

## How it was read

Claude Opus 5.6 read the page images, two columns of small type, entry by entry. Then the text was checked by a
reading program that had not seen it. The program was trained on the twenty dictionaries of the series, which are in
the same type, and on pages of this book: one copy on one half of the pages, one on the other, and each read the half
it did not know, with 1.0 and 1.1% of the letters wrong. Every difference was settled on the page. This and a
comparison with Campbell's Santali dictionary of 1899 corrected some 650 headwords and 610 Odia words.

- **Clear misprints are corrected**, 69 headwords in all. The place in the alphabet, the explanation or the example
  showed what was meant, and the remark gives the word as printed. Where it is less clear, the word stays as printed
  and the remark says what may be meant.
- **Halves of compounds.** A few headwords are only the second half of a compound: *ceṇe* (p. 218) is the 'bow-bird',
  in full *dʰinuk ceṇe*. They stay as they are.
- **Several spellings** of a word are linked as variants. In 40 entries two different words share one explanation;
  each has a row of its own, and they are not linked with each other.
- **Words that come twice** with the same explanation, 22, are one row. The audit names both places.

## Spelling and sounds

`Native` is the printed spelling. `Form` is this spelling letter by letter in Latin script, and
`conversion/majhi-santali.txt` turns it into Jambu's letters. The book writes Santali in Odia letters, with a few
signs of its own. The values below come from 3,588 headwords that Campbell has too. The last column says how often he
has which letter in the same place.

| in the book | `Form` | sound | in Campbell |
|---|---|---|---|
| ଅ, and the vowel of a bare consonant | *a* | *ɔ* | *o* 673, *a* 167, *ạ* 23; at the end of a word *o* 39, *a* 11 |
| ଅ behind a consonant without a vowel sign, as in ଚାପଅ | *aa* | one *ɔ* | *o*, as in *capo*; 419 places in the book |
| ଆ | *ā* | *a* | *a* 1,511, *ạ* 274, *o* 52 |
| ଆ with a point, as in ଆ.ଡ଼ି | *ạ* | *ə* | *ạ* 322, *a* 39 |
| a point behind another vowel | nothing | nothing | no difference was found |
| ∞ | *k’* | checked *k* | *k̓* 171 of 176 |
| ଃ | *ḥ* | checked *k* | *k̓* 48 of 52. In eight exclamations it is the breath of Odia ଆଃ, written *h* |
| a hyphen or a point before a last ଦ୍, ଜ୍ or ବ୍ | *t’ c’ p’* | checked *t c p* | *t̓ c̓ p̓* in every word that he has |
| ଂ | *ṁ* | *ŋ* | *ṅ* 145 of 147 |
| ଳ | *ṛ* | *ṛ* | *ṛ* 200, *l* 34, *r* 20 |
| ଳ in 212 entries | *ḷ* | *ḷ* | loans from a word with *l* or Odia *ḷ*, such as *tuḷạ* 'scales' |
| ୟ and ୱ without a vowel sign, behind a vowel | *y w* | glides | the same at the end of a word and before a consonant that has a vowel: *-āw* is his *-ao* in 642 words. Before a last consonant they have their vowel: *tāyam* is his *tayom* |

Some things the spelling does not show:

- **Checked consonants at the end of a word** are mostly written like plain ones. A last ଦ୍ is Campbell's *t̓* in 77
  of 118 words, ଜ୍ his *c̓* in 146 of 178, ବ୍ his *p̓* in 29 of 50 and ତ୍ his *t̓* in 63 of 128. Without the hyphen or
  point they stay *d j b t* here.
- **ଡ inside a word** is *ḍ* in 245 words, but in some 135 Campbell has *ṛ*, because the dot of ଡ଼ is missing. The
  book itself has ଳ beside ଡ or ଡ଼ in some 250 headwords.
- **ଣ** is *ṇ*, but in some 54 words Campbell has *ṛ* behind a nasal vowel.
- **ଢ at the beginning of a word** often has the dot of ଢ଼ in print (pp. 157–163). It was read as ଢ, because no
  Santali word begins with *ṛʰ*.

## Meanings

The book explains its words in Odia only, and that explanation stands in the note. The English was made for Jambu from
it. Where Campbell has the word, his meaning helped to choose between two senses of the Odia one. 33 words have a
doubtful meaning and the tag `uncertain`; the note says which part is meant. The parts of speech are those of the
book's labels.

The book marks 165 words as English (ଇଂ), the only origin that it names. 131 others are plainly English too. All 296
have the tag `loanword`.

**Words of songs.** Sixteen entries are marked as words of songs or verse. Ten of them are everyday words with an *n-*
before the vowel: *nerā* for *erā* 'wife', *nạ̃tu* for *ạtu* 'village', *nātiñ* for *ạtiñ* 'to graze', *ner* for *er*
'to sow'. Others, such as *nām* for *ām* 'you', have the *n-* without this remark. They take the origin of the
everyday word.

## Links

The 7,488 links are Jambu's own and stand in `data/other/forms/etymologies/20270102-majhi-santali.csv`. The note of
each says what it rests on. Its source names the work that supports it and then the version of Claude that made it,
`claude-opus-5-6`. Where the book marks an English word, the source is the book alone.

| | words |
|---|---:|
| inherited, a Munda set | 1,146 |
| borrowed, an entry of Turner | 4,226 |
| borrowed, one of Jambu's own cognate sets | 57 |
| borrowed, one of 114 English words recorded for this book | 114 |
| borrowed, another word that Turner lacks (Odia, Hindi, Bengali, Persian, Arabic, English) | 1,945 |
| **with an origin** | **7,488** |
| of these uncertain | 125 |

- **Which language gave a word** is mostly open, because Odia, Bengali and the Hindi of Bihar have it alike. The note
  names the word that is nearest.
- **Persian, Arabic and English words** lead to the record to which Jambu's other Munda sources lead. English words
  that had none are in `data/other/params/20270102-majhi-santali-loan-donors.csv`, with their page in this book.
- **Jambu's own cognate sets** of 1 and 2 January 2027 (`data/cognate-sets/`) join neighbours' words that Turner lacks,
  such as *\*ṭaṭṭakka* 'fresh' and *\*gōdda* 'elephantiasis'. A loan leads to the set and not to one of its words.
- **Inherited words** lead to the Proto-Kherwarian form where there is one, and else to the Proto-Munda one.
- **Words formed from others** and echo words take the origin of their base, as do names of plants, animals and feasts
  that are made of a name and a general noun ('tree', 'fish', 'flower').
- **Campbell's dictionary of 1899** has the same words, and 542 of them that had no link have one now, in
  `data/other/forms/etymologies/20261231-campbell-santali.csv`. 514 follow the word of this book that stands beside
  them in `campbell-words.csv`, and 28 fit an older word that only the comparison brought up. All were read: a word
  that Campbell explains otherwise, such as *habka* 'young sal tree', took nothing over.
- **Not linked:** other compounds and phrases, interjections, calls, plain sound words, and words that may as well be
  native.

## Reviews

Claude Opus 5.6 read the pages, worded the meanings, chose the links and did these reviews. No speaker of Santali or
Odia has checked them.

| what was compared | what it changed |
|---|---|
| headwords and Odia words with two readings of the program, and headwords with Campbell | some 650 headwords, 610 Odia words, and meanings that had rested on them, such as 'irregular' for 'regular' marriage. A second round found 23 more headwords |
| the spelling rules with Campbell, letter by letter | the table above |
| all words with the other Santali and Munda sources and with the dictionaries of Odia, Bengali, Hindi and Persian | some 14,000 proposals of an origin were read one by one |
| links whose meaning shares no word with that of the older word, in two readings (426 and 934), or whose older word has a homonym that fits (60) | some 30 links |
| links to Turner whose meaning shares no word with any form that he names himself (779), and the 20 that the remarks on origins in volume 5 (R to Y) of Bodding's *Santal Dictionary* speak against | 14 links lead to a better word, such as *tār* 'wire' and *sārā* 'funeral pyre'; one is out; four are uncertain |
| links to Turner that his neighbouring entries fit as well or better (211) | 18 links lead to the neighbour, such as *rāj* 'rule' to 'kingship' and not to 'king' |
| everyday words without a link with the Munda sets once more | ten more links, such as *cedāḥ* 'why?' |
| words of the same spelling and meaning inside the book | 91 pairs disagreed; 41 links were added or changed |
| loans and inherited words with the same words of the other Munda sources | some 260 loans lead to the same record now, and some 110 inherited words to the Proto-Kherwarian form |
| links with those that the other volumes of the series got on 2 January 2027 | 931 words alike; 133 differ for a reason; 18 links were taken over |
| words with several senses (430) | 150 links say for which meaning they are |
| two samples of 110 and 90 words without a link | ten and six still had a plain source word. This led to three more comparisons and some 800 more links |
| a random sample of 20 rows with the page images | no error |

**Errors that may be left.** In some 200 entries the print leaves a letter open, mostly ଡ or ଡ଼ and a faint halant. Of
the words without a link, perhaps one in twenty has a source that was not found.
