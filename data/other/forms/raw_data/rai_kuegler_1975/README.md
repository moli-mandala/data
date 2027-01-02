# Rai and Kuegler's vocabulary of Danuwar (1975)

Rai, Bal Krishna and Klaus Peter Kuegler. 1975. *A Vocabulary of the Danuwar Rai Language, with
Nepali and English*. Kirtipur: Summer Institute of Linguistics and Institute of Nepal and Asian
Studies, Tribhuvan University. xix, 171 pp. First printing, March 1975, 300 copies.
[SIL's record](https://www.sil.org/resources/archives/36876) ·
[scan](https://archive.org/details/vqab-a-vocabulary-of-the-danuwar-rai-language-with-nepa)
(its page is the book's page plus 22).

The words were collected in 1973–74 in Hathidhunga and Karauje, Phaparbari Panchayat, Makwanpur
District, Nepal. B. K. Rai answers for the Nepali glosses, K. P. Kuegler for the English ones. The
place is the dialect `danuwar_rai_phaparbari` of Done Danuwar; its point is
[Faparbadi](https://places.kmaps.virginia.edu/features/3009), the later village committee.

Jambu uses the book as a source for research, under the same terms as SIL's other word lists. The
scan is not in this repository.

## What the book is and what was taken

The main part (pp. 1–129) is a list by subject in Devanagari: Danuwar, Nepali and English, each
entry with a number on its page. An English index (pp. 130–168) gives the Danuwar words again in
Roman letters, with the page and number. `index.tsv` is that index, line by line. Every one of its
words was compared with the Devanagari part, entry by entry:

| | |
|---|---|
| lines of the index | 2,201 |
| entries of the main part | 1,959, of which the book leaves 7 without a Danuwar word |
| words installed from them | 2,749, among them 62 second forms of a word |
| words from the notes on spelling (pp. xvi–xvii) and grammar (pp. 169–170) | 56 |

- `references.csv`: 36 misprinted page or entry numbers of the index.
- `spellings.csv`: 81 places where the two parts spell a word differently. The reading of the
  Devanagari part is taken, and the other one stands in the word's notes. Evident slips of the
  Devanagari part are the exception.
- `readings.csv`: meanings that had to be put together by hand, because the index turns them
  round ("rise (sun)" for 'to rise (of the sun)') or lists the entry under several words.
- `extras.csv`: words that stand only in the notes on spelling and grammar, such as the personal
  pronouns and the forms of the verb. Four examples there repeat words of the main part and were
  left out.
- `audit.csv`: one line for each entry, with what the index prints, what was decided and which
  rows came of it.

Entry 91:10a stands in the index alone. Two meanings look wrong in the book and were kept with a
remark: 45:35 'loft' and 110:7 'violent'. Seven entry numbers have no Danuwar word: 45:34,
70:7, 107:25 and 128:13–16.

## Spelling

`Form` keeps the authors' Roman notation (`aa` long a, capitals for retroflex consonants, `N` for a
nasal vowel, `ng` for ŋ, `n.g` for n + g); `conversion/rai-kuegler.txt` turns it into Jambu's
spelling. By the book's own account Danuwar has one i and no long u of its own, and ś, ṣ and ṇ only
in borrowed words. It says that many words waver between retroflex and plain stops, so one of the
two spellings stands for both.

## Origins

`links.csv` gives 2,445 words an origin:

- 1,369 inherited words have an entry in Turner's *Comparative Dictionary of the Indo-Aryan
  Languages*, or one of two that Jambu added to it (`e61`, `e82`), with the modern word that shows it
  best. Two more belong to sets of Jambu's own: `hengaabaa` 'to break down the lumps in a wet field' to
  Bihari *hẽgā* 'harrow' (`j167`), and `pharhyaa` 'sari' to Nepali *phariyā* 'a woman's skirt' (`j233`).
  These links stand in `data/other/forms/etymologies/20270101-rai-kuegler.csv`.
- 275 are loans, marked by Turner's own remarks on the same words in his Nepali dictionary (1931)
  where he has them. The tag names the language that he names, such as `loan:Persian`. Persian,
  Arabic, Turkish and English words lead to the word of Hindi, Persian or English that Jambu had
  already, or to one of 18 new records in `data/other/params/20270101-nepal-loan-donors.csv`. Learned
  Sanskrit words that the Comparative Dictionary lacks lead to the word of the Nepali dictionary, or
  to McGregor's Hindi dictionary (`baathaabaa` 'to ache', from *vyathā* 'pain').
- 799 words and phrases are made of others, such as `pichro pilwaa` 'snail', the slippery worm. 378 of
  them have a part that stands nowhere in the book by itself. That part leads to the same word in
  Turner's Nepali dictionary or to his article in the Comparative Dictionary; where he has neither,
  the phrase leads to its other words alone.

298 words are open, nine of them phrases, because nothing in Turner fits both their sound and their
meaning. 83 links are marked uncertain.

The book names no origins. All of them were worked out by Claude Opus 5.6, and each link says so
(`claude-opus-5-6`), after the dictionary whose remark is the reason, or the article of Turner
(`CDIAL`) that it leads to.

The preface warns (p. ix) that "many terms listed have been greatly influenced by the Nepali terms
used in elicitation". So a link says which old word a Danuwar word goes back to. It does not say
that the word came down in Danuwar itself and not through Nepali.

Some changes of sound that the matches show again and again: r for d, dh and ḍ between vowels and
at the end of a word (*cā̃ri* 'silver', N. *cā̃di*; *mor* 'beer', Sk. *mada-*), o for a before r
(*morbā* 'to die'), l for n at the beginning (*lal* 'straw', *lali* 'tube', *laram* 'soft') and n for
l (*naŋauṭi* 'loincloth', *nipbā* 'to plaster').

## Running it

```
uv run python data/other/forms/raw_data/rai_kuegler_1975/import_source.py --install
```

It needs no scan. `sample.csv` holds 40 rows drawn with the seed 1975. The first 20 were compared
with the page images on 1 January 2027: no error in the words, the meanings or the links.
