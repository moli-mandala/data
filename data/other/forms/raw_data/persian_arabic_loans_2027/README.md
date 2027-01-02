# Where the Persian and Arabic loanwords come from

`links.tsv` leads 31,047 loanwords of 26 dictionaries and word lists to the Persian word that was borrowed, nearly
always one of Steingass's *Comprehensive Persian–English Dictionary* (1892). It also joins 2,297 Persian and
Arabic words that 13 older sources had brought along as origins with the same words of Steingass's, and leads 728 of his
Arabic words to the Arabic words of those sources.

    python3 data/other/forms/raw_data/persian_arabic_loans_2027/build_links.py --install

writes the links into the 41 etymology files of these sources (`data/other/forms/etymologies/`). It stops when a word of
the table is missing or has another form by now.

## What has a link

The first column counts the words that the source itself calls Persian or Arabic, or that it takes from an Urdu or
Hindi word which Platts or McGregor calls so.

| Source | Words | With a link | Open | Not Persian or Arabic | In Jambu's own sets |
|---|---:|---:|---:|---:|---:|
| Platts 1884, Urdu | 7,990 | 7,876 | 114 | – | – |
| McGregor 1993, Hindi | 4,125 | 4,081 | 38 | 1 | 5 |
| Praharaj 1931–40, Odia | 4,101 | 3,758 | 144 | 194 | 5 |
| Raverty 1867, Pashto | 3,738 | 3,694 | 43 | – | 1 |
| Molesworth 1857, Marathi | 3,037 | 3,010 | 24 | – | 3 |
| Grierson 1932, Kashmiri | 2,552 | 2,522 | 10 | 16 | 4 |
| Tamil Lexicon, words from Urdu | 1,400 | 1,314 | 68 | 14 | 4 |
| Turner 1931, Nepali | 1,174 | 1,172 | 1 | – | 1 |
| Singh 1895, Panjabi | 1,116 | 1,101 | 13 | – | 2 |
| Candrakanta 1987, Assamese | 850 | 838 | 12 | – | – |
| Tamil Lexicon, words from Persian or Arabic | 468 | 457 | 11 | – | – |
| 18 shorter lists, mostly from Sindh | 1,189 | 1,150 | 36 | – | 3 |
| together | 31,740 | 30,973 | 514 | 225 | 28 |

To these come 18 words of Praharaj's whose article names a Persian or Arabic word without calling them borrowed, and 56
of Platts's that he takes from Sanskrit or leaves unexplained, such as *afīm* ‘opium’ and *ćilam* ‘bowl of a pipe’.

- **Open**: no Persian word was found, or several fit. Most of Platts's are compounds and formed words.
- **Not Persian or Arabic**: the dictionary says so, but the word has another origin, such as Odia *phanda* ‘snare’
  (Turner 13813) or Kashmiri *novᵘ* ‘new’ (6983). These lines have the kind `none` and make no link.
- **In Jambu's own sets**: the word stands in `data/cognate-sets/` and stays there. It has no line.

The older sources are Sen's Bengali dictionary (750 words), the Dictionary of Bhakti (665), KEED (536), Kholosi (171),
Strand (84), Zoller, Bashir, Berger and others. Their loanwords stay with the word that their own source names, and
that word now leads to Steingass's.

## Columns

| Column | Content |
|---|---|
| File, Word | the source file, and the word's key there; for a record of `data/other/params/` its name; for a source without keys the word's permanent address |
| Form | the word as its file writes it |
| Kind | `borrowed`: taken from the word in `From`, or formed from it in the borrowing language; `component`: a compound or phrase whose parts stand in order; `variant`: the same Persian or Arabic word in an older source; `derived`: formed from it in Persian; `none`: see above |
| From, From_Form | the word that it comes from, or several joined by ` + ` |
| Source | who says so, see below; `own` stands for the word's own citation in its file |
| Note | `formed from this word`, or what the dictionary names instead, where the link departs from it |

| Source | Words | Meaning |
|---|---:|---|
| `own`, or Steingass's page alone | 27,242 | the dictionary names the Persian or Arabic word itself |
| `own;claude-opus-5-6` | 3,388 | the dictionary only calls the word Persian or Arabic, or names the foreign word in a garbled or different form. Claude Opus 5.6 worked out which word is meant |
| another work with its page, then `claude-opus-5-6` | 3,440 | the source says at most “Persian”. Claude worked out the word, and the cited page has it |
| `claude-opus-5-6` | 2 | worked out from the words alone |

## How it was made

1. A program listed for each loanword the words of Steingass's that come near it in sound and meaning. Platts, Raverty,
   Molesworth and Grierson print the source word in Arabic letters, the others in roman, Odia or Tamil ones, and Turner
   names the Hindi word that Nepali took over. All of that went into the comparison.
2. Claude Opus 5.6 chose among them. Doubtful words, all words of Turner, of the shorter lists and of the
   Tamil Lexicon's Urdu group were read one by one, the clear ones in random samples.
3. The choices were compared with each other: does the same source word lead to the same place in every dictionary, do
   the meanings of all loans of one word fit, does Steingass have a word of the same spelling, of the same sound or with a longer ending
   that fits better? This corrected more than 300 links.

Rules that hold throughout:

- A word leads to the form that was borrowed. Hindi *jalvā* ‘splendour’ comes from *jilwa* and not from *jalwat*, which
  Steingass has in the same article, and Marathi *hijrī* ‘Muslim era’ from *hijrī* and not from *hijrat* ‘flight’.
- An Arabic word leads to Steingass's too, even where the dictionary names only Arabic, since most of them came
  through Persian. Steingass marks such words as Arabic.
- A compound leads to Steingass's compound, if he has it, and otherwise to its parts.
- A word formed in the borrowing language, such as Hindi *āzmāī* ‘test’ from *āzmā*, leads to the Persian word with the
  note `formed from this word`.
- Nepali and Tamil words that came through Urdu or Hindi lead to the word of Platts (2,412) or McGregor (61), and that
  leads on to Steingass. Three words of the shorter lists that Steingass lacks lead to Platts too.

## How sure it is

Two random samples of 100 links were read against the dictionaries at the end. The first had no wrong word, but four
that had a closer one (Marathi *nagdī* ‘ready money’ led to *naqd* and not to *naqdī*). The 2,000 loans most likely to
have such a neighbour were then read, and 139 of them moved. The second sample had one wrong word (Assamese *huladil*
‘anxiety’ led to *ḥaul* ‘changing’ and not to *haul* ‘terror’). All 275 loans with such a pair of Arabic words were then
read, and no other was wrong. So about one link in a hundred may still be wrong, most likely among homonyms and the
parts of compounds.

To correct a link, change its line and run the program again. To take one back, give the line the kind `none`, empty
`From` and `From_Form`, and delete the word's row in the etymology file.
