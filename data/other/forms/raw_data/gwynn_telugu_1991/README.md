# Gwynn, *A Telugu-English Dictionary* (1991)

J. P. L. Gwynn, assisted by J. Venkateswara Sastry, *A Telugu-English Dictionary* (Delhi: Oxford
University Press, 1991; xxiii + 574 pp.). Citation key `gwynn1991`.

## Source and scope

- **Text:** the digital edition of Digital Dictionaries of South Asia (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/gwynn/>, 574 pages copied on 31 December 2026. DSAL states
  that all rights are reserved; the text is used with permission via the SARVA project. The pages are
  not redistributed: `pages.tar.xz`, SHA-256
  `c21d5d26dd68352b4a5b5caa77564f33ff7b8d52f69745e29d20abf9e6be5cc5`. Without that file (`--pages` or
  `$GWYNN_TELUGU_PAGES`) the importer stops and says so.
- **Print:** repairs were read from DSAL's images of the printed pages.
- **Included:** the whole dictionary, pages 1–574, 27,673 articles. DSAL has 27,674 headings: two only
  repeat the running head of page 471 and stay in the audit, and one article (`peelu`¹ 'to burst, explode',
  page 351) stood inside the article before it.
- **Excluded:** the introduction, the acknowledgements and the lists of abbreviations, symbols and
  books (pages ix–xxiii).

## Files

| file | what it does or holds |
|---|---|
| `import_source.py` | the command: reads the pages, writes everything below that is not made by hand |
| `extract.py`, `parse.py`, `labels.py` | cut the pages into articles, an article into its pieces, a label into its abbreviations |
| `entries.py`, `book.py` | the meanings and examples of an article, and the words that it refers to |
| `rows.py`, `render.py`, `spelling.py` | the rows, the wording of meanings, notes and examples, and the spelling of Telugu |
| `link.py`, `loans.py` | the Dravidian entry that a word belongs to, and the word of another language from which it was borrowed |
| `outputs.py` | sidecar, audit, sample and manifest |
| `corrections.csv` | by hand: 925 repairs of DSAL's text (`find` → `replace`, with their kind) |
| `editorial.csv` | by hand: 8,737 decisions on single articles, each with its reason |
| `loans.csv` | by hand: 4,556 words of Indo-Aryan origin with their CDIAL entry, every pair read |
| `donors.csv` | by hand: 849 words whose source CDIAL lacks, such as Persian and English ones, with the place in Jambu that has it, every pair read |
| `compounds.csv` | by hand: 7,916 words made of two, three or four words of the dictionary, with all of them, every one read |
| `audit.jsonl.gz` | every article: DSAL's text, its repairs and decisions, status, rows, link, and the words considered and left out |
| `sample.csv`, `sample-review.csv`, `manifest.json` | the last seeded sample and the verdicts on it, counts and checksums |

## Articles → audit → rows

| article | audit status | articles |
|---|---|---:|
| with a meaning of its own, or `same as` another word | `entry` | 26,408 |
| `variant of X`, `alt. form of X`, `dial. form of X`, or `same as X` where X is the same word in another spelling | `variant` | 1,165 |
| `past participle of X`, `plural of X` … | `inflection` | 100 |
| no word | `left out` | 2 |
| | | **27,675** |

| row | `Entry_Key` ends in | rows |
|---|---|---:|
| the word that an article is about | `:e<n>` | 27,602 |
| another word with the same meaning in the heading of an article | `:synonym:<n>`; once `:variant:1` | 965 |
| another spelling beside one of these words | `:variant:<n>`; 27 times `:synonym:<n>`, beside such another word | 2,066 |
| an inflected form that Gwynn prints in full | `:inflection:<n>` | 36 |
| | | **30,669** |

A form that is listed beside a headword and also has its own article gets one row. Therefore 71 of the
27,673 articles have their row in the heading of another one.

The permanent IDs hang on the keys, so a key never changes. `adoka` was first taken for a form of `adoo` and
keeps the key from then (`key 1` in `editorial.csv`), although it has an origin of its own now.

## Modelling

- `Entry_Key` is `gwynn1991:p<DSAL page>:e<number on that page>`. `Source` gives the printed page and
  the headword, `gwynn1991[p. 2, s.v. aNTukonu]`. The two page numbers differ for the first article of
  62 pages, because DSAL files an article that runs over a page break on the page where it ends.
- `Form` is Gwynn's printed roman spelling, which the sound profile converts. Optional letters give two
  forms (`p[r]eelu`: peelu, preelu). The main row is the form that the Telugu script has first. The others
  hang on it with `Variant_Of_Key` and the tag `alternate`.
- **Several words in one heading.** Gwynn also puts different words with the same meaning side by side
  (`garbhawati, garbhiNi` 'pregnant woman', `gaNDikoTTu, gaNDipeTTu` 'to cause a breach'). All headings
  with more than one form were read. 977 words in 894 of them are such synonyms: each has a row and links of
  its own, and the note `= garbʰavati`. They are the decisions `words` in `editorial.csv`. A form
  stays a variant if it is the same word with another sound (`aDawi, aTawi`), another ending (`asura,
  asuruDu`), an auxiliary verb (`alayu, alisipoowu`) or a word added that names the kind (`ulli,
  ulligaDDa` 'onion'), or if Gwynn himself calls it a variant.
- `Native` is the printed Telugu script. 106 rows have none, because the book prints the form in roman
  letters only. Where the printed script and the printed roman spelling give two different forms, DSAL
  follows the roman, and so do we. The script was corrected only where the roman spelling is a misprint or
  where DSAL types a word otherwise than Telugu writes it (మ్ద for the printed ంద).
- `Gloss` has Gwynn's numbers, `(1) …; (2) …`, and roman numbers for word classes, `(I) …; (II) …`, with
  his abbreviations written out. A label that only some of the meanings have stands before them,
  "(2) (medicine) …". A form that Gwynn gives for one meaning only ("2 … (_also_ {bangaaru koNDa})") has
  just that meaning. `X same as Y` takes the meaning of Y and the note `= Y`. Two rows have no meaning,
  because the book gives none (`hecculu` and `ecculu`, which only point to each other).
- `Tags` come from the printed labels: word class, `colloquial`, `dialectal`, and `formal` for
  "class." and "literary". Where the tag is only a rough match, the exact word opens the notes
  ("classical").
- `Notes` holds the cases that a verb takes (`-ki: against`), remarks on use, references ("see", "cf.",
  "opposite of"), and what a form is ("plural of").
- `Etymology` is filled for the 21 words of which Gwynn says what they are made from.
- Examples, phrases and proverbs go to the entry texts (`usage`, 5,162), one line each, with the number of
  the meaning that they stand under. A meaning that consists of examples only appears there and not in the
  gloss.

## Links

Gwynn gives no etymologies apart from a few remarks. **All links are Jambu's own**, worked out by Claude Opus 5.6,
and the citation says so (`etymology_provenance`).

**The version of Claude** stands in the source of each link, after the published work that the link rests on:
`CDIAL[13917];claude-opus-5-6`, or `claude-opus-5-6` alone for a word that is formed from another word of the
dictionary. The last column of the installed file, `Link_Source`, has it for the link in the same row, and
`Source` in the sidecar for the others. Where Gwynn himself names the other word (3,292 variants and 20 formed
words), `Link_Source` is empty. `claude-opus-5-6` is an entry of `cldf/sources.bib`. The importer writes one version
for all links (`CLAUDE` in `book.py`), so links that a later version works out need a column of their own in the lists.

The words were compared with the lists and dictionaries named below. In a last step, all that still had no link were
read one by one, except those that are plainly learned Sanskrit words (3,792 words). 2,044 of them got a link of one of
the kinds below, some 95 from a remark of Brown's (`pagidi` 'manner', Sanskrit prakr̥ti) and some 75 because a
neighbouring language has the same word (`boŋgaram` 'spinning top', Sanskrit bhramaraka).

**Dravidian (6,486 words).** Burrow and Emeneau print Telugu words in DEDR and in *Dravidian Borrowings
from Indo-Aryan* (DBIA). A word of Gwynn's goes under the entry that has the same word:

1. The spelling agrees once the differences between the books are levelled out (DEDR's `ṟ`, nasal
   vowels, final `-mu` and `-mugā`), the meanings share a word, and only one entry has such a word
   (2,896 words). The 1,630 links that rest on the fewest shared words were read again.
2. The same, for another spelling of the word (118 words).
3. Decided by hand in `editorial.csv`, each with its reason (3,472 words):
   - 320 where the two books word the same meaning differently, and 13 where several entries have the
     word and only one of them fits.
   - 1,142 where the entry has the word in another spelling or form. The words without a link were compared
     with DEDR's words of all languages, with the words that its definitions mention (`ewaru` 'who' under
     d5151), and with forms that have an `r` which Telugu has lost since (`tippu` 'to turn', trippu). Then
     they were compared with the 140,000 words of the other Dravidian languages that have an entry, and with the
     definitions of whole entries. This gave 374 words, and the reason names the word that supports the link
     (`miigaDa` 'cream'). Four more came from Donappa's Telugu words of fishing (`uuDi` 'fish trap'),
     and seven from Telugu words that Jambu's first import of DEDR had lost (`aDusu` 'mud'; data PR 94). Another 114
     came when each word that still had no link was read by itself (`koowa` 'class, lineal descent', Tamil kōvai
     'series, row'). For some 145 words of this group the supporting word is one of another language, because DEDR has
     no such Telugu one.
   - 1,764 formed from another word of this dictionary that has the entry, with an ending or a helping
     verb (`gaTTipaDu` 'to become hard' from `gaTTi`, `kaDigincu` 'to get washed' from `kaDugu`,
     `piDikeDu` 'fistful' from `piDikili`, `koNDanta` 'as big as a mountain' from `koNDa`). The meaning has
     to be that of the base word.
   - 233 that belong under two or more entries, because DEDR divides what Gwynn treats as one word
     (`kannu` 'eye; knot in a bamboo', d1159 and d1160), or divides the base word. They are in the sidecar,
     with the entry of the main meaning first.

Eight of these words came to Telugu from Tamil, Kannada or Tulu (`tamiḷam` 'the Tamil language', `tairu` 'curds',
Tamil tayir). The entry alone would say that Telugu inherited them, and it would lose the reconstruction of its branch
that stands at its head (`branch_headwords.py`). Therefore the decision `lender` names the Tamil, Kannada or Tulu
word, and the sidecar has the Telugu one as a loan from it. That was done only where the meaning or a sound settles it
and DEDR has no such Telugu word.

The importer knows an entry of DEDR by its head in the compiled tables. A build gives an entry that has no
Proto-Dravidian form the head of its branch, so the heads of all branches count (`PROTO` in `link.py`). An entry
that no build has seen yet is known from `data/dedr/params.csv`. The installed files were written with the tables
of data PR 113. With older tables the importer gives the same rows and links, and only what the notes and the audit
quote from DEDR is worded differently.

272 words that agree in spelling with a word of DEDR or DBIA of another meaning are not linked to it. The
audit names the words that were considered and left out.

A build turns the words under DBIA's sets, and those under DEDR's appendix of loans, into loans of the
Indo-Aryan word behind the set (`dravidian_loans.py`), and marks them `uncertain` where the set is
(`kamatam` 'holding of land'). Therefore the importer reads DBIA's Telugu words from
`data/dbia/forms.csv` and not from the compiled tables.

**Indo-Aryan (4,556 words).** Gwynn does not mark loans. A word is linked as a loan to the CDIAL headword
from which it ultimately comes, whichever language passed it on. `loans.csv` has 4,573 pairs, because
seventeen words have two sources, and all were read. In 2,743 the meanings have a word in common; in 1,830
it is the same word with a meaning that is worded differently or has moved (`aŋkam` 'digit, act of a play',
aṅká 'hook'). The column `note` has a remark on 126 of them, such as how the meaning has moved.

- In 3,870 pairs it is the Sanskrit word with a regular Telugu ending (`loans.py`: `pʰalam` phála, `manassu`
  mánas, `rāju` rā́jan). Any spelling of the word counts (`kuŋkam`, also `kuŋkuma`: kuṅkuma). Turner names
  some 4,000 attested words only inside the entry of another one (parśukā 'rib' beside párśu), and these
  were searched as well. Some 40 stand only in the text of his article (`ālavālam` 'basin round a tree', ālavāla
  under \*āla).
- In 703 the word has changed its shape on the way into Telugu (`rakkasi` 'demon', rākṣasī; `ḍabbā` 'box',
  Hindi ḍabbā; `uvida` 'woman', yuvatí). The column `through` names a word of another language that has the
  same shape and that Jambu already has under that entry; `python loans.py` checks that it is still there.
  Some of the oldest were found in the lists of K. Mahadeva Sastri, *Historical Grammar of Telugu*,
  pp. 101–103.
- 454 of the words are verbs in `-incu` and `-illu`. They go to the Sanskrit verb, or to the noun where
  CDIAL has only the noun (`smarincu` 'to remember', smárati; `prēmincu` 'to love', prēmán), as the verbs
  in *-isu* of the Kannada dictionary KEED do. The reverse is not done: a noun is not linked to a verb.
- For 800 of the loans CDIAL has two or more headwords of the same spelling. The one whose meaning fits was chosen:
  `parivēṣam` 'halo round the sun' goes to parivēṣa 'circle' (7884) and not to parivēṣá 'serving of food' (7885),
  `bʰr̩ŋgam` 'large black bee' to the bee (9581) and not to the shrike (9578). A word that Turner prints in a
  numbered section of an entry goes to the section (`aṣṭami`: aṣṭamī, 937-2). It goes to the whole entry where only
  Jambu made the section, and where the other dictionaries have the word there.

264 spellings that only look like a Sanskrit word were left out (`gōdā` 'boxing ring', gōdhā́ 'lizard';
`python loans.py` lists them).
DEDR and DBIA go first: a word that they list keeps their entry. An article of DBIA can have the loans
of two Sanskrit words, though, and its set leads to only one of them. Nine words that come from the other one
go to that one (`kīrtanam` 'song of praise' to kīrtana and not to kīrtí, both in article 102), as the same
words of DBIA itself do (data PR 98). `mukʰam` 'face' is a loan from Sanskrit múkha, and the form `mogam` that Gwynn
lists beside it is Telugu's own word (DEDR 4889).

**Words whose source CDIAL lacks (849 words).** Turner leaves out the words that Indo-Aryan took from Persian, Arabic,
English and Portuguese, many Marathi and Hindi words, and Sanskrit words that no later language has. Jambu knows many of
them from other dictionaries. `donors.csv` names the place where it has the source word, so that all loans from
one word meet there. "word" has its language and "cited" the page where it is printed.

- 359 go to the source word that Uchida and Rajapurohit's Kannada dictionary KEED prints for the same Kannada
  loan (`japtī` 'attachment of property', Arabic ḍabṭ). "through" names the Kannada word.
- 195 go to a record in `data/other/params/` that was made for loans of other languages (`aŋgūru` 'grape',
  `loan-munda-angur`). 15 of them are records for loans of DBIA and DEDR (`akrama`, `loan-dbia-3`).
- 270 go to a word of another dictionary in Jambu: 136 to a Marathi word of Molesworth's (`adālatu` 'law court',
  adālat), 60 to a word of Platts's Urdu or McGregor's Hindi dictionary (`jamānatu` 'security', ẓamānat), 43 to a
  source word that Sen's Bengali dictionary or Callewaert's Dictionary of Bhakti names, 24 to a word of the Tamil
  Lexicon or of Kittel's Kannada dictionary, and seven to others.
- 26 go to the 26 records of `data/other/params/20270101-telugu-loan-donors.csv`, made for this dictionary because
  Jambu had these English words nowhere (`bulugu` 'blue'). Each cites the book that names the word.

"source" is the ID of a record, or the address (`f_…`) of a word in the compiled tables. The words of Platts and
McGregor were not in the tables yet, so 58 pairs give their `Entry_Key` (`platts1884:p0749:e028`), which a build follows
in the same way. `python loans.py` checks that each address still has the word that "word" names.

Of the 850 pairs (`malām` has two sources, one for 'plating' and one for 'ointment'), 234 name a Hindi-Urdu word, 171
a Persian, 150 a Marathi, 136 an Arabic, 67 an English and 37 a Sanskrit one, and 55 a word of another language. That
says in which form Jambu has the source and not how the word came to Telugu. Few came straight from Persian or Arabic,
and the way, by Urdu, Marathi or Kannada, is mostly unknown.

These words were found by comparing those without a link with the loans of other languages in Jambu, with Brown's
*Telugu–English Dictionary* of 1903, which marks where a word comes from (`[H.]`, `[Eng.]`), with Platts's Urdu
dictionary and with Molesworth's Marathi one. In 460 cases Brown gives a word another origin than the links here. All
were read, and four links changed. Sanskrit words whose source is in no source of Jambu are linked only to a word of
this dictionary from which they are made.

**Words formed from another word (3,910 words).** A word that is formed from a loan, or from a word whose own
origin is not known, is derived from that word and reaches the older one through it: `kaṣṭapaḍu` 'to toil'
from `kaṣṭam` 'difficulty', `mantragāḍu` 'sorcerer' from `mantram`, `gurutvam` 'importance' from `guru`.
These are the decisions `from` in `editorial.csv`, which name the base word and its article. Words formed from
a Dravidian one have the entry itself, because DEDR lists such derivatives as words of the entry.

- 2,023 are formed with an ending, most often `-gā`, `-ta`, `-aŋgā`, `-tvam`, `-uḍu` and `-yam`. In 280 of them
  the first vowel is strengthened too, as in Sanskrit (`pāṇḍityam` 'scholarship' from `paṇḍita` 'scholarly').
- 448 are formed with a prefix, such as `a-` and `an-` 'not' (`anarha` 'unfit' from `arha`), `pra-`, `anu-`
  and `apa-`, and 66 with `bʰū-` 'earth' or a Sanskrit numeral such as `tri-` 'three', which have no article of
  their own (`tribʰujam` 'triangle').
- 438 consist of the word and a helping verb (`kōpam teccukonu` 'to get angry' from `kōpam`).
- 569 have beside the word another part that has no article in Gwynn: a word of Sanskrit, Hindi, English or another
  language (`kamalāpaṇḍu` 'sweet orange', with Hindi kamlā 'orange' before `paṇḍu` 'fruit'), a name, or, in 176 of
  them, a part that is not clear. The reason says what it is.
- The others are plurals and cases that have become words of their own, nouns and causatives of verbs, other words
  of the same Sanskrit root, and words that are repeated, strengthened or followed by an echo word.

261 of them have a base that belongs to a Dravidian entry. They are derived from it and do not stand under the entry
themselves, because only one part of the word is Dravidian, or because the base unites several entries.

Many of the Sanskrit derivatives here, and of the Sanskrit compounds below, were probably borrowed ready-made.
The link says from which words they are made, not in which language.

**Compounds (7,916 words).** A word that is made of words of the dictionary has all of them as its parts, as in
the *Tamil Lexicon*: `cintapaṇḍu` 'ripe tamarind' has `cinta` and `paṇḍu`. They are in `compounds.csv`. 7,734 are made
of two words, 178 of three and four of four words (`lōhōtpatti śāstram` 'metallurgy': `lōham` 'metal', `utpatti`
'production', `śāstram` 'science').

- Only words without an origin of their own are split. An entry of DEDR, DBIA or CDIAL goes first, and so does one
  that was borrowed as a whole (`jamīndāru` 'landholder', Hindi-Urdu zamīndār).
- The parts must be words of the dictionary, and the meaning of the whole must follow from theirs. Every
  compound was read with its parts. Where several headwords are spelled alike, the one whose meaning fits
  was chosen (`kāṇḍa` 'rite', `kāṇḍa` 'chapter').
- An ending or prefix that Gwynn gives an article of its own counts as a part (`kāri` 'doer', `su` 'good').
  The same goes for the two words of an expression with a helping verb (`talakuduva peṭṭu`).
- 21 say one word twice (`appuḍappuḍu` 'now and then') and are derived from it.

A compound of which only one word has an article in Gwynn (`-cāri` 'going' and `-dʰara` 'bearing' have none) is derived
from that word, as said above.

**Compared with other lists.** The same word should have the same origin throughout Jambu, so the links were
compared with lists of loans or links made for other sources. Every difference was read. What is left are
different words that are spelled alike (`tāḷam` 'palmyra' and 'beating time'), a Telugu verb beside a noun of
the other language (`varṣincu` 'to rain', Kannada `varṣa`), or the reasons given above:

| words shared with | same origin | another origin |
|---|---:|---:|
| the loans of the Kannada dictionary KEED, which prints its Sanskrit sources | 2,673 | 50 |
| the loans of Kittel's Kannada dictionary (data PRs 87 and 111) | 3,811 | 71 |
| Kittel's words from Persian, Arabic, English and other sources that CDIAL lacks (data PR 111) | 266 | 14 |
| the loans in the other Dravidian lists (data PR 49) | 492 | 37 |
| Krishnamurti's Telugu words of farming (data PR 59) | 633 | 20 |
| Donappa's Telugu words of fishing (data PR 95) | 329 | 9 |

| link of the row | rows |
|---|---:|
| under an entry of DEDR (`Parameter_ID`) | 5,794 |
| under an entry of DBIA, or of DEDR's appendix of loans (`Parameter_ID`) | 446 |
| under several of them (sidecar) | 233 |
| borrowed from a Tamil, Kannada or Tulu word of a DEDR entry (sidecar) | 8 |
| borrowed from a CDIAL headword (`Borrowed_From_Key`) | 4,345 |
| borrowed from a numbered section of a CDIAL entry, or from two words (sidecar) | 211 |
| borrowed from a record in `data/other/params/`, or from a word of Platts or McGregor (`Borrowed_From_Key`) | 277 |
| borrowed from a word of another dictionary (sidecar) | 572 |
| other form of a word (`Variant_Of_Key`) | 3,296 |
| derived from another word (one key in `Derivation_Parent_Keys`) | 3,951 |
| compound of two or more words (as many keys in `Derivation_Parent_Keys`) | 7,895 |
| none | 3,641 |

Five words have both a Dravidian and an Indo-Aryan origin, one for each of two meanings (`bandu`, `mānam`, `rautu`,
`vali` and `vāsam`). 38 rows have the tag `loanword`, because Gwynn himself names the lending language. The other
words that are linked to a source have the link alone.

The sidecar's IDs follow from the order of the rows, so run the importer again after any change to them.

## Repairs of DSAL's text

| kind | text | Telugu script |
|---|---:|---:|
| `print`: DSAL differs from the printed page | 281 | 302 |
| `misprint`: the page itself is wrong | 331 | 1 |
| `layout`: pieces in another order, or a sign added, so that the article can be read | 10 | |

DSAL's text is good. Its commonest faults are Telugu headwords typed with a wrong or missing sign
(అగతాంబూలం for అగ్రతాంబూలం), a full stop for a comma, `s` for `ś`, `r` for `ṛ`, and slips such as
"today tappers" for "toddy tappers". They were found by comparing the script with the roman spelling, by
checking the alphabetical order, by aligning the English text, the headwords and the Telugu examples with
a machine reading of all page images, by scoring the Telugu headwords syllable by syllable against three
such readings, and by reading lists of rare words and signs. The page image decided each time. Clear
misprints of the book are repaired as well, and marked as such. Spellings of Indian English and quoted
proverbs stay as they are.

## Transcription

`conversion/gwynn-telugu.txt`. Every form tokenizes without `�`.

| Gwynn | Jambu | |
|---|---|---|
| `aa`, `ii`, `uu`, `ee`, `oo` | ā, ī, ū, ē, ō | |
| `EE` | ǣ | the open vowel of `waccEEDu` 'he came', which the script does not distinguish |
| `T`, `D`, `N`, `L`, `S` | ṭ, ḍ, ṇ, ḷ, ṣ | |
| `kh`, `bh` … | kʰ, bʰ … | |
| `w` | v | |
| `n` before `k` or `g` | ŋ | |
| `ay`, `aw` before a consonant or at the end | ai, au | `ayy` stays ayy |
| `ṛ` | r̩ | as in CDIAL's Sanskrit; the profile of DEDR writes ṛ, which is a flap elsewhere |
| `ḥ` | ḣ | as in CDIAL's Sanskrit |
| `TL`, `DL` | ṭḷ, ḍḷ | as printed; the script has l |

The usage texts and notes have the same spelling, so that a word looks alike everywhere on a page.

## Seeded audit

`sample.csv` (seed `gwynn-telugu-r6`, 30 articles) with the verdicts in `sample-review.csv`: **0/30 material
errors**. Five earlier rounds, 134 articles, found two (`manifest.json`, `seeded_samples`):

- a printed dash that DSAL types as two hyphens, now one dash everywhere;
- a headword whose Telugu script in DSAL repeats a misprint of the book's roman spelling, although the
  printed script is right (page 515, `śiitaśwaaswam` for `śiitaśwaasam`). All headwords were then
  searched for this, and 16 were corrected.

All rounds were read field by field against the images of the printed pages. Most links were added after the
last round: the verbs in `-incu`, the words formed from another word, the compounds and about 1,100 others.
That corrected two headwords (`puruṣuḍu` and `maḍata vippu`). The articles of the sample that got a link
since then were read again, and all are right.

Links drawn at random were read once more, each time after the whole list had been read:

| drawn | read again | wrong |
|---|---:|---:|
| from the first links | 90 | 0 |
| from the second set, verbs in `-incu` and words formed from a loan | 78, then 113 | 3, then 0 |
| from the third set, compounds, formed words and words of the other Dravidian languages | 360 | 0 |
| from the fourth set, words from Persian, Arabic, English, Marathi, Hindi and Sanskrit | 105 | 0 |
| from the fifth set, the words that had been read one by one | 130, then 120 | 1, then 1 |

The three named the wrong base word or the wrong ending, and the list was searched for more of the kind. Of the
fourth set, the 300 pairs that differ most in sound or meaning had been read again before, and two were corrected. In
the third set the 225 compounds that look least like their parts were read again as well, and one was wrong.
Then every compound was compared with the like headwords beside the one that it leads to. Eight led to the
wrong one of two such words and are corrected.

The two of the fifth set named a word that only looks like the part (`cavimarugu` 'to be infatuated' has `maragu` 'to
have a liking for' and not `marugu` 'concealment'; `allanta` 'some' has `alla` 'that', which is no headword, and not
`ala` 'wave'). So all 19,700 links between words of the dictionary were searched for a headword one letter away whose
meaning fits better, and two more were corrected (`pūrṇakumbʰam` has `pūrṇa` 'full' and not `pūrṇam` 'stuffing').

Edge cases checked: the first and last pages, articles across a page break, the two headings of page 471,
the article that DSAL ran into another, all articles without Telugu script, headwords with brackets in
them, numbers inside numbers, homonyms with raised numbers, meanings that consist of examples only, and
every article that only refers to another one.

## Limits

- The Telugu examples were compared with a machine reading and looked at where the two differ, not
  proofread letter by letter.
- The links are the work of Claude Opus 5.6, and no person has checked them.
- A word without a link is not thereby a word without an origin. DEDR has far fewer Telugu words than
  Gwynn and lacks some of the commonest (`manci` 'good', `kaDupu` 'stomach', `nunci` 'from'), and the source
  of many learned Sanskrit words, and of some Persian, Arabic and English ones, is nowhere in Jambu.
- The searches for compounds and formed words go by spelling, so words whose sounds have changed where
  the parts meet can have been missed.
- `tests/test_gwynn_telugu_1991.py` checks the parsing on short articles, because the pages are not in
  the repository.

## Commands

```bash
uv run python data/other/forms/raw_data/gwynn_telugu_1991/import_source.py --pages pages.tar.xz            # dry run
uv run python data/other/forms/raw_data/gwynn_telugu_1991/import_source.py --pages pages.tar.xz --install
uv run python data/other/forms/raw_data/gwynn_telugu_1991/loans.py      # words that only look like a Sanskrit word
uv run python -m pytest -q tests/test_gwynn_telugu_1991.py
```

The importer reads `cldf/forms.csv`, `cldf/edges.csv` and `cldf/form-id-aliases.csv`. In a fresh checkout run
`git lfs pull`, because the first two are in Git LFS, and `python form_source_keys.py`, which writes the third. The
importer uses only the words of DEDR and DBIA in them, so its result does not change when its own rows are in there.

Deferred: the compiled tables in `cldf/` and the browser database, which the next full build and
release will bring up to date.
