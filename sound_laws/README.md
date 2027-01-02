# Sound laws

Ordered sound laws from an old language to its descendants, for the page *Sound laws* of Jambu. The page runs
every law on every old word, in order and without exceptions, compares the outcome with the attested word, and
lists each word that does not come out right, with its reason or as unexplained.

| file | what |
|---|---|
| `indo-aryan.laws` | Old Indo-Aryan to Pali and Prakrit, and on to 39 modern languages, from Pashai, Khowar and Kashmiri to Assamese, Sinhala and Dhivehi, and to the Hindi, Awadhi, Marwari, Gujarati, Punjabi, Marathi and Bengali of older texts: the laws in their order, then the recurring exceptions. Its `%lang` lines name all of them |
| `indo-iranian.laws` | Proto-Indo-Iranian to Old Indo-Aryan and to Proto-Iranian. A noun is compared in the nominative, and a root in the form that the books have chosen |
| `dravidian.laws` | Proto-Dravidian to 22 languages, from Tamil to Brahui, tested on the words that have a number of the Dravidian Etymological Dictionary. Only the root of a word is compared |
| `dravidian-roots.csv` | how the Proto-Dravidian forms are read as roots |
| `munda.laws` | Proto-Munda to 12 languages, from Santali to Gtaʔ |
| `sora-gorum.laws`, `gutob-remo.laws`, `kharia-juang.laws` | the last stretch of `munda.laws` for three pairs of languages, each from its own old form: Proto-Sora-Gorum, Proto-Gutob-Remo and Proto-Kharia-Juang |
| `bodo-garo.laws` | Proto-Bodo-Garo to Garo, A'tong, Koch, Rabha and Kokborok, by the word lists of 53 villages |
| `burushaski.laws` | Proto-Burushaski to the dialects of Hunza, Nager and Yasin, tested on the words of Berger's dictionary (1998) |
| `exceptions.csv` | reasons for single words |
| `old-forms.csv` | the old form that a single word continues, where the headword is another one |
| `entries.csv` | another form of an old word, Old or Middle Indo-Aryan, on which several languages agree, or a reason for the exceptions among all its later words |

The old words are the headwords of the entries. All Proto-Burushaski ones, many of the Proto-Munda ones and some of the
Proto-Dravidian ones are Jambu's own (`data/reconstructions/`), worked out with the same laws from the same words, so
that a good fit proves less there than for Old Indo-Aryan. The Proto-Indo-Iranian ones are published, but scholars worked
them out from the same words, too. Most words of Santali, Mundari, Ho and Korwa stand under a Proto-Kherwarian entry, and
are tested on the Proto-Munda one above it.

Nearly all old forms of `sora-gorum.laws`, `gutob-remo.laws`, `kharia-juang.laws` and `bodo-garo.laws` are Jambu's own,
too. The site runs a law file only when its `src/lib/laws/source.ts` has a line for the family.

`sound_changes/` holds chains of rules for 151 lects, scored by how near they come to the attested words. Here
only an exact outcome counts, a rule may look at nothing but sounds, and whatever is irregular is listed as such. For
the laws of another language those chains are a good beginning.

## How a law is written

    %lang H = mia pkt nia central             groups that a language belongs to, for the third field of a law; its name is
                                              the ID in cldf/languages.csv, that of a dialect the ID in cldf/dialects.csv
    %stage mia | Old to Middle Indo-Aryan | about 600 BCE to 1 CE
    class K = {k g ŋ} ; velars                a class of sounds of your own
    %sound j = glide palatal voiced           what a letter stands for, where that is not the usual thing
    %book Pischel = full title | address of a scan | 199=n148 201=n149        a book that the laws refer to

    ## p-v | p b become v between vowels | pkt | date | reference
    ; dīpa > dīva 'lamp'                      one plain sentence, or examples
    ? loan | p is kept in words from Sanskrit what it usually means if a word does not follow (optional)
    {p b} > v / V _ V                         one or more lines, tried in order at each place of the word

The laws run from the top of the file to the bottom. The third field names the languages or groups that have the
law; `mia -Pk` is Middle Indo-Aryan without Prakrit, and an empty field means all. A line that begins with `# `
is a remark.

- `A > B / X _ Y // P _ Q`: A becomes B between X and Y, but not between P and Q. Several surroundings are
  separated by `|`: `/ V _ V | # _`.
- `∅` is nothing and `#` the edge of the word. `{a b}` is one of these, `{C - m}` any consonant but m, `(C)` a
  consonant that may be missing, `C*` any number of them, `!V` anything but a vowel.
- Classes: V vowel, C consonant, T stop, N nasal, S sibilant, R sonorant, L liquid, G glide, Long, Short.
- `H` is no class but a sound, a laryngeal, and `-` is the end of a root, as in `H > ∅ / C _ -`.
- Properties: `V[long]`, `C[-asp]`, `T[voiced]`, `V[nasal]`, `V[acc]`, also after the arrow: `T1 > T1[voiced]`.
- `{t d} > {ṭ ḍ}` pairs the members in order. A number names a sound: `C1 C1 > C1` makes a double consonant single.
- `rtl:` before a line runs it from the end of the word to its beginning, `repeat:` until nothing changes.

The line `? never` in place of a reason says that no word can fail to follow the law, because it only changes the
notation, such as the one that stops writing the stress. The page then never gives it as the reason for an exception.

After `%irregular` come changes that some words show and others do not. They never apply by themselves. The page
tries them only on a word that does not come out right. Their fields are name, languages, kind, reference and
place: `after b-p`, `before b-p` or `instead of b-p`. A place may name several laws, `after r-flap, r-flap-p`: the
first one that the language has counts. If it has none of them, the order of the whole file decides: `before b-p` is
then before the first law of the language that comes after `b-p` in the file. An exception `instead of b-p` without a
line of its own gives a name and a kind to the words that do not follow `b-p`.

Some changes are the same in several languages and differ only in where they happen or in what becomes of the sound:
Gujarati, Marathi and Bengali lengthen the vowel before a double consonant everywhere, Hindi only before the last syllable.
Each has a law of its own then, with an ID that goes on from that of the first one after a hyphen: `compensatory`,
`compensatory-w`. Laws whose IDs are related in this way count as one change when the site compares two languages, as long
as no language has two of them.

An example `hásta > hātʰ` in the sentence below a name should come out like that in a language of the law, and is best
a word that is attested. An intermediate form may stand between the two.

## References

The fifth field of a law, and of an exception, says where the handbooks describe the change: `Pischel § 199, 201;
Turner § 63`, or `Trumpp p. 13–17` by pages. It means that the book treats this change there. The formula, and the
place of the law among the others, can still be different from what the book says.

A `%book` line gives the full title of each name. If there is a free scan of the book, its address follows, with `{}` where
the page goes, and then the page of the scan on which each paragraph begins: `199=n148`, `p13=n84` for page 13 of the
book, and only the first number of a range. An address without `{}`, such as a DOI, has no pages after it and leads to the
whole work. The page of laws makes these numbers links; one that is not listed is shown as plain text. The title itself
opens at § 1 if its page is given, otherwise at page 1. On archive.org the page is what stands after `/page/` in the
address of the reader. The references so far were looked up by Claude Opus 5.6.

### Where the words do not follow the handbooks

On 2027-01-02 all laws of Old Indo-Aryan and Proto-Dravidian were compared with four authors: Krishnamurti (2003), Masica (1991),
Emeneau (1967 and 1970) and Turner (1975). A change that one of them describes is a law here if more words come out right only
with it ("for") than only without it ("against"). The following changes failed that test, so look at the words before you write
a law for one of them. The words are those of version 49 of the tables.

| change | languages | described in | for : against |
|---|---|---|---|
| a vowel before an old double consonant stays short, as in Punjabi (true of Bhalesi and Bhadrawahi) | Kotgarhi, Kochi, Kiunthali, Jaunsari | Masica p. 197 | 51 : 236 |
| inner long vowels of nouns stay long only under the old accent | Marathi | Turner 1975 p. 74 | 36 : 94 |
| the breath of a first stop moves to the next syllable | West Pahari | Masica p. 204 | 1 : 52 |
| *ḍḍ* becomes *ṛ*, like single *ḍ* | Garhwali, Jaunsari, Kiunthali | Turner 1975 p. 242; Masica p. 194 | 4 : 24 |
| *sm* and *śm* become *mh*, and *ss* is the exception | the modern languages | Masica p. 178 | 1 : 27 |
| inner *h* joins a first voiced stop | Gujarati | Turner 1975 p. 188 | 5 : 14 |
| *ly* becomes *lʰ* | Sindhi | Turner 1975 p. 221 | 4 : 15 |
| a first dental becomes retroflex before *ṭʰ* | Sindhi, Punjabi | Turner 1975 p. 217 | 6 : 9 |
| *m* becomes *v* before the stress | Gujarati | Turner 1975 p. 29 | 3 : 11 |
| all sibilants fall together | Kochi | Masica p. 199 | 1 : 12 |
| the breath of inner aspirates moves to the first consonant | Konkani | Masica p. 204 | 1 : 4 |
| *k* stays before a front vowel and an alveolar | Tamil, Malayalam | Krishnamurti p. 129 | 55 : 105 |
| *ay* in the root becomes *ey*, *ē* or *iy* | Konda, Pengo, Manda, Kui, Kuwi, Kolami, Naikri, Naiki, Parji, Gadaba, Kurux, Malto | Krishnamurti p. 118 | 13 : 85 |
| *c* becomes *k* before *i*, *e* and *o* as well | Kurux, Malto, Brahui | Krishnamurti p. 125–126 | 1 : 37 |
| *mp* becomes *m* (Emeneau p. 80 has *mb*) | Kui, Parji, Gadaba | Krishnamurti p. 168 | 6 : 15 |
| *i* and *ī* become central before *ṯ* | Kodagu | Krishnamurti p. 113 | 1 : 12 |
| *nt* becomes *d* | Parji | Emeneau p. 77 | 0 : 9 |
| *ŋk* becomes *ŋŋ* | Kodagu | Krishnamurti p. 170 | 1 : 8 |
| *i* and *e* become *a* before a retroflex after any consonant (true after *p m c k*) | Kodagu | Emeneau p. 46 | 1 : 8 |

Three laws stand here although the count is against them. In Kannada *p* became *h* and *ẓ* became *ḷ*, but the dictionaries
mostly cite Old Kannada, which has neither change; its words count as older forms. In Gadaba *ṯ* became *y* in as many words as it became
*r*, and most of those with *r* have a counterpart in Telugu.

Where an outcome goes with the single word, no law can give it. *r* before *t* or *d* leaves a retroflex in some words and a dental in
others, which Masica (p. 176) cannot predict, but two modern languages agree about a word in 86% of 1,279 pairs, where chance
would give 51%.

## Roots of Dravidian words

Endings differ from word to word in Dravidian. So the laws are tested on the root alone, which is the first consonant, the
first vowel and the consonant or cluster after it, and on the vowel that follows, because some laws look at it: before *a*,
Telugu has *e* and *o* for *i* and *u*. The site cuts the later words by itself. How it reads the old ones is said in
`dravidian-roots.csv`:

| column | what |
|---|---|
| `Entry` | the entry, as in `cldf/forms.csv` |
| `Form` | its Proto-Dravidian form. If the entry gets another one, the row no longer counts, and the site's build names it |
| `Root` | the root in the spelling of the laws, with a voiced first consonant or an *ś* where the words speak for one |
| `Next` | the vowels that the words have after it, the usual one first; `0` stands for none. Empty if the root ends in its vowel |

A form without a row is read by the site itself. Most of these are reconstructions of one branch, such as Proto-South
Dravidian I, which stand in Starostin's notation: between vowels *g* and *k* mean *k* and *kk*, and capital letters and
brackets leave a sound open. The site reads such a form as the Proto-Dravidian root that it would come from, *\*bamb-* as
*bamp* and *\*aṟ-* as *aṯ*, and runs all laws on it. Where there are several ways to read it, it takes the one with which the
laws give a word of the most languages. If that is the wrong one, a row here corrects it. An entry is not tested if it has a
cited word at its head, or a form without a vowel of its own (*\*mVk-*).

The laws of a stage called `cut`, the last one, only leave out what is not compared: in `dravidian.laws` all that comes after
the root, in `burushaski.laws` the hyphen that stands for a prefix or an ending, and in `indo-iranian.laws` the one after a
root. They are no sound changes, so the pages of words do not name them among the laws that changed a word.

## Another language

A new language of a family needs three things: a `%lang` line, the laws, of which it shares many with its sisters
already, and one line in `src/lib/laws/source.ts` of the site, which says how the dictionaries write its verbs. From
which old ending a word continues, the page sees from the laws themselves.

## Reasons for exceptions

The outcome for each word is worked out anew every time and stored nowhere. For a word that does not follow, the
page looks for the smallest account by itself: one or two laws that it breaks, or one or two recurring exceptions.
`exceptions.csv` holds the reasons that somebody has given, which count more:

| column | what |
|---|---|
| `Form_ID` | the word, as in `cldf/forms.csv` |
| `Law` | the laws that it does not follow, separated by `;` (may be empty) |
| `Kind` | `loan`, `analogy`, `affix` (another stem or suffix), `dialect`, `sporadic` (irregular change), `older` (an old variant), `expressive` (it imitates a sound or a movement), `etymology` (another word or stem), `spelling` or `data` (an error) |
| `Note` | the reason in a few words |
| `By`, `Date` | who gave it, and when. The key of a version of Claude in `cldf/sources.bib`, such as `claude-opus-5-6`, marks a suggestion that nobody has judged yet |

A word that turns out to be a loan is better marked as one in the dictionary itself: loans are not tested.

## Old forms of single words

A dictionary gives one form of an old word, a verb in the 3rd person singular: *karṓti*. A modern verb stands there in the
infinitive, which goes back to a noun made from the old verb. The site runs the laws on both, *cálati* > Hindi *cale* and
*calanaka-* > *calnā*. The verb is regular if one of them comes out, because either may have taken its stem from the other.

What descends from another form is tested from that one. Mostly the site finds it by itself from the ending of the later
word, as Pali *calita* from *calita-*. `old-forms.csv` names the form where no rule can find it, as for the participle
*naṣṭa-* beside *náśyati*, the gerund *kr̩tvā* or the causative *kārayati*, with its long vowel, beside *karṓti*. Then the word
is tested from this form and no other.

| column | what |
|---|---|
| `Form_ID` | the later word, as in `cldf/forms.csv` |
| `Old_Form` | the old form that it continues, spelled like the headwords of the tables. A modern word with an old *-ka-* gets its form with it: *naṣṭaka* for Lahnda *naṭṭʰā* |
| `Name` | what it is: `past participle`, `gerund`, `passive`, `verbal noun of the causative` |
| `By`, `Date` | as in `exceptions.csv` |

## What several later words say about their old word

Some words are irregular in most languages, and in the same way. Hindi *bigaṛnā*, Nepali *bigranu* and five others
cannot come from *vigʰaṭatē* but would all be regular from *\*viggaṭatē*. `entries.csv` names such a form, so that the
site can say of each of these words that it is regular from there. They stay exceptions, because the form itself does not
follow from the headword. Where Pali or Prakrit has the other form, no row is needed: the site tries the Pali and Prakrit words of
the same entry by itself.

| column | what |
|---|---|
| `Entry` | the entry, as in `cldf/forms.csv`: the number of Turner's dictionary |
| `Old_Form` | the other form, without an asterisk, in the spelling of the headwords, with *e* and *o* short before two consonants. Empty if the row only gives a reason |
| `Stage` | `OIA` if the form can be Old Indo-Aryan: one that a text or a lexicon has, or one with another vowel or suffix. `MIA` if it has what only Middle Indo-Aryan has, such as a double consonant from two different ones, *cʰ* from *kṣ*, or two syllables drawn together |
| `Change` | how the form differs from the headword, in a few words |
| `Attested` | where a text or a dictionary has the form, if one does: *Prakrit paccʰuttāva (Sheth p. 511)*. It may have another ending there, a short vowel before two consonants, or what Prakrit leaves of a consonant between vowels. Sheth's pages are those of the second edition. Empty if the form is reconstructed, and only then does the site put an asterisk before it |
| `Kind`, `Note` | a reason for all exceptions below this entry that have no other, as in `exceptions.csv`: the numbers from 11 to 99, which have influenced each other, or words that imitate a sound. Empty if the row only gives a form |
| `By`, `Date` | as in `exceptions.csv` |

On 2027-01-02 all of Turner's headwords that have words in three or more modern languages were tested, 6,308 of them (Lahnda and
Saraiki count as one language). 3,295 hold: at most two modern languages have no word that comes from the headword by the laws. Of
the others 332 are explained by a Pali or Prakrit word, and 659 have a form here. A form had to pass four tests, and so should a new one:

1. At least three languages have words that only this form explains, neither the headword nor a Pali or Prakrit word. Two of them are
   modern, and they belong to two regions, or else three are modern. Two languages are enough for a form that is attested, or that
   Turner himself gives beside his headword.
2. The change is known from other words.
3. The meaning is the same.
4. The form is Old Indo-Aryan where the words need that. Sindhi and Lahnda keep *tr* and *dr*, and Punjabi, like them, keeps a long
   vowel before two consonants apart from a short one, so *-tt-* or a shortened vowel cannot be the source of such words.

For the rest no single form was found. Where the reason is known, the row has it in place of a form. If a whole group of headwords
fails in the same way, look at the law first.

Kashmiri, Shina and Khowar had no part in this. Where only one of the two forms gives their word, it is the headword 93 times and the
form here 32 times, which suggests that most of these changes belong to the languages of the plains alone.

## Trying a change

On the page itself a law can be changed, moved or written, and its effect shows at once. *Copy the changes* gives
them in the form of these files. In a checkout of the site, `node scripts/build_laws.mjs ../data/sound_laws
.dbwork/site.db static/laws` runs the files of this folder on all words, stops at a law that it cannot read, and
says how many words of each language are regular. The site takes them from the data commit that it is built from.
