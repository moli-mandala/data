# Stampe's "Munda Etyma": cognate sets that link Munda words

David Stampe, *Munda Etyma*, file `STAMPE-DM--MP.NEW.84` of 20 June 1985, in the *Munda Lexical Archive* of Donegan and Stampe. It joins the cognate sets of Pinnow 1959 and Munda 1968 and adds words from later field notes. `LICENSE` has the terms printed at its end, which allow reuse under the same terms.

The archive's site is offline. The file is read from its reprint in `IndianLexicon.pdf` (<https://lakshminarayanlenasia.com/articles/IndianLexicon.pdf>, SHA-256 `b78a33a4c42f88852c299cabd3807c71a2014d6efd8051ff8c9ccedea99304f0`), pp. 2713–2933, without OCR. Pages 2933–3153 have the same text again.

Its own words are not installed. They are evidence for linking the words that Jambu has from other sources.

| File | Content |
|---|---|
| `etyma.txt` | the text of the file, with the page numbers of the PDF |
| `read_sets.py` | cuts the text out of the PDF, and reads it as sets with a meaning, words and the set numbers of Pinnow and Munda |
| `sets.tsv` | what each set stands for in Jambu, decided by hand |
| `link.py` | finds Jambu's words in the sets and writes the links |
| `not_linked.tsv` | eight words that the rules would link wrongly |

## What a set stands for

`sets.tsv` has one row for each of the 1,184 sets, in the order of the file, and one for each of 84 sets of Pinnow that Stampe does not name.

- `Numbers`: `V` and `K` are Pinnow's vowel and consonant sets, `p.` is a page of Munda's thesis, as Stampe gives it.
- `Proto_Munda`: the etymon. `m…` is a form of Rau 2019, `pinnow-…` an entry of this package. `-` means that the set gets none.
- `Proto_Kherwarian`: the forms of Munda 1968 that belong to the set. They get the etymon as their parent, except those in brackets, which are another word.
- `Leave_Out`: words that stand in the set but do not belong to it, as `language` or `language:word`.
- `Remark`: the reason, when a set gets no etymon or loses a word.

| Etymon | Stampe's sets | Pinnow's other sets |
|---|---:|---:|
| Proto-Munda level, with a Proto-Kherwarian form below it | 266 | 1 |
| Proto-Munda level only | 105 | 68 |
| Proto-Kherwarian form only | 697 | |
| None: loans, sound words, words that hardly belong together, words of one language | 116 | 15 |

At the Proto-Munda level, 133 sets stand for one of 113 forms of Rau 2019. The other 307 have no reconstruction in Jambu's sources and stand for the 260 entries `pinnow-…` in `data/other/params/20261231-munda-etyma.csv`. A cited word heads such an entry, as in DEDR: the Kharia word where there is one, since Kharia is attested in most sets. The tag `not-reconstructed` says that the head is not a proto-form. The same file has two Proto-Kherwarian forms of Munda 1968 that SEAlang's copy of the thesis lacks, `stampe-352` and `stampe-734`.

## When a word is linked

`link.py` looks at every Munda word that has no etymon from its own source, except those with the tag `loanword`. A word gets the etymon of a set that cites it, which means:

1. **Pinnow's set.** The word is from Pinnow 1959 and has the number of the set.
2. **Same word.** The set cites a word of the same language with the same letters and a meaning in common. What sources write differently does not count: vowel length, accents, glottal closure, final voicing, *ɛ ɔ ə* for *e o a*, and IPA for Indological letters. A Sora noun may lack its suffix *-ən*.
3. **Same word, loosely.** As before, but retroflexion, aspiration and the place of nasals do not count either. Words of one or two letters are excluded.
4. **Sister language.** A word of a Kherwarian language matches the word that a set cites from another Kherwarian language, as in 2. These languages are close to each other; outside Kherwarian this is never done.

The cited words are those of Stampe, of Pinnow's and Munda's sets, and those that Rau 2019 cites for his forms. Two meanings have something in common when they share a word that says something, or two words that dictionaries use for the same thing (`SYNONYMS`). When a word fits two etyma about equally well, it is not linked.

| | Words |
|---|---:|
| Same word | 7,932 |
| Sister language | 3,102 |
| Pinnow's set | 1,801 |
| Same word, loosely | 985 |
| **All** | **13,820** |

The links are in the etymology sidecars of the words' sources, with the set in `Source` and the cited word in `Notes`. `source_checklists/20261231-munda-etyma.md` says how they were checked.

## Rebuild

`link.py` reads the tables of a finished build. It replaces the sidecar rows that it wrote itself (their note starts with `munda_etyma_1985:`) and leaves all others alone. Run it again after adding a Munda source or changing `sets.tsv`:

```sh
make forms
uv run python data/other/forms/raw_data/munda_etyma_1985/link.py cldf data/form-identities.csv
make forms
```

`python3 -I read_sets.py IndianLexicon.pdf` writes `etyma.txt` again.
