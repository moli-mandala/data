# Origins shared between the Munda dictionaries

`words.csv` says for each of 3,005 Munda words what was decided about its origin in January 2027.

- **The first 2,151** come from all lists. 2,120 of them had no origin in Jambu although another dictionary of the
  same language has the same word under one. The other 31 came up beside them. The review counts three words more,
  which a list gave twice for one village and which are one word each now.
- **The last 854** are open words of Campbell's Santali dictionary of 1899 (`CSED`) beside the same words in the last
  volume of Bodding's (1936, `BSDV5`). 712 have the origin of Bodding's word now, and 142 stay open.

| column | |
|---|---|
| `Form_ID`, `Language`, `Word`, `Gloss`, `Source` | the word without an origin |
| `Other_ID`, `Other_Word`, `Other_Gloss`, `Other_Source` | the same word in the other dictionary |
| `Decision` | `taken over`, `linked by hand`, `corrected` or `left out: ` with the reason |
| `Origin` | the kind of link, the etymon or source word, and the source of the etymology |

The links themselves stand in the link files of the words' own sources, `data/other/forms/etymologies/`.
Their source is that of the etymology, followed by `claude-opus-5-6`, the version of Claude that compared the words.
Nothing is generated from this table. `tests/test_shared_origins.py` compares it with the links.

The reviews are `source_checklists/20270101-shared-origins-review.md` and, for Campbell's words,
`source_checklists/20270102-bodding-santal-5-review.md`.
