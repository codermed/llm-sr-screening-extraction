# Changelog

## v1.0.1 (2026-11-30)

Corrections to supplementary extraction metrics. The main results reported in the article (Tables 3–5
and 8, Figure 2) are unchanged.

- **Exact set-based metrics** (precision, recall, F1 and Jaccard of the eight set-based fields, Table S3):
  `tokenize_set()` removed punctuation before splitting a cell into items, which also removed the `;`
  and `,` separators. Each list was therefore compared as a single item, and the metrics measured
  whole-list matches only. Items are now split first and then normalized, with the same separators as
  the BERTScore-based set metrics. The metrics were recomputed from the extraction tables.
- **Temporal Jaccard index** (Table S3): papers with an empty year field received precision, recall and
  F1 under the stated rule (1 if both entries are empty, 0 if one is empty) but no Jaccard value, so the
  Jaccard summaries used n = 323 (Baseline Years) and n = 316 (Target Years). The same rule now applies
  to the Jaccard index, and all metrics use n = 342.
- **Table 5** is reported to three decimals, as Table S3; rounded confidence limits no longer coincide.
- **Figure 2d**: the bars for categorical and Boolean fields show the mean ± one standard error (as
  drawn in v1.0.0); the figure caption in the article now says so.
- Added `scripts/00_recompute_exact_metrics.py`, which reproduces the stored v1.0.0 values exactly when
  run with the v1.0.0 functions, and `data/extraction/paper_index.csv`.

## v1.0.0 (2026-11-25)

First release.
