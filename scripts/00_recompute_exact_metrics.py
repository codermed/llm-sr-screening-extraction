"""Exact set-based metrics and temporal Jaccard index, recomputed from the extraction tables.

Corrections in v1.0.1 (see CHANGELOG.md):
  * set-based fields: cells are split into items before the items are normalized. In v1.0.0,
    punctuation (including the ";" and "," separators) was removed first, so each list was
    compared as a single item and the exact metrics measured whole-list matches only;
  * temporal fields: papers with an empty year field now also get a Jaccard value (1 if both
    entries are empty, 0 if one is empty), as for precision, recall and F1.

The script reruns these exact metrics with Libs/LR/LLMInsightsEvaluator.py on
data/extraction/human_extraction.csv and llm_extraction.csv (342 analysed papers), with the
cleaning settings of the original evaluation, and compares them with the stored per-paper scores.
With --write it replaces them in insights_extraction_detailed.csv and updates the matching rows
of insights_extraction_summary.csv. All other stored metrics (BERTScore, cosine similarity,
temporal precision/recall/F1, categorical and Boolean matches) are not affected and are kept.

No model is called and the text-similarity models are not loaded. Requires nltk with the WordNet
and stopwords data (requirements-full.txt).

Usage:
  python scripts/00_recompute_exact_metrics.py            # check the stored files
  python scripts/00_recompute_exact_metrics.py --write    # update them
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Libs.LR.LLMInsightsEvaluator import LLMInsightsEvaluator, _ensure_nltk_data  # noqa: E402

EXTRACTION = ROOT / 'data' / 'extraction'
SET_FIELDS = ['LULC Classes', 'Scenarios', 'Analysis Methods', 'Predictors', 'Data Sources',
              'Tools/Soft Used', 'Validation Methods', 'Validation Data Sources']
TEMPORAL_FIELDS = ['Baseline Years', 'Target Years']
EXACT_METRICS = ['jaccard', 'precision', 'recall', 'f1', 'dice', 'overlap', 'tversky', 'size_hum',
                 'size_llm', 'size_intersection', 'size_union', 'hum_only', 'llm_only']
# Cleaning settings of the original evaluation (02_evaluation_and_plots_NationalLULC.ipynb)
CLEAN_PLAN = {
    'temporal': {'strip_parentheses': True, 'expand_ranges': False, 'min_year': 1800, 'max_year': 2100,
                 'join_with': '; ', 'sort_unique': True},
    'set_based': {'separators': [',', ';', '/', ' and ', ' & ', '、', '，', '|'], 'strip_parentheses': True,
                  'lower': True, 'lemmatize': True, 'dedupe': True, 'sort': False, 'join_with': '; ',
                  'synonym_map': None, 'ignore_tokens': ['model', 'models', 'framework', 'approach']},
}


def doi(series):
    return series.astype(str).str.strip().str.lower()


def load_tables():
    """The 342 analysed papers, indexed by Paper_Index (the row number of the stored scores)."""
    hum = pd.read_csv(EXTRACTION / 'human_extraction.csv')
    llm = pd.read_csv(EXTRACTION / 'llm_extraction.csv')
    excluded = set(doi(pd.read_csv(EXTRACTION / 'excluded_papers.csv')['doi']))
    index = pd.read_csv(EXTRACTION / 'paper_index.csv')
    index_map = dict(zip(doi(index['DOI']), index['Paper_Index']))
    assert (doi(hum['DOI']).values == doi(llm['DOI']).values).all(), 'tables are not row-aligned'
    keep = ~doi(hum['DOI']).isin(excluded)
    hum, llm = hum[keep].copy(), llm[keep].copy()
    paper_index = doi(hum['DOI']).map(index_map)
    assert paper_index.notna().all() and len(hum) == 342
    hum.index = llm.index = paper_index.astype(int).values
    return hum.sort_index(), llm.sort_index()


def exact_evaluator(hum, llm):
    """Evaluator for the exact metrics only (no sentence-transformers or BERTScore models)."""
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    _ensure_nltk_data()
    ev = LLMInsightsEvaluator.__new__(LLMInsightsEvaluator)
    ev.df_hum, ev.df_llm, ev.synonym_map = hum, llm, {}
    ev.column_types = {'set_based': SET_FIELDS, 'free_text': [], 'categorical': [],
                       'temporal': TEMPORAL_FIELDS, 'boolean': []}
    ev.valid_columns = set(SET_FIELDS + TEMPORAL_FIELDS)
    ev.lemmatizer, ev.stop_words = WordNetLemmatizer(), set(stopwords.words('english'))
    ev.tversky_alpha = ev.tversky_beta = 0.5
    ev.set_use_semantics, ev.set_semantic_mode = False, 'none'
    ev.set_separators = (',', ';', '/', ' and ', ' & ', '、', '，', '|')
    ev.temporal_tolerance = 0
    ev.clean_selected_columns(categories=('temporal', 'set_based'), config=CLEAN_PLAN, in_place=True)
    return ev


def recompute():
    """Per-paper exact metrics; for temporal fields only the Jaccard index is replaced."""
    ev = exact_evaluator(*load_tables())
    rows, columns = [], {}
    for field in SET_FIELDS + TEMPORAL_FIELDS:
        results = ev.evaluate_column(field)
        metrics = EXACT_METRICS if field in SET_FIELDS else ['jaccard']
        columns[field] = metrics
        for paper, res in zip(ev.df_hum.index, results):
            rows.append({'Paper_Index': int(paper), 'Column': field, **{m: res.get(m, np.nan) for m in metrics}})
    return ev, pd.DataFrame(rows), columns


def summary_row(ev, values, template):
    """Summary statistics of one metric, computed as in LLMInsightsEvaluator.evaluate_all."""
    s = pd.Series(values, dtype=float)
    df = s.to_frame('m')
    stats = ev.calculate_statistical_metrics(df, 'm')
    dist = ev.calculate_performance_distribution(df, 'm')
    ci = stats.get('confidence_interval_95', (np.nan, np.nan))
    row = template.copy()
    row.update({
        'Mean': s.mean(), 'Std_Dev': s.std(), 'Median': s.median(), 'Min': s.min(), 'Max': s.max(),
        'Q1': s.quantile(0.25), 'Q3': s.quantile(0.75), 'CI95_Low': ci[0], 'CI95_High': ci[1],
        'Variance': stats.get('variance', np.nan), 'CV': stats.get('coefficient_variation', np.nan),
        'Skewness': stats.get('skewness', np.nan), 'Kurtosis': stats.get('kurtosis', np.nan),
        'Pct_Excellent': dist.get('pct_excellent', np.nan), 'Pct_Good': dist.get('pct_good', np.nan),
        'Pct_Fair': dist.get('pct_fair', np.nan), 'Pct_Poor': dist.get('pct_poor', np.nan),
        'Consistency_Score': dist.get('consistency_score', np.nan), 'Worst_Case': dist.get('worst_case', np.nan),
        'Best_Case': dist.get('best_case', np.nan), 'IQR': dist.get('iqr', np.nan),
    })
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--write', action='store_true', help='update the stored per-paper scores and summary')
    args = ap.parse_args()

    detailed_csv = EXTRACTION / 'insights_extraction_detailed.csv'
    summary_csv = EXTRACTION / 'insights_extraction_summary.csv'
    detailed = pd.read_csv(detailed_csv, index_col=0)
    summary = pd.read_csv(summary_csv, index_col=0)
    ev, new, columns = recompute()

    changed = 0
    for field, metrics in columns.items():
        rows = detailed['Column'] == field
        stored = detailed.loc[rows].set_index('Paper_Index')
        fresh = new[new['Column'] == field].set_index('Paper_Index').reindex(stored.index)
        for m in metrics:
            a, b = stored[m].to_numpy(dtype=float), fresh[m].to_numpy(dtype=float)
            same = (np.isnan(a) & np.isnan(b)) | np.isclose(a, b, rtol=0, atol=1e-12)
            changed += int((~same).sum())
            if args.write:
                detailed.loc[rows, m] = fresh[m].to_numpy()
                srow = (summary['Column'] == field) & (summary['Metric'] == m)
                assert srow.sum() == 1, (field, m)
                template = summary.loc[srow].iloc[0].to_dict()
                summary.loc[srow, :] = pd.DataFrame([summary_row(ev, fresh[m].to_numpy(), template)],
                                                    index=summary.index[srow])[summary.columns].values
    print(f'Per-paper values that differ from the stored files: {changed}')
    if args.write:
        detailed.to_csv(detailed_csv, lineterminator='\n')
        summary.to_csv(summary_csv, lineterminator='\n')
        print(f'Updated {detailed_csv.relative_to(ROOT)} and {summary_csv.relative_to(ROOT)}')
    elif changed:
        sys.exit(1)


if __name__ == '__main__':
    main()
