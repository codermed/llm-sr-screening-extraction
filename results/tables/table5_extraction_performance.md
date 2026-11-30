**Table 5. Agreement between LLM and human extraction by field**

| Field type | Field | Metric | n | Mean ± SD | 95% CI | Median [IQR] |
|---|---|---|---|---|---|---|
| Categorical | Country | Exact match | 342 | 0.775 ± 0.418 | 0.730–0.819 | 1.000 [1.000–1.000] |
| Categorical | Income Group | Exact match | 342 | 0.857 ± 0.351 | 0.819–0.894 | 1.000 [1.000–1.000] |
| Categorical | Global | Exact match | 342 | 0.892 ± 0.311 | 0.859–0.925 | 1.000 [1.000–1.000] |
| Boolean | Population as Predictor? | Exact match | 342 | 0.781 ± 0.414 | 0.737–0.825 | 1.000 [1.000–1.000] |
| Boolean | Validation? | Exact match | 342 | 0.848 ± 0.360 | 0.810–0.886 | 1.000 [1.000–1.000] |
| Temporal | Baseline Years | Precision | 342 | 0.865 ± 0.313 | 0.832–0.898 | 1.000 [1.000–1.000] |
| Temporal | Baseline Years | Recall | 342 | 0.807 ± 0.349 | 0.769–0.844 | 1.000 [0.751–1.000] |
| Temporal | Baseline Years | F1 | 342 | 0.776 ± 0.352 | 0.738–0.813 | 1.000 [0.667–1.000] |
| Temporal | Target Years | Precision | 342 | 0.925 ± 0.247 | 0.898–0.951 | 1.000 [1.000–1.000] |
| Temporal | Target Years | Recall | 342 | 0.874 ± 0.302 | 0.842–0.906 | 1.000 [1.000–1.000] |
| Temporal | Target Years | F1 | 342 | 0.850 ± 0.312 | 0.816–0.883 | 1.000 [1.000–1.000] |
| Set-based | LULC Classes | BERT-F1 (whole set) | 342 | 0.940 ± 0.061 | 0.933–0.946 | 0.954 [0.902–1.000] |
| Set-based | LULC Classes | BERT-F1 (pairwise) | 342 | 0.887 ± 0.177 | 0.868–0.906 | 1.000 [0.846–1.000] |
| Set-based | Scenarios | BERT-F1 (whole set) | 342 | 0.923 ± 0.068 | 0.916–0.931 | 0.923 [0.866–1.000] |
| Set-based | Scenarios | BERT-F1 (pairwise) | 342 | 0.910 ± 0.162 | 0.893–0.928 | 1.000 [0.857–1.000] |
| Set-based | Analysis Methods | BERT-F1 (whole set) | 342 | 0.891 ± 0.034 | 0.887–0.894 | 0.888 [0.867–0.914] |
| Set-based | Analysis Methods | BERT-F1 (pairwise) | 342 | 0.804 ± 0.158 | 0.787–0.821 | 0.833 [0.667–0.909] |
| Set-based | Predictors | BERT-F1 (whole set) | 342 | 0.895 ± 0.054 | 0.889–0.901 | 0.897 [0.857–0.934] |
| Set-based | Predictors | BERT-F1 (pairwise) | 342 | 0.828 ± 0.198 | 0.807–0.849 | 0.889 [0.750–1.000] |
| Set-based | Data Sources | BERT-F1 (whole set) | 342 | 0.879 ± 0.042 | 0.874–0.883 | 0.878 [0.851–0.904] |
| Set-based | Data Sources | BERT-F1 (pairwise) | 342 | 0.829 ± 0.150 | 0.813–0.845 | 0.857 [0.750–0.933] |
| Set-based | Tools/Software Used | BERT-F1 (whole set) | 342 | 0.903 ± 0.059 | 0.896–0.909 | 0.897 [0.860–0.944] |
| Set-based | Tools/Software Used | BERT-F1 (pairwise) | 342 | 0.787 ± 0.212 | 0.764–0.809 | 0.800 [0.667–1.000] |
| Set-based | Validation Methods | BERT-F1 (whole set) | 342 | 0.896 ± 0.066 | 0.889–0.903 | 0.892 [0.845–0.940] |
| Set-based | Validation Methods | BERT-F1 (pairwise) | 342 | 0.807 ± 0.205 | 0.785–0.829 | 0.857 [0.667–1.000] |
| Set-based | Validation Data Sources | BERT-F1 (whole set) | 342 | 0.899 ± 0.068 | 0.892–0.906 | 0.892 [0.842–0.954] |
| Set-based | Validation Data Sources | BERT-F1 (pairwise) | 342 | 0.844 ± 0.193 | 0.824–0.865 | 1.000 [0.667–1.000] |
| Narrative | Objective | BERT-F1 | 342 | 0.918 ± 0.034 | 0.915–0.922 | 0.916 [0.894–0.941] |
| Narrative | Objective | Cosine similarity | 342 | 0.867 ± 0.096 | 0.857–0.878 | 0.885 [0.811–0.942] |
| Narrative | Simulation Method Advantages | BERT-F1 | 342 | 0.869 ± 0.039 | 0.864–0.873 | 0.865 [0.848–0.887] |
| Narrative | Simulation Method Advantages | Cosine similarity | 342 | 0.608 ± 0.225 | 0.584–0.632 | 0.647 [0.485–0.760] |
| Narrative | Key Findings | BERT-F1 | 342 | 0.866 ± 0.028 | 0.863–0.869 | 0.864 [0.846–0.884] |
| Narrative | Key Findings | Cosine similarity | 342 | 0.811 ± 0.102 | 0.800–0.822 | 0.824 [0.766–0.888] |
| Narrative | Implications | BERT-F1 | 342 | 0.872 ± 0.022 | 0.869–0.874 | 0.870 [0.856–0.886] |
| Narrative | Implications | Cosine similarity | 342 | 0.741 ± 0.114 | 0.729–0.753 | 0.763 [0.667–0.825] |
| Narrative | Limitations | BERT-F1 | 342 | 0.865 ± 0.031 | 0.862–0.869 | 0.863 [0.844–0.883] |
| Narrative | Limitations | Cosine similarity | 342 | 0.657 ± 0.196 | 0.636–0.677 | 0.702 [0.555–0.792] |
| Narrative | Future Directions | BERT-F1 | 342 | 0.873 ± 0.038 | 0.869–0.877 | 0.871 [0.849–0.891] |
| Narrative | Future Directions | Cosine similarity | 342 | 0.653 ± 0.217 | 0.630–0.676 | 0.702 [0.582–0.785] |
| Narrative | Scalability | BERT-F1 | 342 | 0.874 ± 0.051 | 0.869–0.879 | 0.870 [0.844–0.895] |
| Narrative | Scalability | Cosine similarity | 342 | 0.507 ± 0.270 | 0.478–0.536 | 0.525 [0.333–0.681] |
| Narrative | Novelty | BERT-F1 | 342 | 0.877 ± 0.022 | 0.875–0.879 | 0.877 [0.862–0.891] |
| Narrative | Novelty | Cosine similarity | 342 | 0.742 ± 0.123 | 0.729–0.755 | 0.757 [0.683–0.825] |

n = 342 analysed papers (345 attempted; two refusals and one unusable output excluded). SD: spread across papers. 95% CI: t-based interval for the mean. The extraction was run once per paper, so run-to-run variability is not available. Comparisons with two empty sets score 1 and with one empty set score 0.
