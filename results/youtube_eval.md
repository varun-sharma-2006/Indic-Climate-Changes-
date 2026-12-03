# Evaluation on real YouTube comments

300 comments (100 Hindi, 100 Bengali, 100 romanised) from Hindi and Bengali climate videos. Reference labels: **final**.

## Label distribution

| source | Favour | Against | None |
|---|---|---|---|
| annotator_1 | 103 | 7 | 190 |
| annotator_2 | 94 | 18 | 188 |
| final | 97 | 12 | 191 |
| gemini | 89 | 11 | 200 |
| muril_robust2 | 92 | 27 | 181 |
| muril_tt | 128 | 13 | 159 |

## Agreement

| pair | n | accuracy | Macro F1 | Cohen's kappa |
|---|---|---|---|---|
| annotator_1 vs annotator_2 | 300 | 0.873 | 0.746 | 0.744 |
| gemini vs annotator_1 | 300 | 0.873 | 0.764 | 0.733 |
| gemini vs annotator_2 | 300 | 0.897 | 0.767 | 0.788 |
| gemini vs final | 300 | 0.903 | 0.807 | 0.798 |

## Our models vs the reference labels (final)

| model | all: Macro F1 | accuracy | kappa | Hindi F1 | Bengali F1 | Romanised F1 | Against F1 (all) |
|---|---|---|---|---|---|---|---|
| muril_robust2 | 0.587 | 0.743 | 0.500 | 0.481 | 0.707 | 0.557 | 0.256 |
| muril_tt | 0.567 | 0.723 | 0.471 | 0.574 | 0.647 | 0.426 | 0.240 |
