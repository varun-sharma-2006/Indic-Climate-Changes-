# Evaluation on real YouTube comments

300 comments (100 Hindi, 100 Bengali, 100 romanised) from Hindi and Bengali climate videos. Reference labels: **gemini** (LLM judge, until the human labels are complete).

## Label distribution

| source | Favour | Against | None |
|---|---|---|---|
| gemini | 89 | 11 | 200 |
| muril_robust2 | 92 | 27 | 181 |
| muril_tt | 128 | 13 | 159 |

## Our models vs the reference labels (gemini)

| model | all: Macro F1 | accuracy | kappa | Hindi F1 | Bengali F1 | Romanised F1 | Against F1 (all) |
|---|---|---|---|---|---|---|---|
| muril_robust2 | 0.592 | 0.733 | 0.470 | 0.547 | 0.558 | 0.600 | 0.316 |
| muril_tt | 0.505 | 0.673 | 0.370 | 0.524 | 0.504 | 0.398 | 0.167 |
