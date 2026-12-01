# Handling class imbalance: Logistic Regression on translate-train data

Macro F1 on the 555-example test set of each language; 'Against F1' is the minority class.

| features      | strategy      | train rows (F/A/N)   |   F1 en |   F1 hi |   F1 bn |   Against F1 (hi) |   Against F1 (bn) |
|:--------------|:--------------|:---------------------|--------:|--------:|--------:|------------------:|------------------:|
| TF-IDF        | none          | 8775/1782/3051       |   0.594 |   0.529 |   0.549 |             0.336 |             0.355 |
| TF-IDF        | class weights | 8775/1782/3051       |   0.614 |   0.592 |   0.583 |             0.500 |             0.449 |
| TF-IDF        | oversample    | 8775/8775/8775       |   0.600 |   0.571 |   0.563 |             0.449 |             0.406 |
| TF-IDF        | undersample   | 1782/1782/1782       |   0.568 |   0.566 |   0.536 |             0.473 |             0.432 |
| TF-IDF        | SMOTE         | 8775/8775/8775       |   0.596 |   0.579 |   0.559 |             0.460 |             0.394 |
| MuRIL vectors | none          | 8775/1782/3051       |   0.604 |   0.611 |   0.547 |             0.522 |             0.386 |
| MuRIL vectors | class weights | 8775/1782/3051       |   0.561 |   0.561 |   0.556 |             0.463 |             0.440 |
| MuRIL vectors | oversample    | 8775/8775/8775       |   0.567 |   0.552 |   0.555 |             0.448 |             0.441 |
| MuRIL vectors | undersample   | 1782/1782/1782       |   0.556 |   0.544 |   0.534 |             0.445 |             0.440 |
| MuRIL vectors | SMOTE         | 8775/8775/8775       |   0.565 |   0.555 |   0.538 |             0.450 |             0.416 |
