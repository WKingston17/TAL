# Results

Seeds: [0, 1, 2]. Test set = 20 % of the rows. Mean ± standard deviation over seeds.

## deduplicated, then split

| Model | Stop words removed | Accuracy | Macro F1 | Test texts also in train |
|---|---|---|---|---|
| complement_nb | no | 0.694 ± 0.005 | 0.687 ± 0.005 | 0.0% |
| linear_svm | no | 0.710 ± 0.006 | 0.700 ± 0.003 | 0.0% |
| logistic_regression | no | 0.720 ± 0.002 | 0.709 ± 0.002 | 0.0% |
| random_forest | no | 0.669 ± 0.004 | 0.617 ± 0.006 | 0.0% |
| complement_nb | yes | 0.686 ± 0.003 | 0.678 ± 0.003 | 0.0% |
| linear_svm | yes | 0.699 ± 0.007 | 0.689 ± 0.003 | 0.0% |
| logistic_regression | yes | 0.711 ± 0.003 | 0.698 ± 0.002 | 0.0% |
| random_forest | yes | 0.671 ± 0.002 | 0.633 ± 0.002 | 0.0% |

## random split of rows (as in the notebooks)

| Model | Stop words removed | Accuracy | Macro F1 | Test texts also in train |
|---|---|---|---|---|
| complement_nb | no | 0.791 ± 0.005 | 0.784 ± 0.005 | 76.1% |
| linear_svm | no | 0.901 ± 0.002 | 0.895 ± 0.003 | 76.1% |
| logistic_regression | no | 0.898 ± 0.004 | 0.892 ± 0.004 | 76.1% |
| random_forest | no | 0.909 ± 0.002 | 0.899 ± 0.003 | 76.1% |
| complement_nb | yes | 0.780 ± 0.002 | 0.771 ± 0.003 | 76.1% |
| linear_svm | yes | 0.882 ± 0.001 | 0.875 ± 0.002 | 76.1% |
| logistic_regression | yes | 0.879 ± 0.002 | 0.872 ± 0.001 | 76.1% |
| random_forest | yes | 0.912 ± 0.001 | 0.903 ± 0.001 | 76.1% |
