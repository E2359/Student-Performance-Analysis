# What does 88% accuracy miss?

**All 15 students who failed.** In a test set of 130 students, a rule that always predicted a pass was right 115 times. It had **88.46% accuracy** and **0% recall for failures**. If the goal is to offer support before a student fails, this rule never tells us whom to help.

[Evaluation code](evaluate.py) · [Tests](test_evaluate.py) · [Data](student_performance.csv) · [Original notebook](student_performance.ipynb)

## [Follow the 130 lights](https://e2359.github.io/portfolio/lights/)

At a cutoff of 10, the ridge model also scores **88.46%**. It catches six failures and raises six false alarms. Drag the cutoff in the [interactive chart](https://e2359.github.io/portfolio/lights/) or expand the comparison below. Coral lights represent students who failed and teal lights represent students who passed.

[![At a cutoff of 10 the model catches six of the 15 failures and raises six false alarms.](https://raw.githubusercontent.com/E2359/portfolio/main/lights/below-10.svg)](https://e2359.github.io/portfolio/lights/?cutoff=10)

<details>
<summary><strong>Compare a cutoff of 12</strong></summary>

[![At a cutoff of 12 the model catches 11 of the 15 failures and raises 41 false alarms.](https://raw.githubusercontent.com/E2359/portfolio/main/lights/below-12.svg)](https://e2359.github.io/portfolio/lights/?cutoff=12)

Raising the cutoff catches five more failures and flags 35 more students who passed.

</details>

For this visualization I used the same 130 test cases as the majority rule. The [chart export](https://github.com/E2359/portfolio/blob/main/lights/build.py) fits a three-feature ridge model on the other 519 rows, selecting its penalty with four-fold cross-validation on those rows. A prediction rounded to one decimal place triggers a flag if it falls strictly below your cutoff. These comparisons are exploratory. A cutoff chosen here would need testing on fresh data.

## Can three features predict a final grade?

This follow-up asks a separate question. How closely can we estimate grades from study time, travel time and past failures alone? The model has no access to earlier grades or absences.

I used the Portuguese language course from the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance). Every one of the 649 records receives a prediction from a model that saw neither that record nor its grade during fitting or tuning.

| Model | Out-of-fold RMSE | Out-of-fold MAE |
| :--- | ---: | ---: |
| Training mean | 3.229 | 2.407 |
| Ridge regression | 2.908 | 2.147 |

Ridge reduced mean absolute error by **0.26 grade points** on the 0–20 scale. Both metrics pool errors across all held-out rows. RMSE gives larger mistakes more weight.

This is a modest gain. An average miss of more than two points still matters near the passing grade of 10. Grade prediction error alone cannot tell us how many failing students a classifier would find.

## Reproduce the analyses

From the repository root, use Python 3 and NumPy. The [script](evaluate.py) reads the bundled CSV and runs independently of the notebook.

```sh
python -m pip install numpy
python evaluate.py
python -m unittest -v test_evaluate
```

The [chart instructions](https://github.com/E2359/portfolio#run-locally) cover the separate 130-case interactive comparison. The two checks in this repository use the following splits.

- **Pass/fail baseline.** On the original 80/20 split (seed 42), the majority label in the training set is a pass, defined as a final grade of at least 10.
- **Grade prediction.** The evaluation uses five shuffled outer folds (seed 2026). Within each training set, four inner folds select the ridge penalty from `0.1, 1, 10, 100, 1000` by minimizing summed squared error. Every fit estimates scaling and the intercept from its own training rows.
- **Validation.** The [tests](test_evaluate.py) check the metrics, fold coverage and whether changing held-out grades can change their own predictions.

These results cover two schools. The model treats adjacent category codes as equally spaced. It has no external validation on a new school or year, and the associations cannot establish that changing study or travel time causes a grade change.

<details>
<summary>Original notebook results and limitations</summary>

The original [notebook](student_performance.ipynb) and [HTML report](student_performance.html?raw=1) explore a broader set of features. The second-period grade (`G2`) has a Pearson correlation of 0.919 with the final grade (`G3`). The models exclude both `G1` and `G2` but include other information such as absences.

These are saved results from a single split before backward feature selection. They use different features and a different evaluation protocol from the three-feature experiment above.

| Model | Root mean squared error | Mean absolute error | R² |
| :--- | ---: | ---: | ---: |
| Training mean | 3.173 | 2.395 | −0.032 |
| Linear regression | 2.862 | 2.156 | 0.160 |
| Ridge | 2.860 | 2.155 | 0.161 |
| Random forest | 2.857 | 2.091 | 0.163 |
| Lasso | 2.807 | 2.082 | 0.192 |
| Elastic Net | 2.799 | 2.083 | 0.196 |

The notebook compares tuning settings on the same test set and performs later feature selection on the full dataset. Treat the rankings as exploratory. A fresh run stops at an undefined `ridge_regression_model` call, and the later selection output references `total_alcohol`, which the current code does not create. The standalone script bypasses those cells.

</details>
