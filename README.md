# Predicting final grades without earlier grades

**A rule that predicted every student would pass got 88.46% accuracy and missed all 15 students who failed.** The test set contained 115 passes and 15 failures. If the goal is to identify students who might need support, the most important number here is the rule’s 0% recall for failures.

[Explore the notebook](student_performance.ipynb) · [View the data](student_performance.csv) · [Download the HTML report](student_performance.html?raw=1)

## How much can the other features tell us?

The [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance) contains information about students at two Portuguese secondary schools. This analysis uses 649 records from the Portuguese language course. The second-period grade (`G2`) has a Pearson correlation of **0.919** with the final grade (`G3`).

To see how much predictive information remains without earlier marks, the regression models exclude both `G1` and `G2`. They use features including study time, past failures and absences. The table shows the notebook’s saved results for the same 80/20 split, before backward feature selection. Lower errors are better. Both error measures use grade points on a 0–20 scale.

| Model | Root mean squared error | Mean absolute error | R² |
| :--- | ---: | ---: | ---: |
| Training mean | 3.173 | 2.395 | −0.032 |
| Linear regression | 2.862 | 2.156 | 0.160 |
| Ridge | 2.860 | 2.155 | 0.161 |
| Random forest | 2.857 | 2.091 | 0.163 |
| Lasso | 2.807 | 2.082 | 0.192 |
| Elastic Net | 2.799 | 2.083 | 0.196 |

Elastic Net reduced root mean squared error by about **0.37 grade points** compared with predicting the training mean. Its mean absolute error was still about two points. A prediction that far off near the passing threshold of 10 can put a student on the wrong side of the cutoff.

## Check the baselines

The following check needs only Python 3 and NumPy. From the repository root, run `python -m pip install numpy`, start `python` and paste this block. It reads the included CSV in its original order and reproduces the split without downloading data.

```python
from csv import DictReader
from math import ceil
import numpy as np

with open("student_performance.csv", newline="", encoding="utf-8-sig") as f:
    grades = np.array([[int(r["G2"]), int(r["G3"])] for r in DictReader(f)])

# Mirror train_test_split(test_size=0.2, random_state=42) on the original row order.
order = np.random.RandomState(42).permutation(len(grades))
test, train = np.split(grades[order, 1], [ceil(0.2 * len(grades))])
predict_pass = (train >= 10).mean() > 0.5
accuracy = ((test >= 10) == predict_pass).mean()
rmse = np.sqrt(np.mean((test - train.mean()) ** 2))

assert predict_pass
print(f"{len(grades)} records, G2/G3 correlation {np.corrcoef(grades.T)[0, 1]:.3f}")
print(f"{len(test)} test cases, {(test < 10).sum()} failures, {accuracy:.2%} accuracy")
print(f"Mean baseline RMSE {rmse:.4f}")
```

Expected output

```text
649 records, G2/G3 correlation 0.919
130 test cases, 15 failures, 88.46% accuracy
Mean baseline RMSE 3.1726
```

## What the results support

- The pass/fail baseline ignores all predictors. Before training a classifier that uses them, remove `G3` from the input columns because it defines the pass/fail label. Evaluate recall for failures separately from grade prediction error.
- The notebook compares tuning settings on the same test set and later performs feature selection on the full dataset. Treat the model rankings as exploratory. A stronger evaluation would fit preprocessing and select features within training folds, then evaluate once on untouched data.
- The notebook contains saved outputs. A fresh run stops at an undefined `ridge_regression_model` call, and the later feature-selection output references `total_alcohol`, which the current code does not create. The independent check above covers the correlation and both baselines only.
