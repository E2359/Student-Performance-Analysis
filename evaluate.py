"""Two checks on the bundled UCI Student Performance CSV, using only NumPy."""

import csv
from math import ceil
from pathlib import Path

import numpy as np


DATA = Path(__file__).with_name("student_performance.csv")
FEATURES = ("studytime", "traveltime", "failures")
PENALTIES = (0.1, 1.0, 10.0, 100.0, 1000.0)


def load_data(path=DATA):
    """Use only the three prespecified predictors and the final grade."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        columns = (*FEATURES, "G3")
        rows = [[int(row[key]) for key in columns] for row in csv.DictReader(source)]
    data = np.array(rows, dtype=float)
    if len(data) < 5:
        raise ValueError("At least five records are required for five folds.")
    if ((data < [1, 1, 0, 0]) | (data > [4, 4, 3, 20])).any():
        raise ValueError("Unexpected UCI predictor code or grade.")
    return data[:, :-1], data[:, -1]


def pass_baseline(y):
    """Match the notebook's unstratified 80/20 split in original CSV order."""
    order = np.random.RandomState(42).permutation(len(y))
    test, train = np.split(y[order], [ceil(0.2 * len(y))])
    predict_pass = (train >= 10).mean() > 0.5
    fails = test < 10
    missed = int((fails & predict_pass).sum())
    accuracy = ((test >= 10) == predict_pass).mean()
    return len(test), int(fails.sum()), missed, accuracy


def folds(n, count, seed):
    """Yield positional indices relative to the current training sample."""
    order = np.random.default_rng(seed).permutation(n)
    for test in np.array_split(order, count):
        train = np.setdiff1d(order, test)
        yield train, test


def ridge_predict(x, y, new_x, penalty):
    """Standardize on training data and leave the intercept unpenalized."""
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1.0
    z = (x - center) / scale
    system = z.T @ z + penalty * np.eye(z.shape[1])
    weights = np.linalg.solve(system, z.T @ (y - y.mean()))
    return y.mean() + ((new_x - center) / scale) @ weights


def tune(x, y, seed):
    """Choose the penalty minimizing pooled inner validation squared error."""
    loss = np.zeros(len(PENALTIES))
    for train, valid in folds(len(y), 4, seed):
        for j, penalty in enumerate(PENALTIES):
            pred = ridge_predict(x[train], y[train], x[valid], penalty)
            loss[j] += np.sum((pred - y[valid]) ** 2)
    return PENALTIES[loss.argmin()]


def out_of_fold(x, y, seed=2026):
    """Give each row one prediction from each model, excluding it from tuning."""
    baseline = np.empty(len(y))
    ridge = np.empty(len(y))
    for i, (train, test) in enumerate(folds(len(y), 5, seed), start=1):
        penalty = tune(x[train], y[train], seed + i)
        baseline[test] = y[train].mean()
        ridge[test] = ridge_predict(x[train], y[train], x[test], penalty)
    return baseline, ridge


def errors(y, pred):
    residual = pred - y
    return np.sqrt(np.mean(residual**2)), np.mean(np.abs(residual))


def main():
    x, y = load_data()
    n, failures, missed, accuracy = pass_baseline(y)
    print(f"Majority rule on {n} test rows, {accuracy:.2%} accuracy")
    print(f"Missed {missed} of {failures} failures")
    print(f"\nOut-of-fold predictions for {len(y)} rows")
    print(f"{'Model':<18} {'RMSE':>7} {'MAE':>7}")
    mean, ridge = out_of_fold(x, y)
    for name, pred in [("Training mean", mean), ("Ridge", ridge)]:
        rmse, mae = errors(y, pred)
        print(f"{name:<18} {rmse:7.3f} {mae:7.3f}")


if __name__ == "__main__":
    main()
