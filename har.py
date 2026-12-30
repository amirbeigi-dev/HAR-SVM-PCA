"""Classify six activities from smartphone sensor features with SVMs, with and without PCA.

Usage: python har.py --data data
"""

import argparse
import time
from pathlib import Path

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC, LinearSVC

SCALERS = {"z-score": StandardScaler, "min-max": MinMaxScaler}
KERNELS = {
    "linear": (LinearSVC(dual=False, max_iter=8000), {"svm__C": [0.1, 1, 10]}),
    "rbf": (SVC(kernel="rbf", cache_size=1000), {"svm__C": [1, 10], "svm__gamma": [0.001, 0.01, 0.1]}),
    "poly": (SVC(kernel="poly", degree=3, cache_size=1000), {"svm__C": [1, 10], "svm__gamma": [0.01, 0.1]}),
}


def load(path):
    """Return features, labels and the person each row came from."""
    frame = pd.read_csv(path)
    # `subject` says who wore the phone. It is used to split the data, never as a feature.
    return frame.drop(columns=["Activity", "subject"]), frame["Activity"], frame["subject"]


def build(scaler, kernel, use_pca):
    steps = [("scale", SCALERS[scaler]())]
    if use_pca:
        steps.append(("pca", PCA(n_components=0.95, svd_solver="full")))
    steps.append(("svm", KERNELS[kernel][0]))
    return Pipeline(steps)


def run(train, test, scaler, kernel, use_pca, jobs=-1):
    X, y, subjects = train
    X_test, y_test, _ = test
    # Each person is in one fold only, as in the train/test split.
    search = GridSearchCV(build(scaler, kernel, use_pca), KERNELS[kernel][1], cv=GroupKFold(3), n_jobs=jobs)
    search.fit(X, y, groups=subjects)
    start = time.perf_counter()
    predicted = search.predict(X_test)
    seconds = time.perf_counter() - start
    model = search.best_estimator_
    row = {
        "scaling": scaler,
        "kernel": kernel,
        "pca": use_pca,
        "features": model["pca"].n_components_ if use_pca else X.shape[1],
        "cv_accuracy": search.best_score_,
        "test_accuracy": accuracy_score(y_test, predicted),
        "test_macro_f1": f1_score(y_test, predicted, average="macro"),
        "predict_seconds": seconds,
        "params": " ".join(f"{k.removeprefix('svm__')}={v}" for k, v in search.best_params_.items()),
    }
    return row, predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    train, test = load(args.data / "train.csv"), load(args.data / "test.csv")
    if set(train[2]) & set(test[2]):
        raise ValueError("The same person appears in the training and test files")

    rows, predictions = [], []
    for use_pca in (False, True):
        for scaler in SCALERS:
            for kernel in KERNELS:
                row, predicted = run(train, test, scaler, kernel, use_pca)
                rows.append(row)
                predictions.append(predicted)
                print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)

    args.out.mkdir(exist_ok=True)
    table = pd.DataFrame(rows)
    table.round(4).to_csv(args.out / "results.csv", index=False)

    # The model is picked by cross-validation, not by its test score.
    best = table["cv_accuracy"].idxmax()
    labels = sorted(test[1].unique())
    matrix = confusion_matrix(test[1], predictions[best], labels=labels)
    pd.DataFrame(matrix, labels, labels).to_csv(args.out / "confusion_matrix.csv")
    print("Selected:", rows[best])

    correct = pd.Series(predictions[best] == test[1].to_numpy())
    people = correct.groupby(test[2].to_numpy()).agg(windows="size", accuracy="mean")
    people.round(4).to_csv(args.out / "per_person.csv", index_label="person")


if __name__ == "__main__":
    main()
