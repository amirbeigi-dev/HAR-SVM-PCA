import numpy as np
import pandas as pd
import pytest

import har


def write(path, people, seed):
    rng = np.random.default_rng(seed)
    rows = 20 * len(people)
    active = np.arange(rows) % 2
    frame = pd.DataFrame(rng.normal(size=(rows, 6)) + active[:, None] * 4, columns=list("abcdef"))
    frame["subject"] = np.repeat(people, 20)
    frame["Activity"] = np.where(active, "WALKING", "SITTING")
    frame.to_csv(path, index=False)


@pytest.fixture
def data(tmp_path):
    write(tmp_path / "train.csv", [1, 2, 3], 0)
    write(tmp_path / "test.csv", [4], 1)
    return tmp_path


def test_subject_is_not_a_feature(data):
    X, y, subjects = har.load(data / "train.csv")
    assert list(X.columns) == list("abcdef")
    assert set(subjects) == {1, 2, 3} and set(y) == {"WALKING", "SITTING"}


@pytest.mark.parametrize("kernel", har.KERNELS)
def test_separable_data_is_learned(data, kernel):
    row, _ = har.run(har.load(data / "train.csv"), har.load(data / "test.csv"), "z-score", kernel, True, jobs=1)
    assert row["test_accuracy"] > 0.95
    assert row["features"] <= 6


def test_shared_people_are_refused(data, monkeypatch):
    write(data / "test.csv", [3], 1)
    monkeypatch.setattr("sys.argv", ["har.py", "--data", str(data)])
    with pytest.raises(ValueError, match="same person"):
        har.main()


def test_results_are_written(data, monkeypatch, tmp_path):
    monkeypatch.setattr(har, "SCALERS", {"z-score": har.StandardScaler})
    monkeypatch.setattr(har, "KERNELS", {"linear": har.KERNELS["linear"]})
    monkeypatch.setattr("sys.argv", ["har.py", "--data", str(data), "--out", str(tmp_path / "out")])
    har.main()
    people = pd.read_csv(tmp_path / "out/per_person.csv", index_col="person")
    assert people.index.tolist() == [4] and people.loc[4, "windows"] == 20
    assert len(pd.read_csv(tmp_path / "out/results.csv")) == 2
