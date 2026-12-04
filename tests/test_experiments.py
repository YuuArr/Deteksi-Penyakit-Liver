import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from liverml import paper
from liverml.data import load_data
from liverml.experiments import holdout, leak_demo, replicate, split_unseen


@pytest.fixture(scope="module")
def rep():
    return replicate(repeats=2)


def test_replicate_shape(rep):
    assert len(rep) == 12  # lr, rf, svm, svm_nolimit x 60/70/80
    assert set(rep["model"]) == {"lr", "rf", "svm", "svm_nolimit"}
    for pct in (60, 70, 80):
        n_test = len(train_test_split(range(479), train_size=pct / 100)[1])
        rows = rep[rep["train_pct"] == pct]
        assert (rows[["tp", "fn", "fp", "tn"]].sum(axis=1) == 2 * n_test).all()


def test_unseen_disjoint():
    X, y = load_data()
    X_rest, y_rest, X_unseen, y_unseen = split_unseen(X, y)
    assert len(X_unseen) == 100 and len(X_rest) == 479
    assert set(X_rest.index).isdisjoint(X_unseen.index)


def test_holdout_has_no_duplicate_across_split():
    from liverml.experiments import holdout_split

    X_train, X_test, y_train, y_test = holdout_split()
    train_rows = set(map(tuple, X_train.assign(y=y_train).to_numpy()))
    test_rows = set(map(tuple, X_test.assign(y=y_test).to_numpy()))
    assert train_rows.isdisjoint(test_rows)
    assert len(X_train) + len(X_test) == 566


def test_holdout_has_baseline():
    h = holdout()
    base = h.set_index("model").loc["baseline"]
    assert base["mcc"] == 0.0
    assert set(h["model"]) == {"baseline", "lr", "rf", "svm", "svm_nolimit"}


def test_leak_demo_effect():
    leak = leak_demo().set_index("model")
    assert leak.loc["rf", "acc_on_training_sample"] >= 0.9
    assert leak.loc["rf", "acc_on_training_sample"] > leak.loc["rf", "acc_on_other_479"]


def test_experiments_deterministic(rep):
    pd.testing.assert_frame_equal(rep, replicate(repeats=2))
    pd.testing.assert_frame_equal(holdout(), holdout())
    pd.testing.assert_frame_equal(leak_demo(), leak_demo())


def test_paper_tables():
    assert len(paper.TABLE2) == 9
    assert paper.TABLE2[("rf", 80)]["mcc"] == 0.203
    assert paper.TABLE3[("svm", 60)] == {"tp": 1400, "fn": 1, "fp": 520, "tn": 0}
    assert paper.TABLE4 == {"lr": 69, "rf": 98, "svm": 78}
