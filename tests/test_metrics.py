import warnings

import numpy as np
from sklearn.metrics import f1_score, matthews_corrcoef

from liverml.metrics import confusion, score

Y_TRUE = np.array([1, 1, 1, 1, 0, 0, 1, 0])
Y_PRED = np.array([1, 1, 0, 1, 0, 1, 1, 0])
Y_SCORE = np.array([0.9, 0.8, 0.4, 0.7, 0.2, 0.6, 0.95, 0.1])


def test_score_matches_sklearn():
    s = score(Y_TRUE, Y_PRED, Y_SCORE)
    assert set(s) == {"auc", "ca", "f1", "precision", "recall", "mcc"}
    assert s["ca"] == 0.75
    assert s["recall"] == s["ca"]  # weighted recall equals accuracy, as in Orange
    assert s["f1"] == f1_score(Y_TRUE, Y_PRED, average="weighted")
    assert s["mcc"] == matthews_corrcoef(Y_TRUE, Y_PRED)


def test_metrics_single_class_prediction():
    ones = np.ones_like(Y_TRUE)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = score(Y_TRUE, ones, np.full(len(Y_TRUE), 0.7))
    assert s["mcc"] == 0.0
    assert s["auc"] == 0.5


def test_confusion_layout():
    assert confusion(Y_TRUE, Y_PRED) == {"tp": 4, "fn": 1, "fp": 1, "tn": 2}
