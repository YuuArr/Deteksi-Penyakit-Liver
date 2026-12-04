"""Evaluation metrics, computed the way Orange's Test and Score reports them.

Precision, recall and F1 are weighted averages over both classes (Orange's
default), so weighted recall equals accuracy (CA) — as in the paper's tables.
"""

import warnings

from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def score(y_true, y_pred, y_score) -> dict[str, float]:
    """AUC (from the positive-class score), CA, weighted F1/precision/recall, MCC."""
    with warnings.catch_warnings():
        # A model that predicts one class only (the paper's SVM) has an
        # undefined MCC denominator; scikit-learn returns 0.0 for it.
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        mcc = matthews_corrcoef(y_true, y_pred)
    return {
        "auc": float(roc_auc_score(y_true, y_score)),
        "ca": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "mcc": float(mcc),
    }


def confusion(y_true, y_pred) -> dict[str, int]:
    """Confusion matrix with liver (1) as the positive class, like the paper's Table 3."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn)}


