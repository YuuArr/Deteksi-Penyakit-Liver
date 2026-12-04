"""The three experiments. Each returns a DataFrame rounded to 4 decimals.

1. replicate  - the paper's protocol on the 479 rows left after the 100-row sample.
2. leak_demo  - the paper's "unseen" step: models scored on the 100 rows they were
                trained on, versus on the 479 rows they never saw.
3. holdout    - an honest test: duplicates removed, 20 % held out before training.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import SEED
from .data import load_data
from .metrics import confusion, score
from .models import MODEL_NAMES, make_model

# Plain SVM keeps Orange's iteration limit; svm_nolimit removes it.
VARIANTS = tuple((name, name, 100) for name in MODEL_NAMES) + (("svm_nolimit", "svm", None),)


def _fit(model: str, svm_max_iter, X, y, seed: int):
    import warnings

    from sklearn.exceptions import ConvergenceWarning

    with warnings.catch_warnings():
        # The 100-iteration SVM limit is deliberate (Orange's setting).
        warnings.simplefilter("ignore", ConvergenceWarning)
        return make_model(model, svm_max_iter=svm_max_iter, seed=seed).fit(X, y)


def _ranking(pipe, X):
    """Score for AUC: class-1 probability, or the SVM decision value.

    AUC only uses the ranking. Platt-scaled SVM probabilities are a monotone
    map of the decision value, so the AUC is usually the same (the sigmoid can
    be decreasing for a badly fitted SVM, which would flip it).
    """
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)


def _evaluate(pipe, X, y) -> dict:
    pred = pipe.predict(X)
    return {**score(y, pred, _ranking(pipe, X)), **confusion(y, pred)}


def split_unseen(X: pd.DataFrame, y: pd.Series, n: int = 100, seed: int = SEED):
    """Random 100-row sample, not stratified, like Orange's Data Sampler.

    Returns X_rest, y_rest, X_unseen, y_unseen (original index kept).
    """
    idx = np.random.default_rng(seed).permutation(len(X))
    unseen, rest = X.index[idx[:n]], X.index[idx[n:]]
    return X.loc[rest], y.loc[rest], X.loc[unseen], y.loc[unseen]


def replicate(seed: int = SEED, repeats: int = 10, train_pcts=(60, 70, 80)) -> pd.DataFrame:
    """Paper protocol: stratified random sampling, `repeats` times per train size.

    Metrics are averaged over the repeats; confusion counts are summed (as in
    the paper's Table 3).
    """
    X, y = load_data()
    X_rest, y_rest, _, _ = split_unseen(X, y, seed=seed)
    rows = []
    for label, model, max_iter in VARIANTS:
        for pct in train_pcts:
            runs = []
            for r in range(repeats):
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X_rest, y_rest, train_size=pct / 100, stratify=y_rest, random_state=seed + r
                )
                runs.append(_evaluate(_fit(model, max_iter, X_tr, y_tr, seed), X_te, y_te))
            runs = pd.DataFrame(runs)
            metrics = runs[["auc", "ca", "f1", "precision", "recall", "mcc"]].mean()
            counts = runs[["tp", "fn", "fp", "tn"]].sum()
            rows.append({"model": label, "train_pct": pct, **metrics.to_dict(), **counts.to_dict()})
    return pd.DataFrame(rows).round(4)


def leak_demo(seed: int = SEED) -> pd.DataFrame:
    """Train on the 100-row sample; score on that same sample and on the other 479 rows."""
    X, y = load_data()
    X_rest, y_rest, X_unseen, y_unseen = split_unseen(X, y, seed=seed)
    rows = []
    for label, model, max_iter in VARIANTS:
        pipe = _fit(model, max_iter, X_unseen, y_unseen, seed)
        rows.append(
            {
                "model": label,
                "acc_on_training_sample": _evaluate(pipe, X_unseen, y_unseen)["ca"],
                "acc_on_other_479": _evaluate(pipe, X_rest, y_rest)["ca"],
            }
        )
    return pd.DataFrame(rows).round(4)


def holdout_split(seed: int = SEED):
    """Deduplicated data (566 rows), stratified 80/20 split made once."""
    X, y = load_data(dedupe=True)
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)


def holdout(seed: int = SEED) -> pd.DataFrame:
    """Fit on the 80 %, score once on the held-out 20 %; plus the majority-class baseline."""
    X_tr, X_te, y_tr, y_te = holdout_split(seed)
    majority = int(y_tr.mode()[0])
    base_pred = np.full(len(y_te), majority)
    rows = [
        {
            "model": "baseline",
            **score(y_te, base_pred, np.full(len(y_te), 0.5)),
            **confusion(y_te, base_pred),
        }
    ]
    for label, model, max_iter in VARIANTS:
        rows.append({"model": label, **_evaluate(_fit(model, max_iter, X_tr, y_tr, seed), X_te, y_te)})
    return pd.DataFrame(rows).round(4)
