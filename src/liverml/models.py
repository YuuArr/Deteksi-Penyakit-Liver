"""The three classifiers, with the settings used in the Orange workflow.

Mapping from Orange (see docs/method.md):
- Preprocess "standardize" -> StandardScaler, here inside the pipeline so it
  is fitted on training rows only.
- Logistic Regression: L2, C = 1 (Orange C_index 61), no class weights.
- Random Forest: 10 trees, min_samples_split = 5, no depth limit.
- SVM: RBF kernel, C = 1, gamma "auto" (Orange gamma 0), iteration limit 100.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import SEED

MODEL_NAMES = ("lr", "rf", "svm")


def make_model(name: str, svm_max_iter: int | None = 100, seed: int = SEED) -> Pipeline:
    """Return a StandardScaler + classifier pipeline.

    svm_max_iter=None removes the SVM iteration limit (Orange's default is 100).
    """
    if name == "lr":
        clf = LogisticRegression(C=1.0, l1_ratio=0.0, max_iter=1000)
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=10, min_samples_split=5, random_state=seed)
    elif name == "svm":
        clf = SVC(
            kernel="rbf",
            C=1.0,
            gamma="auto",
            probability=True,
            max_iter=-1 if svm_max_iter is None else svm_max_iter,
            random_state=seed,
        )
    else:
        raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])
