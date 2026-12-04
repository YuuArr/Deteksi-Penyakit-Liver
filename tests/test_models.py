import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from liverml.data import load_data
from liverml.models import MODEL_NAMES, make_model


def test_make_model_names():
    for name in MODEL_NAMES:
        pipe = make_model(name)
        assert isinstance(pipe[0], StandardScaler)
    with pytest.raises(ValueError):
        make_model("knn")


def test_scaler_fitted_on_train_only():
    X, y = load_data()
    X_train, y_train = X.iloc[:300], y.iloc[:300]
    pipe = make_model("lr").fit(X_train, y_train)
    np.testing.assert_allclose(pipe[0].mean_, X_train.mean().to_numpy())
    assert not np.allclose(pipe[0].mean_, X.mean().to_numpy())


def test_svm_iteration_limit():
    assert make_model("svm")[-1].max_iter == 100
    assert make_model("svm", svm_max_iter=None)[-1].max_iter == -1
