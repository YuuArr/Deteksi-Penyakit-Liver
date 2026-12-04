from liverml.data import FEATURES, load_data, majority_baseline


def test_load_shape():
    X, y = load_data()
    assert X.shape == (579, 10)
    assert list(X.columns) == FEATURES
    assert y.value_counts().to_dict() == {1: 414, 0: 165}


def test_dedupe():
    X, y = load_data(dedupe=True)
    assert len(X) == 566
    full = X.assign(_y=y)
    assert not full.duplicated().any()


def test_baseline():
    _, y = load_data()
    assert round(majority_baseline(y), 3) == 0.715


def test_no_missing():
    X, y = load_data()
    assert not X.isna().any().any()
    assert not y.isna().any()
