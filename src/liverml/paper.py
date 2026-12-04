"""Results as reported in the paper (Komputika 15(1), 2026, Tables 2-4).

Kept here once so the report can show them next to the re-implementation.
"""

_T2 = """
lr 60 0.740 0.728 0.663 0.676 0.728 0.133
lr 70 0.744 0.728 0.664 0.676 0.728 0.135
lr 80 0.724 0.728 0.673 0.681 0.728 0.154
rf 60 0.703 0.709 0.689 0.681 0.709 0.186
rf 70 0.722 0.716 0.691 0.683 0.716 0.189
rf 80 0.714 0.718 0.696 0.688 0.718 0.203
svm 60 0.593 0.729 0.615 0.532 0.729 -0.014
svm 70 0.554 0.729 0.615 0.532 0.729 0.000
svm 80 0.546 0.715 0.633 0.651 0.715 0.090
"""
_T3 = """
lr 60 1333 67 456 64
lr 70 999 51 341 49
lr 80 658 42 219 41
rf 60 1204 196 363 157
rf 70 922 128 281 109
rf 80 611 89 182 78
svm 60 1400 1 520 0
svm 70 1050 0 390 0
svm 80 655 45 229 31
"""

METRICS = ("auc", "ca", "f1", "precision", "recall", "mcc")

# Table 2: metrics per (model, train %), averaged over 10 random samplings.
TABLE2: dict[tuple[str, int], dict[str, float]] = {
    (m, int(p)): dict(zip(METRICS, map(float, rest)))
    for m, p, *rest in (line.split() for line in _T2.strip().splitlines())
}

# Table 3: confusion matrix summed over the 10 samplings (liver = positive).
TABLE3: dict[tuple[str, int], dict[str, int]] = {
    (m, int(p)): dict(zip(("tp", "fn", "fp", "tn"), map(int, rest)))
    for m, p, *rest in (line.split() for line in _T3.strip().splitlines())
}

# Table 4: accuracy (%) on the 100-row "unseen" sample.
TABLE4: dict[str, int] = {"lr": 69, "rf": 98, "svm": 78}
