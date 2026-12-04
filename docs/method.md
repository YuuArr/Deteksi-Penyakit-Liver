# Method

This page explains how the Orange workflow in [`legacy/lr.ows`](../legacy/lr.ows)
maps to the Python code in [`src/liverml`](../src/liverml), and why the numbers
differ a little from the paper.

## 1. The original workflow

```text
Dataset (File, 579 rows) → Preprocess (standardize) → Data Sampler (fixed 100 rows, seeded, not stratified)
   "Data Sample" (100 rows)    → Logistic Regression, Random Forest, SVM   (training)
   "Data Sample" (100 rows)    → Select Columns → Predictions              (paper Table 4, "unseen")
   "Remaining Data" (479 rows) → Test and Score: random sampling, stratified,
                                 10 repeats, train size 60 / 70 / 80 %       (paper Tables 2–3)
```

In the original Orange workflow the 100-row 'unseen' sample was also the
training sample; this repo keeps the test set out of training.

In Orange, a learner widget that receives data outputs a model trained on that
data. The three learners are connected to the "Data Sample" output, and the
Predictions widget scores that model on the same 100 rows (through Select
Columns). Table 4 is therefore accuracy on the training rows. A 10-tree random
forest can almost memorise 100 rows, which explains its 98 %.
[`leak_demo`](../src/liverml/experiments.py) repeats this step and also scores
the same models on the other 479 rows (see [`results/results.md`](../results/results.md), section 2).

## 2. Orange → scikit-learn

| Orange (3.40) | Saved setting in `lr.ows` | scikit-learn in this repo |
| --- | --- | --- |
| Preprocess: Normalize, standardize | method 2, all 579 rows | `StandardScaler` inside each `Pipeline` (fit on training rows only) |
| Data Sampler: fixed size 100, replicable, not stratified | — | `split_unseen`: `numpy` permutation with seed 42 |
| Test and Score: random sampling, 10 repeats, stratified | train 60 / 70 / 80 % | `train_test_split(stratify=y, random_state=42 + repeat)` |
| Logistic Regression: ridge (L2), `C_index=61` | `penalty_type=1` | `LogisticRegression(C=1.0, l1_ratio=0.0)` (`l1_ratio=0` is L2 in scikit-learn 1.9) |
| Random Forest: 10 trees, do not split subsets smaller than 5 | `use_max_features=False` | `RandomForestClassifier(n_estimators=10, min_samples_split=5)`, `max_features="sqrt"` (the default in both) |
| SVM: RBF, cost 1, gamma auto, iteration limit 100 | `gamma=0.0`, `max_iter=100` | `SVC(kernel="rbf", C=1.0, gamma="auto", max_iter=100)` |

Notes on the mapping:

- **LR `C_index=61` is C = 1.** Orange's slider lists inverse-C values
  (1000 down to 250 in steps of 50, 200 to 110 in steps of 10, 100 to 25 in steps
  of 5, then 20 down to 1). Index 61 is the value 1, so C = 1/1 = 1.
- **Gamma 0 in Orange means "auto"**, i.e. 1 / number of features = 0.1.
- **`max_iter=100` stops the SVM solver early.** The model then predicts almost
  only the majority class. The code keeps it, to match the paper, and also
  reports `svm_nolimit` (no iteration limit) so the effect is visible.
- **AUC for the SVM** uses `decision_function`. Orange uses Platt-scaled
  probabilities, a monotone function of the decision value. Usually the ranking,
  and so the AUC, is the same. For the 100-iteration SVM the fitted sigmoid can
  run the other way, so Orange's AUC for that model may differ from this one.
- **Random forest seed.** Orange saved no seed; the code uses 42 everywhere so
  results are repeatable.

## 3. The one deliberate change

Orange standardizes all 579 rows before any split, so the scaler also sees the
test rows. This repo puts the scaler inside the model pipeline, so it is fitted
on training rows only. The effect on these models is small, but it is the
correct order.

Everything else in the replication (section 1 of `results.md`) follows the
workflow as saved, including the 100-row sample being removed first.

## 4. Held-out test

Section 3 of `results.md` is the evaluation this repo recommends:

1. Remove the 13 exact duplicate rows (579 → 566), so the same patient row
   cannot appear in both training and test data.
2. Split once, stratified, 80 % training / 20 % test (seed 42).
3. Fit on the 80 %, score once on the 20 %.
4. Report a majority-class baseline (always "liver") next to the models, and
   MCC, which is 0 for that baseline. Accuracy alone is misleading here because
   about 71 % of rows are "liver".

## 5. Why the replication differs from the paper

The replication lands within about 0.03 accuracy of the paper for LR and RF,
with AUC and MCC close. Exact numbers cannot match, because:

- **Different random draws.** Orange's Data Sampler and Test and Score use
  Orange's own random generator. The 100 rows removed first, and every
  60 / 70 / 80 % split, are different rows here.
- **Scaler fitted on training rows only** (section 3).
- **The 100-iteration SVM is unstable.** Where the solver stops depends on the
  exact rows and their order, so small data changes move its results a lot.
  This is why SVM at 80 % differs most (accuracy 0.667 here vs 0.715 in the
  paper), and why its AUC can fall below 0.5. Without the limit
  (`svm_nolimit`) the SVM predicts the majority class: accuracy ≈ the baseline,
  MCC ≈ 0.

The code was not tuned to match the paper's numbers.
