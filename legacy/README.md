# Original Orange workflow

`lr.ows` is the [Orange Data Mining](https://orangedatamining.com/) workflow
(Orange 3.40) used for the paper. The study was done in Orange only; this repo
re-implements it in Python (`src/liverml`).

The only change: the **File** widget's saved settings (which held paths on the
author's computer) were reset. After opening the workflow in Orange, point the
File widget (titled "Dataset") at `data/liver.csv`.

## What the workflow does

```text
Dataset (File) → Preprocess (standardize) → Data Sampler (fixed 100 rows, seeded, not stratified)
   Data Sampler "Data Sample" (100 rows)  → Logistic Regression, Random Forest, SVM (training)
   Data Sampler "Data Sample" (100 rows)  → Select Columns → "100 Data Asli" → Predictions
   Data Sampler "Remaining Data" (479)    → Test and Score (random sampling, stratified, 10 repeats)
```

- **Test and Score** on the 479 remaining rows gives the paper's Tables 2–3
  (train size set to 60 %, 70 % and 80 % in turn).
- **Predictions** on "100 Data Asli" gives the paper's Table 4 ("unseen" data).

In the original Orange workflow the 100-row 'unseen' sample was also the
training sample; this repo keeps the test set out of training. See
[`../docs/method.md`](../docs/method.md).

## Learner settings

| Widget | Settings |
| --- | --- |
| Preprocess | Normalize: standardize (μ = 0, σ² = 1), applied to all 579 rows |
| Logistic Regression | L2 (ridge), C = 1, no class weights |
| Random Forest | 10 trees, do not split subsets smaller than 5, no depth limit, no fixed random seed |
| SVM | RBF kernel, C = 1, gamma auto, iteration limit 100 |
