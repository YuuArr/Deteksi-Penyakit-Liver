# Deteksi Penyakit Liver — liver disease classification in Python

Made by **Yudis Jalu Wicaksono** ([@YuuArr](https://github.com/YuuArr)).

[![CI](https://github.com/YuuArr/Deteksi-Penyakit-Liver/actions/workflows/ci.yml/badge.svg)](https://github.com/YuuArr/Deteksi-Penyakit-Liver/actions/workflows/ci.yml)

A Python re-implementation of a published student study that compared Logistic
Regression, Random Forest and SVM for predicting liver disease from routine
blood tests. The original study was done entirely in Orange Data Mining (no
code). This repo does the same work in code, and adds an evaluation a reviewer
can check: a held-out test set, a majority-class baseline, MCC, fixed seeds,
tests and CI.

> **Not for clinical use.** This is a teaching and portfolio project on a small
> public dataset. It must not be used to diagnose anyone.

## What the study did

- **Data:** Indian Liver Patient Dataset (ILPD), 579 patients after removing 4
  rows with a missing value; 10 features; 414 "liver", 165 "no liver"
  ([`data/`](data/README.md)).
- **Tool:** one Orange workflow, kept in [`legacy/lr.ows`](legacy/lr.ows).
- **Protocol:** standardize, take out a fixed 100-row sample, evaluate the three
  models on the other 479 rows with 10 stratified random samplings at 60, 70 and
  80 % training size, then predict the 100-row sample as "unseen" data.

In the original Orange workflow the 100-row 'unseen' sample was also the
training sample; this repo keeps the test set out of training. The details are
in [`docs/method.md`](docs/method.md).

## Results

All numbers below are produced by `python -m liverml run` and stored in
[`results/`](results/results.md). CI regenerates them and fails if they change.

### 1. Paper protocol, re-implemented (80 % training size)

| Model | Paper CA (as reported) | Repo CA | Paper AUC | Repo AUC | Paper MCC | Repo MCC |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.728 | 0.712 | 0.724 | 0.743 | 0.154 | 0.176 |
| Random Forest | 0.718 | 0.701 | 0.714 | 0.700 | 0.203 | 0.197 |
| SVM (RBF, max_iter 100) | 0.715 | 0.667 | 0.546 | 0.443 | 0.090 | −0.034 |

Majority-class share of these 479 rows: 0.716. All three models stay close to
"always predict liver"; MCC (0 = no better than chance) stays at about 0.2 or lower. The
60 % and 70 % rows and the confusion counts are in
[`results/results.md`](results/results.md).

### 2. The 100-row "unseen" step

| Model | Paper (as reported) | Repo: on the 100 training rows | Repo: on the other 479 rows |
| --- | --- | --- | --- |
| Logistic Regression | 69 % | 78.0 % | 70.8 % |
| Random Forest | 98 % | 98.0 % | 67.0 % |
| SVM (RBF, max_iter 100) | 78 % | 77.0 % | 70.2 % |

Scored on the rows they were trained on, the models reach the paper's level
(Random Forest 98 %). On rows they have not seen, accuracy falls to the
majority-class level.

### 3. Held-out test (recommended)

Duplicates removed (566 rows), one stratified 80/20 split, models never see the
20 % before scoring.

| Model | AUC | Accuracy | MCC |
| --- | --- | --- | --- |
| Majority class (baseline) | 0.500 | 0.711 | 0.000 |
| Logistic Regression | 0.846 | 0.737 | 0.258 |
| Random Forest | 0.743 | 0.693 | 0.132 |
| SVM (RBF, max_iter 100) | 0.323 | 0.500 | −0.301 |
| SVM (RBF, no iteration limit) | 0.749 | 0.711 | 0.000 |

Logistic Regression ranks patients best (AUC 0.85), but at the default 0.5
threshold it still labels almost everyone "liver" (3 of 33 "no liver" patients
found). With these 10 features and 566 rows, none of the three models is
reliable for the minority class.

![Confusion matrices on the held-out 20 %](results/confusion_holdout.png)

![Random Forest permutation importance on the held-out 20 %](results/feature_importance.png)

## How to run

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -e .
pytest -q
python -m liverml run            # writes results/ (use --out DIR for another folder)
```

The run takes about 10 seconds on a laptop.

## Layout

```text
data/liver.csv            dataset (579 rows) + data/README.md (source, columns)
legacy/lr.ows             original Orange workflow (local paths removed)
src/liverml/
  data.py                 load_data, majority_baseline
  models.py               LR / RF / SVM pipelines with the Orange settings
  metrics.py              AUC, accuracy, weighted F1/precision/recall, MCC, confusion
  experiments.py          replicate, leak_demo, holdout
  paper.py                the paper's Tables 2–4, as reported
  report.py, __main__.py  python -m liverml run
tests/                    pytest suite
results/                  generated tables and figures
docs/method.md            Orange → scikit-learn mapping and protocol notes
```

## Limitations

- Small (566 unique rows) and imbalanced (about 71 % "liver") data from a
  single source in India.
- 13 exact duplicate rows in the original file (removed only in the held-out test).
- Default thresholds and Orange's settings were kept; no tuning, no resampling.
- One held-out split of 114 rows: the held-out numbers carry wide uncertainty.

## Publication

Hidayat, Mochamad Fajar Wicaksono, Yudis Jalu Wicaksono, Sandy Maulana Wibawa,
Edvan Nuriana Putra Septia. "Prediksi Penyakit Liver Dengan Model Perbandingan
Logistic Regression, Support Vector Machine, Dan Random Forest." *Komputika:
Jurnal Sistem Komputer*, Vol. 15, No. 1, April 2026, pp. 83–94.
https://doi.org/10.34010/komputika.v15i1.19799

The paper's numbers appear here only as transcribed values, marked "as
reported". No text or figures from the paper are copied.

## Credits

- Original study: the analysis (data preparation and all three models) was
  done by **Yudis Jalu Wicaksono** and published with the co-authors above.
- Python re-implementation: **Yudis Jalu Wicaksono**.
- Dataset: ILPD, UCI Machine Learning Repository, CC BY 4.0 (see
  [`data/README.md`](data/README.md)).
- Code: [MIT License](LICENSE).

## Ringkasan (Bahasa Indonesia)

Repo ini menulis ulang dalam Python penelitian prediksi penyakit liver yang
membandingkan Logistic Regression, Random Forest dan SVM. Penelitian aslinya
dikerjakan sepenuhnya dengan Orange Data Mining; alur kerja aslinya ada di
`legacy/lr.ows`.

- **Replikasi:** protokol makalah (10 kali random sampling, data latih 60/70/80 %)
  menghasilkan akurasi LR dan RF sekitar 0,70–0,71, dekat dengan makalah (0,71–0,73).
  Akurasi ini hampir sama dengan selalu menebak kelas mayoritas "liver" (0,716).
- **Langkah data "unseen":** pada alur kerja Orange aslinya, 100 data "unseen"
  juga dipakai sebagai data latih. Repo ini memisahkan data uji dari data latih.
  Jika diuji pada 100 data latih itu, Random Forest mencapai 98 % (sama dengan
  makalah); pada 479 data lainnya akurasinya 67 %.
- **Uji held-out (disarankan):** duplikat dihapus, 20 % data disisihkan sebelum
  pelatihan. Logistic Regression terbaik (AUC 0,85; MCC 0,26), tetapi masih
  jarang mengenali pasien "bukan liver".

Jalankan dengan `pip install -r requirements.txt -e .` lalu
`python -m liverml run`. **Bukan untuk penggunaan klinis.**
