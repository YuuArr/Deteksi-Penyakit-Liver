# Dataset

`liver.csv` — 579 patients, 10 laboratory/demographic features and the class
label. This is the cleaned file used in the paper.

**Source.** The paper cites the Kaggle copy
[ahmadreginald/data-pasien-penyakit-liver](https://www.kaggle.com/datasets/ahmadreginald/data-pasien-penyakit-liver).
The data originates from the **Indian Liver Patient Dataset (ILPD)** in the
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset)
(Bendi Venkata Ramana and N. B. Venkateswarlu), licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original has
583 rows; the 4 rows with a missing `Albumin_and_Globulin_Ratio` were removed.

| Column | Meaning |
| --- | --- |
| `Age` | Age in years |
| `Gender` | 0 = female, 1 = male (already encoded) |
| `Total_Bilirubin` | Total bilirubin (mg/dL) |
| `Direct_Bilirubin` | Direct bilirubin (mg/dL) |
| `Alkaline_Phosphotase` | Alkaline phosphatase (IU/L) |
| `Alamine_Aminotransferase` | ALT / SGPT (IU/L) |
| `Aspartate_Aminotransferase` | AST / SGOT (IU/L) |
| `Total_Protiens` | Total proteins (g/dL) |
| `Albumin` | Albumin (g/dL) |
| `Albumin_and_Globulin_Ratio` | Albumin / globulin ratio |
| `Dataset` | Class: 1 = liver patient (414), 2 = not a liver patient (165) |

Column names are kept exactly as in the source (including the spellings
`Phosphotase` and `Protiens`).

**Duplicates.** 13 rows are exact duplicates of another row. The paper's
protocol keeps them; the held-out experiment in this repo drops them
(566 rows) so the same record cannot be in both the training and the test set.
