"""Write every result table and figure into one folder."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# Ignore any local matplotlibrc so the PNG bytes are the same on every machine.
matplotlib.rcdefaults()
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

from . import SEED, paper  # noqa: E402
from .data import load_data, majority_baseline  # noqa: E402
from .experiments import _fit, holdout, holdout_split, leak_demo, replicate, split_unseen  # noqa: E402

NEUTRAL = (
    "In the original Orange workflow the 100-row 'unseen' sample was also the "
    "training sample; this repo keeps the test set out of training."
)
NAMES = {"lr": "Logistic Regression", "rf": "Random Forest", "svm": "SVM (RBF, max_iter 100)",
         "svm_nolimit": "SVM (RBF, no iteration limit)", "baseline": "Majority class (baseline)"}
BLUE = LinearSegmentedColormap.from_list("blue", ["#f4f8fe", "#9dc8f7", "#2370cd", "#0e3d7e"])
HOLD_COLS = {"model": "Model", "auc": "AUC", "ca": "CA", "f1": "F1", "precision": "Precision",
             "recall": "Recall", "mcc": "MCC", "tp": "TP", "fn": "FN", "fp": "FP", "tn": "TN"}
INK, MUTED = "#1f1f1f", "#6b6b6b"
PNG = {"dpi": 150, "metadata": {"Software": None}}


def _md(df: pd.DataFrame) -> str:
    """Plain Markdown table (no extra dependency)."""
    def cell(v):
        if isinstance(v, float):
            return "—" if np.isnan(v) else f"{v:.3f}"
        return str(v)

    head = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, rule, *rows])


def _replication_md(rep: pd.DataFrame) -> str:
    rows, counts = [], []
    for r in rep.itertuples(index=False):
        p2 = paper.TABLE2.get((r.model, r.train_pct), {})
        p3 = paper.TABLE3.get((r.model, r.train_pct), {})
        rows.append({
            "Model": NAMES[r.model], "Train %": r.train_pct,
            "Paper CA": p2.get("ca", np.nan), "Paper AUC": p2.get("auc", np.nan),
            "Paper MCC": p2.get("mcc", np.nan),
            "Repo CA": r.ca, "Repo AUC": r.auc, "Repo MCC": r.mcc,
        })
        fmt = lambda d: "/".join(str(d[k]) for k in ("tp", "fn", "fp", "tn")) if d else "—"  # noqa: E731
        counts.append({"Model": NAMES[r.model], "Train %": r.train_pct,
                       "Paper TP/FN/FP/TN": fmt(p3),
                       "Repo TP/FN/FP/TN": fmt({k: int(getattr(r, k)) for k in ("tp", "fn", "fp", "tn")})})
    return _md(pd.DataFrame(rows)) + "\n\nConfusion counts, summed over the 10 samplings (liver = positive):\n\n" + _md(pd.DataFrame(counts))


def _leak_md(leak: pd.DataFrame) -> str:
    rows = [{
        "Model": NAMES[r.model],
        "Paper (as reported), %": paper.TABLE4.get(r.model, "—"),
        "Repo: on the 100 training rows": r.acc_on_training_sample,
        "Repo: on the other 479 rows": r.acc_on_other_479,
    } for r in leak.itertuples(index=False)]
    return _md(pd.DataFrame(rows))


def _confusion_png(hold: pd.DataFrame, path: Path) -> None:
    models = ["lr", "rf", "svm_nolimit"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, m in zip(axes, models):
        r = hold.set_index("model").loc[m]
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]], dtype=int)
        ax.imshow(cm, cmap=BLUE, vmin=0, vmax=cm.sum())
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=13,
                    color="white" if v > cm.sum() * 0.45 else INK)
        ax.set_xticks([0, 1], ["no liver", "liver"])
        ax.set_yticks([0, 1], ["no liver", "liver"])
        ax.set_xlabel("predicted", color=MUTED)
        ax.set_title(f"{NAMES[m]}\nMCC {r.mcc:.2f}", fontsize=10, color=INK)
        ax.tick_params(length=0, colors=MUTED)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("actual", color=MUTED)
    fig.suptitle("Held-out 20 % (deduplicated data)", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, **PNG)
    plt.close(fig)


def _importance_png(path: Path, seed: int) -> None:
    X_tr, X_te, y_tr, y_te = holdout_split(seed)
    rf = _fit("rf", 100, X_tr, y_tr, seed)
    imp = permutation_importance(rf, X_te, y_te, scoring="accuracy", n_repeats=20, random_state=seed)
    order = np.argsort(imp.importances_mean)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(np.array(X_te.columns)[order], imp.importances_mean[order], height=0.6, color="#2370cd",
            xerr=imp.importances_std[order], error_kw={"ecolor": MUTED, "elinewidth": 1})
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_xlabel("drop in accuracy when the feature is shuffled", color=MUTED)
    ax.set_title("Random Forest, permutation importance on the held-out 20 %", fontsize=10, color=INK)
    ax.tick_params(length=0, colors=INK)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, **PNG)
    plt.close(fig)


def write_results(out_dir: Path, seed: int = SEED) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep, leak, hold = replicate(seed), leak_demo(seed), holdout(seed)
    paths = [out_dir / n for n in ("replication.csv", "leak_demo.csv", "holdout.csv")]
    for df, p in zip((rep, leak, hold), paths):
        df.to_csv(p, index=False, lineterminator="\n")

    X, y = load_data()
    _, y_rest, _, _ = split_unseen(X, y, seed=seed)
    hold_view = hold.assign(model=hold.model.map(NAMES)).rename(columns=HOLD_COLS)
    md = "\n".join([
        "# Results",
        "",
        "Generated by `python -m liverml run` (seed 42). Not for clinical use.",
        "",
        "## 1. Paper protocol, re-implemented",
        "",
        "479 rows left after the 100-row sample; stratified random sampling, 10 repeats per "
        f"train size. Majority-class share of these rows: {majority_baseline(y_rest):.3f}.",
        "Paper (as reported): Tables 2–3 of the paper. Repo: this code.",
        "",
        _replication_md(rep),
        "",
        "## 2. The 100-row \"unseen\" step",
        "",
        NEUTRAL,
        "",
        "Below, each model is trained on the 100-row sample (as in the workflow) and scored "
        "both on those same rows and on the other 479 rows. Paper (as reported) column: Table 4.",
        "",
        _leak_md(leak),
        "",
        "## 3. Held-out test",
        "",
        "Exact duplicate rows removed (566 rows left), stratified 80/20 split made once; "
        "models never see the 20 % before scoring. The baseline always predicts \"liver\".",
        "",
        _md(hold_view),
        "",
        "![Confusion matrices](confusion_holdout.png)",
        "",
        "![Feature importance](feature_importance.png)",
        "",
    ])
    (out_dir / "results.md").write_text(md, encoding="utf-8")
    paths.append(out_dir / "results.md")

    paths.append(out_dir / "confusion_holdout.png")
    _confusion_png(hold, paths[-1])
    paths.append(out_dir / "feature_importance.png")
    _importance_png(paths[-1], seed)
    return paths
