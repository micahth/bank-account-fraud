"""Bank account application fraud on the full BAF Base dataset.

Trains logistic regression, a random forest and LightGBM on months 0-5 of the
1,000,000-row Base.csv and tests on months 6-7, following the protocol of
Jesus et al. (2022). Reports recall at 5% false-positive rate (the BAF
benchmark metric), ROC AUC and PR AUC, then picks a cost-based alert threshold
on a validation month and freezes it before the test months are scored.

Usage (from the repository root):
    python src/baf_fraud.py --data data/Base.csv
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 123
TARGET = "fraud_bool"
CATEGORICAL = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
# Per the BAF datasheet, -1 marks a missing value in these columns...
MINUS_ONE_IS_MISSING = [
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
]
# ...and any negative value is missing in this one.
NEGATIVE_IS_MISSING = ["intended_balcon_amount"]

TRAIN_MONTHS = [0, 1, 2, 3, 4, 5]
TEST_MONTHS = [6, 7]
# Tuning and threshold selection never see the test months: candidate models are
# fit on months 0-4 and compared on month 5; the winner is refit on months 0-5.
TUNE_FIT_MONTHS = [0, 1, 2, 3, 4]
VALIDATION_MONTH = 5

TARGET_FPR = 0.05
MISSED_FRAUD_COST = 10.0
FALSE_ALARM_COST = 1.0
COST_RATIOS = [5, 10, 20, 50]
AGE_CUTOFF = 50  # BAF fairness groups: customer_age > 50 vs <= 50
N_BOOT = 500

MODEL_LABELS = {
    "lightgbm": "LightGBM",
    "random_forest": "Random forest",
    "logistic_regression": "Logistic regression",
}
COLORS = {"lightgbm": "#257de0", "random_forest": "#f47230", "logistic_regression": "#00b894"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


# --------------------------------------------------------------------------- metrics
def recall_at_fpr(y: np.ndarray, score: np.ndarray, fpr_target: float = TARGET_FPR) -> float:
    """Recall (TPR) at the largest ROC operating point with FPR <= target.

    Same convention as the BAF authors' example code: threshold set on the
    evaluation data itself, no interpolation.
    """
    fpr, tpr, _ = roc_curve(y, score)
    return float(tpr[fpr <= fpr_target][-1])


def threshold_at_fpr(y: np.ndarray, score: np.ndarray, fpr_target: float = TARGET_FPR) -> float:
    fpr, _, thresholds = roc_curve(y, score)
    return float(thresholds[fpr <= fpr_target][-1])


def confusion(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    alert = score >= threshold
    pos = y == 1
    tp, fp = int((alert & pos).sum()), int((alert & ~pos).sum())
    fn, tn = int((~alert & pos).sum()), int((~alert & ~pos).sum())
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "recall": tp / max(tp + fn, 1),
        "fpr": fp / max(fp + tn, 1),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "flags_per_1000": 1000 * (tp + fp) / len(y),
    }


def cost_curve(y: np.ndarray, score: np.ndarray, miss_cost: float, alarm_cost: float = FALSE_ALARM_COST):
    """Expected cost per application at every distinct threshold (plus 'flag nobody')."""
    order = np.argsort(-score, kind="mergesort")
    s, yy = score[order], y[order]
    # last index of each run of tied scores -> one operating point per distinct score
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(yy)[last]
    fp = (last + 1) - tp
    fn = yy.sum() - tp
    thresholds = np.r_[np.inf, s[last]]
    cost = np.r_[miss_cost * yy.sum(), miss_cost * fn + alarm_cost * fp] / len(y)
    flagged = np.r_[0, last + 1] / len(y)
    return thresholds, cost, flagged


def cost_threshold(y: np.ndarray, score: np.ndarray, miss_cost: float) -> float:
    thresholds, cost, _ = cost_curve(y, score, miss_cost)
    return float(thresholds[np.argmin(cost)])


def expected_cost(y: np.ndarray, score: np.ndarray, threshold: float, miss_cost: float) -> float:
    c = confusion(y, score, threshold)
    return (miss_cost * c["fn"] + FALSE_ALARM_COST * c["fp"]) / len(y)


# --------------------------------------------------------------------------- data
def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    expected_rows = 1_000_000
    if len(df) != expected_rows:
        print(f"warning: expected {expected_rows:,} rows, found {len(df):,}")
    assert set(df["month"].unique()) == set(range(8)), "months 0-7 expected"
    for col in MINUS_ONE_IS_MISSING:
        df.loc[df[col] < 0, col] = np.nan
    for col in NEGATIVE_IS_MISSING:
        df.loc[df[col] < 0, col] = np.nan
    for col in CATEGORICAL:
        df[col] = df[col].astype("category")
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    constant = [c for c in df.columns if df[c].nunique(dropna=False) == 1]
    if constant:
        print(f"dropping constant columns: {constant}")
    return [c for c in df.columns if c not in {TARGET, "month", *constant}]


# --------------------------------------------------------------------------- models
class MedianImputeWithFlags:
    """Median-impute numeric columns and add a 0/1 'was missing' flag for each."""

    def __init__(self, columns: list[str]):
        self.columns = columns

    def fit(self, X, y=None):
        self.medians_ = X[self.columns].median()
        self.flag_cols_ = [c for c in self.columns if X[c].isna().any()]
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.flag_cols_:
            X[f"{c}_missing"] = X[c].isna().astype(np.int8)
        X[self.columns] = X[self.columns].fillna(self.medians_)
        return X

    def get_params(self, deep=True):
        return {"columns": self.columns}

    def set_params(self, **p):
        self.columns = p.get("columns", self.columns)
        return self


class Preprocess:
    """Imputation + one-hot (+ optional scaling) for the scikit-learn models."""

    def __init__(self, numeric: list[str], scale: bool):
        self.numeric, self.scale = numeric, scale

    def fit(self, X):
        self.imputer = MedianImputeWithFlags(self.numeric).fit(X)
        Xi = self.imputer.transform(X)
        num = self.numeric + [f"{c}_missing" for c in self.imputer.flag_cols_]
        self.ct = ColumnTransformer(
            [
                ("num", StandardScaler() if self.scale else "passthrough", num),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ]
        ).fit(Xi)
        return self

    def transform(self, X):
        return self.ct.transform(self.imputer.transform(X)).astype(np.float32)


def fit_logreg(X, y, C, numeric):
    pre = Preprocess(numeric, scale=True).fit(X)
    model = LogisticRegression(C=C, max_iter=3000, solver="lbfgs")
    model.fit(pre.transform(X), y)
    return lambda Z: model.predict_proba(pre.transform(Z))[:, 1]


def fit_forest(X, y, min_samples_leaf, numeric, n_estimators=300):
    pre = Preprocess(numeric, scale=False).fit(X)
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_features="sqrt",
        min_samples_leaf=min_samples_leaf,
        max_samples=0.25,  # each tree sees a 25% bootstrap sample: keeps run time sane
        n_jobs=-1,
        random_state=SEED,
    )
    model.fit(pre.transform(X), y)
    return lambda Z: model.predict_proba(pre.transform(Z))[:, 1]


LGB_BASE = dict(
    objective="binary",
    learning_rate=0.05,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.7,
    reg_lambda=1.0,
    n_jobs=-1,
    random_state=SEED,
    verbose=-1,
)


def fit_lgbm(X, y, num_leaves, n_estimators, X_val=None, y_val=None):
    model = lgb.LGBMClassifier(num_leaves=num_leaves, n_estimators=n_estimators, **LGB_BASE)
    if X_val is not None:
        model.fit(
            X, y, eval_set=[(X_val, y_val)], eval_metric="auc",
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
    else:
        model.fit(X, y)
    return model


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/Base.csv"))
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args()
    results, figures = args.out / "results", args.out / "figures"
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    df = load(args.data)
    features = feature_columns(df)
    numeric = [c for c in features if c not in CATEGORICAL]

    split_rows = []
    for name, months in [("Train", TRAIN_MONTHS), ("Test", TEST_MONTHS)]:
        part = df[df["month"].isin(months)]
        split_rows.append({
            "split": name, "months": f"{months[0]}-{months[-1]}",
            "rows": len(part), "fraud": int(part[TARGET].sum()), "fraud_rate": part[TARGET].mean(),
        })
    by_month = df.groupby("month")[TARGET].agg(rows="size", fraud="sum", fraud_rate="mean").reset_index()
    by_month.to_csv(results / "rows_by_month.csv", index=False)
    pd.DataFrame(split_rows).to_csv(results / "split_summary.csv", index=False)
    print(pd.DataFrame(split_rows).to_string(index=False))

    fit_part = df[df["month"].isin(TUNE_FIT_MONTHS)]
    val_part = df[df["month"] == VALIDATION_MONTH]
    train_part = df[df["month"].isin(TRAIN_MONTHS)]
    test_part = df[df["month"].isin(TEST_MONTHS)]
    X_fit, y_fit = fit_part[features], fit_part[TARGET].to_numpy()
    X_val, y_val = val_part[features], val_part[TARGET].to_numpy()
    X_tr, y_tr = train_part[features], train_part[TARGET].to_numpy()
    X_te, y_te = test_part[features], test_part[TARGET].to_numpy()

    # ---- tuning: fit on months 0-4, compare on month 5 by recall at 5% FPR
    tuning, val_scores, chosen = [], {}, {}

    def record(model_key, setting, score, seconds):
        tuning.append({
            "model": MODEL_LABELS[model_key], "setting": setting,
            "val_recall_at_5pct_fpr": recall_at_fpr(y_val, score),
            "val_roc_auc": roc_auc_score(y_val, score), "fit_seconds": round(seconds, 1),
        })
        print(f"  {MODEL_LABELS[model_key]:<20} {setting:<28} "
              f"recall@5%FPR={tuning[-1]['val_recall_at_5pct_fpr']:.3f} AUC={tuning[-1]['val_roc_auc']:.4f}")
        return tuning[-1]["val_recall_at_5pct_fpr"]

    print("\nTuning on month 5 (models fit on months 0-4):")
    best = (-1, None, None)
    for C in [0.01, 0.1, 1.0]:
        t = time.time()
        s = fit_logreg(X_fit, y_fit, C, numeric)(X_val)
        r = record("logistic_regression", f"C={C}", s, time.time() - t)
        if r > best[0]:
            best = (r, C, s)
    chosen["logistic_regression"], val_scores["logistic_regression"] = best[1], best[2]

    best = (-1, None, None)
    for leaf in [20, 100, 400]:
        t = time.time()
        s = fit_forest(X_fit, y_fit, leaf, numeric)(X_val)
        r = record("random_forest", f"min_samples_leaf={leaf}", s, time.time() - t)
        if r > best[0]:
            best = (r, leaf, s)
    chosen["random_forest"], val_scores["random_forest"] = best[1], best[2]

    best = (-1, None, None)
    for leaves in [15, 31, 63]:
        t = time.time()
        m = fit_lgbm(X_fit, y_fit, leaves, 3000, X_val, y_val)
        s = m.predict_proba(X_val)[:, 1]
        r = record("lightgbm", f"num_leaves={leaves}, trees={m.best_iteration_}", s, time.time() - t)
        if r > best[0]:
            best = (r, (leaves, m.best_iteration_), s)
    chosen["lightgbm"], val_scores["lightgbm"] = best[1], best[2]
    pd.DataFrame(tuning).to_csv(results / "validation_tuning.csv", index=False)

    # ---- thresholds frozen on month 5, before the test months are scored
    frozen = {}
    for key, s in val_scores.items():
        frozen[key] = {
            "fpr5": threshold_at_fpr(y_val, s),
            **{f"cost{r}": cost_threshold(y_val, s, r) for r in COST_RATIOS},
        }

    # ---- refit winners on months 0-5 and score months 6-7
    print("\nRefitting chosen settings on months 0-5 ...")
    test_scores, final_lgbm = {}, None
    t = time.time()
    test_scores["logistic_regression"] = fit_logreg(X_tr, y_tr, chosen["logistic_regression"], numeric)(X_te)
    t_lr = time.time() - t
    t = time.time()
    test_scores["random_forest"] = fit_forest(X_tr, y_tr, chosen["random_forest"], numeric)(X_te)
    t_rf = time.time() - t
    t = time.time()
    leaves, n_trees = chosen["lightgbm"]
    final_lgbm = fit_lgbm(X_tr, y_tr, leaves, n_trees)
    test_scores["lightgbm"] = final_lgbm.predict_proba(X_te)[:, 1]
    t_lgb = time.time() - t
    fit_seconds = {"logistic_regression": t_lr, "random_forest": t_rf, "lightgbm": t_lgb}
    settings = {
        "logistic_regression": f"L2, C={chosen['logistic_regression']}",
        "random_forest": f"300 trees, min_samples_leaf={chosen['random_forest']}",
        "lightgbm": f"num_leaves={leaves}, {n_trees} trees",
    }

    # ---- headline test metrics
    old_mask = (test_part["customer_age"] > AGE_CUTOFF).to_numpy()
    rows = []
    for key, s in test_scores.items():
        bench_t = threshold_at_fpr(y_te, s)
        bench = confusion(y_te, s, bench_t)
        neg = y_te == 0
        fpr_old = ((s >= bench_t) & neg & old_mask).sum() / (neg & old_mask).sum()
        fpr_young = ((s >= bench_t) & neg & ~old_mask).sum() / (neg & ~old_mask).sum()
        frozen_fpr = confusion(y_te, s, frozen[key]["fpr5"])
        cost = confusion(y_te, s, frozen[key]["cost10"])
        rows.append({
            "model": MODEL_LABELS[key],
            "setting": settings[key],
            "recall_at_5pct_fpr": recall_at_fpr(y_te, s),
            "roc_auc": roc_auc_score(y_te, s),
            "pr_auc": average_precision_score(y_te, s),
            "precision_at_5pct_fpr": bench["precision"],
            "fpr_ratio_age": min(fpr_old, fpr_young) / max(fpr_old, fpr_young),
            "fpr_age_over_50": fpr_old,
            "fpr_age_50_or_under": fpr_young,
            "frozen_5pct_threshold_recall": frozen_fpr["recall"],
            "frozen_5pct_threshold_actual_fpr": frozen_fpr["fpr"],
            "cost_threshold": frozen[key]["cost10"],
            "cost_recall": cost["recall"],
            "cost_precision": cost["precision"],
            "cost_flags_per_1000": cost["flags_per_1000"],
            "cost_per_1000": 1000 * expected_cost(y_te, s, frozen[key]["cost10"], 10),
            "cost_tp": cost["tp"], "cost_fp": cost["fp"], "cost_fn": cost["fn"], "cost_tn": cost["tn"],
            "fit_seconds_final": round(fit_seconds[key], 1),
        })
    metrics = pd.DataFrame(rows).sort_values("recall_at_5pct_fpr", ascending=False)
    metrics.to_csv(results / "test_metrics.csv", index=False)
    print("\nTest months 6-7:")
    print(metrics[["model", "recall_at_5pct_fpr", "roc_auc", "pr_auc", "fpr_ratio_age",
                   "cost_recall", "cost_precision", "cost_flags_per_1000", "cost_per_1000"]].round(4).to_string(index=False))

    # ---- paired bootstrap CIs (resampling test applications)
    keys = list(test_scores)
    boot = {k: np.empty(N_BOOT) for k in keys}
    n = len(y_te)
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        for k in keys:
            boot[k][b] = recall_at_fpr(y_te[idx], test_scores[k][idx])
    ci_rows = []
    for k in keys:
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        ci_rows.append({"comparison": MODEL_LABELS[k], "estimate": recall_at_fpr(y_te, test_scores[k]), "ci_low": lo, "ci_high": hi})
    for a, b_ in [("lightgbm", "random_forest"), ("lightgbm", "logistic_regression"), ("random_forest", "logistic_regression")]:
        d = boot[a] - boot[b_]
        lo, hi = np.percentile(d, [2.5, 97.5])
        est = recall_at_fpr(y_te, test_scores[a]) - recall_at_fpr(y_te, test_scores[b_])
        ci_rows.append({"comparison": f"{MODEL_LABELS[a]} minus {MODEL_LABELS[b_]}", "estimate": est, "ci_low": lo, "ci_high": hi})
    pd.DataFrame(ci_rows).to_csv(results / "bootstrap_recall_ci.csv", index=False)
    print(pd.DataFrame(ci_rows).round(4).to_string(index=False))

    # ---- stability by test month
    month_rows = []
    test_month = test_part["month"].to_numpy()
    for m in TEST_MONTHS:
        mk = test_month == m
        for k in keys:
            month_rows.append({
                "month": m, "model": MODEL_LABELS[k],
                "recall_at_5pct_fpr": recall_at_fpr(y_te[mk], test_scores[k][mk]),
                "roc_auc": roc_auc_score(y_te[mk], test_scores[k][mk]),
                "fraud_rate": y_te[mk].mean(),
            })
    pd.DataFrame(month_rows).to_csv(results / "test_by_month.csv", index=False)

    # ---- cost sensitivity: other cost ratios, thresholds still frozen on month 5
    sens = []
    for k in keys:
        for r in COST_RATIOS:
            c = confusion(y_te, test_scores[k], frozen[k][f"cost{r}"])
            hindsight = cost_curve(y_te, test_scores[k], r)[1].min()
            sens.append({
                "model": MODEL_LABELS[k], "missed_fraud_cost": r,
                "threshold": frozen[k][f"cost{r}"],
                "recall": c["recall"], "precision": c["precision"], "flags_per_1000": c["flags_per_1000"],
                "cost_per_1000": 1000 * expected_cost(y_te, test_scores[k], frozen[k][f"cost{r}"], r),
                "best_possible_cost_per_1000": 1000 * hindsight,
                "flag_nobody_cost_per_1000": 1000 * r * y_te.mean(),
            })
    pd.DataFrame(sens).to_csv(results / "cost_sensitivity.csv", index=False)

    # ---- permutation importance for LightGBM on the test months (drop in ROC AUC)
    print("\nPermutation importance ...")
    base_auc = roc_auc_score(y_te, test_scores["lightgbm"])
    imp = []
    Xp = X_te.copy()
    for col in features:
        drops = []
        original = Xp[col].copy()
        for _ in range(3):
            Xp[col] = original.sample(frac=1.0, random_state=int(rng.integers(1e9))).to_numpy()
            if col in CATEGORICAL:
                Xp[col] = pd.Categorical(Xp[col], categories=original.cat.categories)
            drops.append(base_auc - roc_auc_score(y_te, final_lgbm.predict_proba(Xp)[:, 1]))
        Xp[col] = original
        imp.append({"feature": col, "auc_drop_mean": np.mean(drops), "auc_drop_sd": np.std(drops, ddof=1)})
    importance = pd.DataFrame(imp).sort_values("auc_drop_mean", ascending=False)
    importance.to_csv(results / "lightgbm_permutation_importance.csv", index=False)

    # ---- figures
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "figure.dpi": 100, "savefig.dpi": 180,
    })

    # importance
    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.barh(top["feature"], top["auc_drop_mean"], color=COLORS["lightgbm"], height=0.62)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Drop in test ROC AUC when the feature is shuffled")
    fig.suptitle("LightGBM: top 12 predictors", x=0.01, ha="left", color=INK, fontsize=12)
    ax.set_title("Permutation importance on test months 6–7 (3 shuffles each)", loc="left", color=INK_2, fontsize=10)
    for y_, v in enumerate(top["auc_drop_mean"]):
        ax.text(v, y_, f" {v:.3f}", va="center", fontsize=9, color=INK_2)
    ax.set_xlim(0, top["auc_drop_mean"].max() * 1.15)
    fig.tight_layout()
    fig.savefig(figures / "feature_importance.png")
    plt.close(fig)

    # precision-recall
    fig, ax = plt.subplots(figsize=(8, 5.2))
    prevalence = y_te.mean()
    for k in keys:
        p, r, _ = precision_recall_curve(y_te, test_scores[k])
        ap_ = average_precision_score(y_te, test_scores[k])
        ax.plot(r, p, color=COLORS[k], lw=2, label=f"{MODEL_LABELS[k]} (PR AUC {ap_:.3f})")
        c = confusion(y_te, test_scores[k], threshold_at_fpr(y_te, test_scores[k]))
        ax.plot(c["recall"], c["precision"], "o", ms=8, color=COLORS[k], mec="white", mew=2, zorder=5)
    ax.axhline(prevalence, color=INK_2, lw=1, ls="--")
    ax.text(0.01, prevalence + 0.005, f"fraud rate {prevalence:.1%} (random ranking)", ha="left", va="bottom", fontsize=9, color=INK_2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("Recall (share of fraud caught)")
    ax.set_ylabel("Precision (share of flags that are fraud)")
    fig.suptitle("Precision–recall on test months 6–7", x=0.01, ha="left", color=INK, fontsize=12)
    ax.set_title("Dots mark each model at a 5% false-positive rate (random forest and logistic regression overlap)", loc="left", color=INK_2, fontsize=9)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(figures / "precision_recall.png")
    plt.close(fig)

    # cost vs threshold (LightGBM): validation curve vs test curve
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for label, yy, ss, color, ls in [
        ("Validation month 5 (model fit on 0–4)", y_val, val_scores["lightgbm"], INK_2, "--"),
        ("Test months 6–7 (model fit on 0–5)", y_te, test_scores["lightgbm"], COLORS["lightgbm"], "-"),
    ]:
        th, cost, _ = cost_curve(yy, ss, MISSED_FRAUD_COST)
        keep = np.isfinite(th) & (th >= 5e-3)
        ax.plot(th[keep], 1000 * cost[keep], color=color, lw=2, ls=ls, label=label)
    chosen_t = frozen["lightgbm"]["cost10"]
    ax.set_ylim(60, 320)
    ax.axvline(chosen_t, color=INK, lw=1)
    test_cost = 1000 * expected_cost(y_te, test_scores["lightgbm"], chosen_t, MISSED_FRAUD_COST)
    ax.plot(chosen_t, test_cost, "o", ms=8, color=COLORS["lightgbm"], mec="white", mew=2, zorder=5)
    ax.text(chosen_t * 1.08, 312, f"threshold frozen on month 5: {chosen_t:.3f}\ntest cost {test_cost:.0f} per 1,000",
            va="top", fontsize=9, color=INK)
    nobody = 1000 * MISSED_FRAUD_COST * y_te.mean()
    ax.axhline(nobody, color=INK_2, lw=1, ls=":")
    ax.text(0.0055, nobody + 3, f"flag nobody on test: {nobody:.0f}", ha="left", va="bottom", fontsize=9, color=INK_2)
    ax.set_xscale("log")
    ax.set_xlim(5e-3, 1)
    ax.set_xlabel("Alert threshold on LightGBM fraud score (log scale)")
    ax.set_ylabel("Expected cost per 1,000 applications\n(false alarm = 1, missed fraud = 10)")
    ax.set_title("LightGBM cost vs threshold: the month-5 choice holds up on months 6–7", loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.8))
    fig.tight_layout()
    fig.savefig(figures / "cost_vs_threshold.png")
    plt.close(fig)

    info = {
        "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
        "scikit-learn": sklearn.__version__, "lightgbm": lgb.__version__,
        "seed": SEED, "rows": len(df), "features": features,
        "chosen": {k: str(v) for k, v in chosen.items()},
        "frozen_thresholds": frozen,
        "runtime_minutes": round((time.time() - t0) / 60, 1),
    }
    (results / "run_info.json").write_text(json.dumps(info, indent=2, default=float))
    print(f"\nDone in {info['runtime_minutes']} min")


if __name__ == "__main__":
    main()
