"""Age fairness fix and calibration check for the BAF Base models.

Follow-up to baf_fraud.py. It refits the three chosen models (settings read from
results/run_info.json, so nothing is re-tuned) and answers two questions:

1. The age gap. At a 5% false-positive rate, applicants over 50 are flagged about
   three times as often as younger applicants. Two fixes are tested on LightGBM:
     a. drop customer_age and its strongest proxies, then retrain;
     b. keep the model, but set a separate alert threshold for each age group.
   For each, the script reports how much recall at 5% FPR it costs.

2. Calibration. Are the scores really "roughly probabilities"? Reliability
   curves, Brier scores and calibration slope/intercept on test months 6-7.

Usage (from the repository root, after baf_fraud.py has been run):
    python src/fairness_calibration.py --data data/Base.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baf_fraud import (  # noqa: E402
    AGE_CUTOFF, CATEGORICAL, COLORS, GRID, INK, INK_2, MODEL_LABELS, SEED, TARGET, TARGET_FPR,
    TEST_MONTHS, TRAIN_MONTHS, TUNE_FIT_MONTHS, VALIDATION_MONTH,
    feature_columns, fit_forest, fit_lgbm, fit_logreg, load, recall_at_fpr, threshold_at_fpr,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

N_PROXIES = 3          # strongest age proxies dropped in fix (a)
N_CAL_BINS = 20        # equal-count bins for the reliability curve
FOUR_FIFTHS = 0.8      # a common screening benchmark for disparity ratios


# --------------------------------------------------------------------------- helpers
def group_threshold(neg_scores: np.ndarray, fpr: float) -> float:
    """Lowest threshold that flags at most `fpr` of this group's legitimate applications."""
    k = int(np.floor(fpr * len(neg_scores)))
    if k == 0:
        return np.inf
    return float(np.sort(neg_scores)[::-1][k - 1])


def evaluate(y: np.ndarray, score: np.ndarray, old: np.ndarray, t_old: float, t_young: float) -> dict:
    """Recall, FPRs and precision when each age group has its own threshold."""
    alert = np.where(old, score >= t_old, score >= t_young)
    pos, neg = y == 1, y == 0
    fpr_old = (alert & neg & old).sum() / (neg & old).sum()
    fpr_young = (alert & neg & ~old).sum() / (neg & ~old).sum()
    return {
        "recall": (alert & pos).sum() / pos.sum(),
        "recall_over_50": (alert & pos & old).sum() / (pos & old).sum(),
        "recall_50_or_under": (alert & pos & ~old).sum() / (pos & ~old).sum(),
        "fpr": (alert & neg).sum() / neg.sum(),
        "fpr_over_50": fpr_old,
        "fpr_50_or_under": fpr_young,
        "fpr_ratio_age": min(fpr_old, fpr_young) / max(fpr_old, fpr_young),
        "precision": (alert & pos).sum() / max(alert.sum(), 1),
        "flags_per_1000": 1000 * alert.mean(),
    }


def equal_fpr_thresholds(y, score, old, fpr=TARGET_FPR):
    neg = y == 0
    return group_threshold(score[neg & old], fpr), group_threshold(score[neg & ~old], fpr)


def ratio_thresholds(y, score, old, ratio, fpr=TARGET_FPR):
    """Per-group thresholds giving FPR(<=50) / FPR(>50) = ratio with overall FPR = fpr."""
    neg = y == 0
    n_old, n_young = (neg & old).sum(), (neg & ~old).sum()
    f_old = fpr * (n_old + n_young) / (n_old + ratio * n_young)
    return group_threshold(score[neg & old], f_old), group_threshold(score[neg & ~old], ratio * f_old)


def wilson(k: np.ndarray, n: np.ndarray, z: float = 1.96):
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def calibration_line(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Calibration intercept and slope: logistic regression of y on logit(p). Ideal: 0 and 1."""
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    m = LogisticRegression(C=np.inf, max_iter=1000).fit(lp.reshape(-1, 1), y)
    return float(m.intercept_[0]), float(m.coef_[0, 0])


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "figure.dpi": 100, "savefig.dpi": 180,
    })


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

    info = json.loads((results / "run_info.json").read_text())
    C = float(info["chosen"]["logistic_regression"])
    leaf = int(info["chosen"]["random_forest"])
    leaves, n_trees = (int(v) for v in info["chosen"]["lightgbm"].strip("()").split(","))

    df = load(args.data)
    features = feature_columns(df)
    numeric = [c for c in features if c not in CATEGORICAL]
    parts = {
        "fit": df[df["month"].isin(TUNE_FIT_MONTHS)],
        "val": df[df["month"] == VALIDATION_MONTH],
        "train": df[df["month"].isin(TRAIN_MONTHS)],
        "test": df[df["month"].isin(TEST_MONTHS)],
    }
    y = {k: v[TARGET].to_numpy() for k, v in parts.items()}
    old = {k: (v["customer_age"] > AGE_CUTOFF).to_numpy() for k, v in parts.items()}

    # ---- refit the chosen models (same settings and seed as baf_fraud.py)
    print("Refitting chosen models on months 0-5 ...")
    X_tr, X_te = parts["train"][features], parts["test"][features]
    test_scores = {
        "lightgbm": fit_lgbm(X_tr, y["train"], leaves, n_trees).predict_proba(X_te)[:, 1],
        "random_forest": fit_forest(X_tr, y["train"], leaf, numeric)(X_te),
        "logistic_regression": fit_logreg(X_tr, y["train"], C, numeric)(X_te),
    }
    # month-5 scores from the months 0-4 fit, for thresholds frozen before testing
    val_lgbm = fit_lgbm(parts["fit"][features], y["fit"], leaves, n_trees).predict_proba(parts["val"][features])[:, 1]
    for k, s in test_scores.items():
        print(f"  {MODEL_LABELS[k]:<20} recall@5%FPR={recall_at_fpr(y['test'], s):.4f}  AUC={roc_auc_score(y['test'], s):.4f}")
    s_lgb, yt, ot = test_scores["lightgbm"], y["test"], old["test"]

    # ==================================================================== 1. age
    groups = []
    for split in ["train", "test"]:
        for label, mask in [("over 50", old[split]), ("50 or under", ~old[split])]:
            row = {"split": split, "group": label, "applications": int(mask.sum()),
                   "share": mask.mean(), "fraud_rate": y[split][mask].mean()}
            if split == "test":
                row["mean_lightgbm_score"] = s_lgb[mask].mean()
            groups.append(row)
    groups = pd.DataFrame(groups)
    groups.to_csv(results / "age_groups.csv", index=False)
    print("\n" + groups.round(4).to_string(index=False))

    # ---- fix (a): find age proxies, drop them with customer_age, retrain
    print("\nFinding age proxies ...")
    proxy_feats = [f for f in features if f != "customer_age"]
    age_model = fit_lgbm(parts["train"][proxy_feats], old["train"].astype(int), 31, 300)
    Xp = X_te[proxy_feats].copy()
    base_auc = roc_auc_score(ot, age_model.predict_proba(Xp)[:, 1])
    imp = []
    for col in proxy_feats:
        original = Xp[col].copy()
        Xp[col] = original.sample(frac=1.0, random_state=int(rng.integers(1e9))).to_numpy()
        if col in CATEGORICAL:
            Xp[col] = pd.Categorical(Xp[col], categories=original.cat.categories)
        imp.append({"feature": col, "age_auc_drop": base_auc - roc_auc_score(ot, age_model.predict_proba(Xp)[:, 1])})
        Xp[col] = original
    imp = pd.DataFrame(imp).sort_values("age_auc_drop", ascending=False)
    imp.to_csv(results / "age_proxy_importance.csv", index=False)
    proxies = imp["feature"].head(N_PROXIES).tolist()
    kept = [f for f in features if f not in {"customer_age", *proxies}]
    age_model_after = fit_lgbm(parts["train"][kept], old["train"].astype(int), 31, 300)
    auc_after = roc_auc_score(ot, age_model_after.predict_proba(X_te[kept])[:, 1])
    print(f"  over-50 predictable from other features: AUC {base_auc:.3f}; proxies {proxies}; "
          f"after dropping them AUC {auc_after:.3f}")

    # same protocol as the main script: early stopping on month 5, refit on months 0-5
    m = fit_lgbm(parts["fit"][kept], y["fit"], leaves, 3000, parts["val"][kept], y["val"])
    trees_drop = m.best_iteration_
    val_drop = m.predict_proba(parts["val"][kept])[:, 1]
    s_drop = fit_lgbm(parts["train"][kept], y["train"], leaves, trees_drop).predict_proba(X_te[kept])[:, 1]

    # ---- the comparison, two ways
    rows = []
    def add(option, convention, y_, s_, t_old, t_young):
        rows.append({"option": option, "convention": convention, **evaluate(y_, s_, ot, t_old, t_young)})

    # benchmark convention: thresholds read off the test months, as in the main results table
    t = threshold_at_fpr(yt, s_lgb)
    add("Single threshold (baseline)", "benchmark", yt, s_lgb, t, t)
    t = threshold_at_fpr(yt, s_drop)
    add(f"Drop age + {N_PROXIES} proxies", "benchmark", yt, s_drop, t, t)
    add("Separate thresholds, 0.8 ratio", "benchmark", yt, s_lgb, *ratio_thresholds(yt, s_lgb, ot, FOUR_FIFTHS))
    add("Separate thresholds, equal FPR", "benchmark", yt, s_lgb, *equal_fpr_thresholds(yt, s_lgb, ot))
    # deployment convention: thresholds set on month 5 and frozen before months 6-7
    yv, ov = y["val"], old["val"]
    t = threshold_at_fpr(yv, val_lgbm)
    add("Single threshold (baseline)", "frozen on month 5", yt, s_lgb, t, t)
    t = threshold_at_fpr(yv, val_drop)
    add(f"Drop age + {N_PROXIES} proxies", "frozen on month 5", yt, s_drop, t, t)
    neg_v = yv == 0
    n_o, n_y = (neg_v & ov).sum(), (neg_v & ~ov).sum()
    f_o = TARGET_FPR * (n_o + n_y) / (n_o + FOUR_FIFTHS * n_y)
    add("Separate thresholds, 0.8 ratio", "frozen on month 5", yt, s_lgb,
        group_threshold(val_lgbm[neg_v & ov], f_o), group_threshold(val_lgbm[neg_v & ~ov], FOUR_FIFTHS * f_o))
    add("Separate thresholds, equal FPR", "frozen on month 5", yt, s_lgb, *equal_fpr_thresholds(yv, val_lgbm, ov))
    fair = pd.DataFrame(rows)
    base = fair[fair["option"].str.startswith("Single")].set_index("convention")["recall"]
    fair["recall_cost_pts"] = 100 * (fair["convention"].map(base) - fair["recall"])
    fair.to_csv(results / "age_fairness_fix.csv", index=False)
    print("\n" + fair[["option", "convention", "recall", "recall_cost_pts", "fpr", "fpr_over_50",
                       "fpr_50_or_under", "fpr_ratio_age", "precision"]].round(4).to_string(index=False))

    # ---- trade-off curve: overall FPR held at 5%, ratio pushed from baseline to parity
    base_ratio = fair.loc[0, "fpr_ratio_age"]
    curve = []
    for r in np.linspace(base_ratio, 1.0, 41):
        curve.append({"target_ratio": r, **evaluate(yt, s_lgb, ot, *ratio_thresholds(yt, s_lgb, ot, r))})
    curve = pd.DataFrame(curve)
    curve.to_csv(results / "age_tradeoff_curve.csv", index=False)

    # ============================================================= 2. calibration
    print("\nCalibration on test months 6-7 ...")
    prevalence = yt.mean()
    cal_rows, bin_rows = [], []
    for k, s in test_scores.items():
        intercept, slope = calibration_line(yt, s)
        bins = pd.qcut(pd.Series(s).rank(method="first"), N_CAL_BINS, labels=False).to_numpy()
        for b in range(N_CAL_BINS):
            mk = bins == b
            n, fr = int(mk.sum()), int(yt[mk].sum())
            lo, hi = wilson(np.array(fr), np.array(n))
            bin_rows.append({"model": MODEL_LABELS[k], "bin": b + 1, "applications": n,
                             "mean_score": s[mk].mean(), "observed_rate": fr / n, "ci_low": lo, "ci_high": hi})
        b_df = pd.DataFrame([r for r in bin_rows if r["model"] == MODEL_LABELS[k]])
        brier = brier_score_loss(yt, s)
        brier_ref = prevalence * (1 - prevalence)
        cal_rows.append({
            "model": MODEL_LABELS[k],
            "brier": brier,
            "brier_constant_rate": brier_ref,
            "brier_skill": 1 - brier / brier_ref,
            "log_loss": log_loss(yt, np.clip(s, 1e-6, 1 - 1e-6)),
            "mean_score": s.mean(),
            "observed_rate": prevalence,
            "calibration_intercept": intercept,
            "calibration_slope": slope,
            "ece_20_bins": float((b_df["applications"] * (b_df["mean_score"] - b_df["observed_rate"]).abs()).sum()
                                 / b_df["applications"].sum()),
        })
    for label, mask in [("over 50", ot), ("50 or under", ~ot)]:
        cal_rows.append({"model": f"LightGBM, age {label}", "brier": brier_score_loss(yt[mask], s_lgb[mask]),
                         "mean_score": s_lgb[mask].mean(), "observed_rate": yt[mask].mean()})
    cal = pd.DataFrame(cal_rows)
    cal.to_csv(results / "calibration_summary.csv", index=False)
    pd.DataFrame(bin_rows).to_csv(results / "calibration_bins.csv", index=False)
    print(cal.round(5).to_string(index=False))

    # ==================================================================== figures
    style()
    bins = pd.DataFrame(bin_rows)

    # reliability diagram (log-log: scores span two orders of magnitude)
    fig, ax = plt.subplots(figsize=(8, 5.6))
    lo_lim, hi_lim = 1e-4, 0.6
    ax.plot([lo_lim, hi_lim], [lo_lim, hi_lim], color=INK_2, lw=1, ls="--", zorder=1)
    for k in ["logistic_regression", "random_forest", "lightgbm"]:
        b = bins[bins["model"] == MODEL_LABELS[k]]
        row = cal[cal["model"] == MODEL_LABELS[k]].iloc[0]
        obs = b["observed_rate"].clip(lower=lo_lim)
        if k == "lightgbm":
            ax.errorbar(b["mean_score"], obs, yerr=[obs - b["ci_low"].clip(lower=lo_lim), b["ci_high"] - obs],
                        fmt="none", ecolor=COLORS[k], elinewidth=1, alpha=0.6, zorder=2)
        ax.plot(b["mean_score"], obs, "-o", color=COLORS[k], lw=2, ms=6, mec="white", mew=0.8, zorder=3,
                label=f"{MODEL_LABELS[k]} (Brier {row['brier']:.4f}, slope {row['calibration_slope']:.2f})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo_lim, hi_lim)
    ax.set_ylim(lo_lim, hi_lim)
    pct = matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:g}%")
    ax.xaxis.set_major_formatter(pct)
    ax.yaxis.set_major_formatter(pct)
    fig.canvas.draw()
    (x0, y0), (x1, y1) = ax.transData.transform([(0.01, 0.01), (0.1, 0.1)])
    ax.text(0.2, 0.16, "perfect calibration", rotation=np.degrees(np.arctan2(y1 - y0, x1 - x0)),
            rotation_mode="anchor", fontsize=9, color=INK_2, ha="center", va="top")
    ax.set_xlabel("Mean predicted fraud probability (20 equal-count bins)")
    ax.set_ylabel("Observed fraud rate in the bin")
    fig.suptitle("Calibration on test months 6–7", x=0.01, ha="left", color=INK, fontsize=12)
    ax.set_title(f"Log scales. Bars: 95% interval for LightGBM. Brier score of always predicting the "
                 f"{prevalence:.2%} rate: {prevalence * (1 - prevalence):.4f}", loc="left", color=INK_2, fontsize=9)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(figures / "calibration.png")
    plt.close(fig)

    # age trade-off: recall at 5% overall FPR vs FPR ratio
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.plot(curve["fpr_ratio_age"], 100 * curve["recall"], color=COLORS["lightgbm"], lw=2, zorder=2,
            label="LightGBM, separate thresholds by age")
    bench = fair[fair["convention"] == "benchmark"].reset_index(drop=True)
    marks = [(0, COLORS["lightgbm"], "o", "single threshold\n(today)", (6, -18), "left"),
             (1, COLORS["random_forest"], "s", f"drop age + {N_PROXIES} proxies,\nsingle threshold", (8, -22), "left"),
             (2, COLORS["lightgbm"], "o", "0.8 ratio", (0, 10), "center"),
             (3, COLORS["lightgbm"], "o", "equal FPR\n(parity)", (4, -24), "right")]
    for i, color, marker, text, offset, ha in marks:
        r = bench.loc[i]
        ax.plot(r["fpr_ratio_age"], 100 * r["recall"], marker, ms=9, color=color, mec="white", mew=2, zorder=5)
        ax.annotate(f"{text}: {100 * r['recall']:.1f}%", (r["fpr_ratio_age"], 100 * r["recall"]),
                    textcoords="offset points", xytext=offset, ha=ha, va="center", fontsize=9, color=INK)
    ax.axvline(FOUR_FIFTHS, color=INK_2, lw=1, ls=":")
    ax.set_xlim(0.2, 1.05)
    lo_r = 100 * min(curve["recall"].min(), bench["recall"].min())
    hi_r = 100 * max(curve["recall"].max(), bench["recall"].max())
    ax.set_ylim(np.floor(lo_r - 3), np.ceil(hi_r + 3))
    ax.set_xlabel("False-positive-rate ratio, age 50 or under ÷ over 50 (1.0 = parity)")
    ax.set_ylabel("Recall at 5% overall FPR (%)")
    fig.suptitle("Closing the age gap: what it costs in fraud caught", x=0.01, ha="left", color=INK, fontsize=12)
    ax.set_title("Test months 6–7. Overall false-positive rate held at 5% throughout",
                 loc="left", color=INK_2, fontsize=10)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(figures / "age_fairness_tradeoff.png")
    plt.close(fig)

    run = {
        "age_proxies_dropped": proxies,
        "age_auc_from_other_features": base_auc,
        "age_auc_after_dropping_proxies": auc_after,
        "lightgbm_trees_without_age_proxies": int(trees_drop),
        "runtime_minutes": round((time.time() - t0) / 60, 1),
    }
    (results / "fairness_calibration_info.json").write_text(json.dumps(run, indent=2, default=float))
    print(f"\nDone in {run['runtime_minutes']} min")


if __name__ == "__main__":
    main()
