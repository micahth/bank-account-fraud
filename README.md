# Bank Account Application Fraud: Benchmarking and Cost-Sensitive Thresholds

**Question:** How well can standard machine-learning models rank bank account applications by fraud risk, and where should a bank set the alert threshold once the costs of missed fraud and false alarms are taken into account?

**Answer:** On the full 1,000,000-row Bank Account Fraud (BAF) Base dataset, trained on months 0–5 and tested on months 6–7, **LightGBM catches 55.0% of fraud at a 5% false-positive rate** (95% CI 53.0–56.7%). The random forest catches 51.5% and logistic regression 51.2%. LightGBM's lead of about 3.5 percentage points over both holds up under a paired bootstrap; the random forest and logistic regression cannot be told apart.

With a missed fraud assumed to cost 10 times a false alarm, a threshold chosen on month 5 and frozen before testing flags **33 of every 1,000 applications**, catches **43% of fraud**, and makes **about 1 in 5.5 flags** a true fraud. That cuts expected cost by 23% compared with flagging nobody, and it comes within 1% of the best threshold that could have been picked with hindsight.

Applicants over 50 get about three times as many false alarms as younger applicants. **Separate alert thresholds by age close that gap for 1.6 points of recall** (55.0% to 53.4%). Dropping age and its proxies is the worse fix: it costs 6.7 points and still leaves older applicants flagged 1.5 times as often. LightGBM's scores also check out as probabilities in shape (calibration slope 0.97), although they run about 16% low on the test months because fraud became more common.

| | |
|---|---|
| ![Precision-recall curves](figures/precision_recall.png) | ![Cost versus threshold](figures/cost_vs_threshold.png) |

## Data

Jesus et al. (2022), [Bank Account Fraud Dataset Suite (NeurIPS 2022), Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022). The data are synthetic: the authors generated them from a real, anonymized bank account opening dataset, so the results describe account-opening fraud, not payment fraud. This project uses the **Base** variant at its real fraud rate, with no resampling. `data/README.md` explains how to get the file and gives its checksum.

| Split | Months | Applications | Fraud | Fraud rate |
|---|---|---:|---:|---:|
| Train | 0–5 | 794,989 | 8,151 | 1.03% |
| Test | 6–7 | 205,011 | 2,878 | 1.40% |

The fraud rate rises over time, from 0.87% in month 2 to 1.47% in month 7 ([rows_by_month.csv](results/rows_by_month.csv)). So the test months differ from training in a way that matters.

## Method

- **Benchmark protocol.** The split (train on the first six months, test on the last two) and the headline metric (recall at 5% false-positive rate) follow [Jesus et al. (2022)](https://arxiv.org/abs/2211.13358), so the results can be compared with published work. As in the authors' example code, the 5% point is read off each model's ROC curve on the test data.
- **Tuning without touching the test months.** Each model's candidate settings were fit on months 0–4 and compared on month 5. The winner was then refit on months 0–5 ([validation_tuning.csv](results/validation_tuning.csv)).
  - Logistic regression: L2 penalty, C ∈ {0.01, 0.1, 1}. Missing values are median-imputed with missing-value flags, categories are one-hot encoded and numbers are standardized.
  - Random forest: 300 trees, each on a 25% bootstrap sample, min_samples_leaf ∈ {20, 100, 400}.
  - LightGBM: native categorical handling, learning rate 0.05, num_leaves ∈ {15, 31, 63}, with the number of trees set by early stopping on month 5.
- **Missing values.** The BAF datasheet marks missing values with −1 in five columns and with negative values in `intended_balcon_amount`. These are treated as missing rather than as real numbers. `device_fraud_count` is constant in Base and is dropped. `month` defines the split and is not a predictor, which leaves 29 inputs.
- **Cost-based threshold.** Each model's alert threshold minimizes expected cost on month 5, with a missed fraud costing 10 and a false alarm costing 1. The threshold is frozen and then applied unchanged to months 6–7. The costs are illustrative, not bank loss estimates, so ratios of 5, 20 and 50 are also reported.
- **Uncertainty.** The 95% intervals come from 500 paired bootstrap resamples of the test applications.

## Results on held-out months 6–7

| Model | Recall at 5% FPR | 95% CI | ROC AUC | PR AUC | Age FPR ratio¹ |
|---|---:|---:|---:|---:|---:|
| **LightGBM** (63 leaves, 160 trees) | **55.0%** | 53.0–56.7% | **0.894** | **0.192** | 0.32 |
| Random forest (300 trees, min leaf 20) | 51.5% | 49.7–53.3% | 0.878 | 0.178 | 0.30 |
| Logistic regression (C = 0.1) | 51.2% | 49.4–53.0% | 0.883 | 0.167 | 0.34 |

¹ Predictive equality, the BAF paper's fairness metric: the false-positive rate of applicants aged 50 or under divided by that of applicants over 50, at the 5% FPR threshold. 1.0 means parity.

**How this compares with published results.** The BAF paper reports LightGBM on Base only as a scatter plot of 100 hyperparameter settings, not as one number. Independent public replications that use the same split report about 0.55 for LightGBM, so 55.0% falls in the expected range. The paper also notes that the best Base models sit around a 0.3 FPR ratio, and that matches these results too.

**Gradient boosting wins, by a modest but real margin.** The paired bootstrap puts LightGBM 3.5 points ahead of the random forest (CI 2.3–4.8) and 3.8 points ahead of logistic regression (CI 2.4–5.1). The random forest and logistic regression are within 0.4 points of each other ([bootstrap_recall_ci.csv](results/bootstrap_recall_ci.csv)). LightGBM is also cheaper here: its final fit took 14 seconds, against nearly 2 minutes for the forest. LightGBM leads in both test months ([test_by_month.csv](results/test_by_month.csv)), and every model does a little better in month 7 than in month 6.

**Thresholds drift.** A threshold set on month 5 to give a 5% false-positive rate produced a 7.2% false-positive rate on months 6–7 for LightGBM, catching 61.7% of fraud. The ranking holds up, but the score scale moves as the fraud rate rises. A deployed model would need its threshold rechecked on recent data, at least monthly.

**Age.** At the 5% operating point, applicants over 50 are flagged about three times as often as younger applicants (14.4% against 4.6% false-positive rate for LightGBM). Age itself is not among the top predictors, but the gap is large, and it is the kind of disparity the BAF suite was built to expose. The next section tests two ways to close it.

### Fixing the age gap

Part of the gap is real risk showing through. Applicants over 50 are only 4% of the test months, but their fraud rate is 4.43%, against 1.28% for everyone else ([age_groups.csv](results/age_groups.csv)). A model that ranks risk well will flag more of them. That still does not make three times the false alarms acceptable, so I tested two fixes on LightGBM ([fairness_calibration.py](src/fairness_calibration.py)):

- **Drop age and its proxies.** Even without `customer_age`, a model can tell from the other 28 inputs whether an applicant is over 50, with an ROC AUC of 0.88. The strongest proxies are `date_of_birth_distinct_emails_4w`, `employment_status` and `housing_status` ([age_proxy_importance.csv](results/age_proxy_importance.csv)). I dropped all four columns and retrained with the same protocol: early stopping on month 5, then a refit on months 0–5.
- **Separate thresholds by age group.** Keep the model and give each group its own alert threshold, chosen so that both groups have the same false-positive rate while the overall rate stays at 5%.

![Recall versus FPR ratio](figures/age_fairness_tradeoff.png)

| LightGBM, test months 6–7, overall FPR 5% | Recall | Recall cost | FPR over 50 | FPR 50 or under | FPR ratio | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Single threshold (today) | **55.0%** | – | 14.4% | 4.6% | 0.32 | 13.6% |
| Drop age + 3 proxies | 48.3% | 6.7 pts | 7.2% | 4.9% | 0.68 | 12.1% |
| Separate thresholds, 0.8 ratio | 53.6% | 1.4 pts | 6.2% | 5.0% | 0.80 | 13.2% |
| Separate thresholds, equal FPR | 53.4% | **1.6 pts** | 5.0% | 5.0% | **1.00** | 13.2% |

**Removing proxies loses on both counts.** It gives up 6.7 points of recall, about 194 of the 2,878 test frauds, and only gets about halfway to parity. Age is spread thinly across many inputs: with the four columns gone, the rest still predict over-50 status with an AUC of 0.77.

**Separate thresholds reach parity for 1.6 points**, about 46 frauds. That is cheap because older applicants are a small share of the flags, so moving their threshold hardly changes the total. But the cost is not shared evenly. Recall on over-50 fraud falls from 72.7% to 47.4% (261 caught to 170), while recall for younger applicants rises from 52.5% to 54.3% (1,322 to 1,367). Equal false-alarm rates mean catching fewer frauds in the group where fraud is most common. Whether that trade is right is a policy decision, not a modeling one.

The fix also survives a realistic test. With thresholds set on month 5 and frozen, the equal-FPR version still gets a 0.91 ratio on months 6–7 (from 0.34) and costs 1.1 points of recall (61.7% to 60.6%). As with the single threshold, though, overall FPR drifts up to 7.3% ([age_fairness_fix.csv](results/age_fairness_fix.csv)).

One caveat matters in financial services: separate thresholds use age directly when the decision is made. U.S. fair-lending rules restrict how age can be used in credit decisions, so a bank would need legal and compliance review before deploying age-specific cutoffs. A softer target such as the 0.8 ratio (1.4 points) might be easier to defend.

### Cost-based threshold (missed fraud = 10 × false alarm)

| Model | Frozen threshold | Flags per 1,000 | Recall | Precision | Cost per 1,000 apps² |
|---|---:|---:|---:|---:|---:|
| **LightGBM** | 0.068 | 33 | **42.6%** | **18.1%** | **107.7** |
| Random forest | 0.061 | 33 | 40.7% | 17.4% | 110.4 |
| Logistic regression | 0.057 | 30 | 37.1% | 17.2% | 113.4 |

² Flagging nobody costs 140.4 per 1,000 applications on the test months. The best LightGBM threshold chosen with hindsight on the test months would cost 107.0, so the frozen month-5 choice gives up less than 1%.

The cost chart above shows why: the cost curve is flat near its minimum, and the month-5 and test curves bottom out in nearly the same place. The cost-optimal threshold of about 0.07 is close to the textbook 1/11 ≈ 0.09 for a calibrated model at a 10:1 cost ratio. That is not a coincidence. The models were trained at the real fraud rate, so their scores are already roughly probabilities, with no prevalence correction needed. For LightGBM, at least, the next section shows that this holds. At other cost ratios the frozen threshold also stays within about 2% of the hindsight optimum ([cost_sensitivity.csv](results/cost_sensitivity.csv)). At a 50:1 ratio, for example, LightGBM flags 172 per 1,000 and catches 79% of fraud.

### Are the scores probabilities?

A calibration check on the test months backs up most of the claim above, with one exception ([calibration_summary.csv](results/calibration_summary.csv), [calibration_bins.csv](results/calibration_bins.csv)).

![Calibration curves](figures/calibration.png)

| Model | Brier score | Brier skill³ | Calibration slope⁴ | Average score | Observed fraud rate |
|---|---:|---:|---:|---:|---:|
| **LightGBM** | **0.0124** | **10.1%** | **0.97** | 1.18% | 1.40% |
| Random forest | 0.0128 | 7.3% | 1.45 | 1.33% | 1.40% |
| Logistic regression | 0.0128 | 7.7% | 1.03 | 0.91% | 1.40% |

³ Improvement over always predicting the test fraud rate of 1.40% (Brier score 0.0138). With fraud this rare every Brier score is small, so the skill score is the easier number to read.
⁴ Slope from a logistic regression of the outcome on the logit of the score. 1.0 means the scores spread out exactly as much as the true risk does.

**LightGBM's scores behave like probabilities, but they read low.** Their slope is 0.97, and across 20 equal-sized score bins they miss the observed fraud rate by 0.25 percentage points on average. Overall, though, the average score is 1.18% against an observed 1.40%. Fraud became more common after the training months, which is the same drift that moved the 5% FPR threshold. It also helps explain why the cost-optimal threshold of about 0.07 sits below the textbook 0.09.

**Logistic regression has the right slope (1.03) but runs further low**, averaging 0.91%.

**The random forest is the exception.** A slope of 1.45 means its scores are bunched too close together. It overstates risk in the middle of the range and understates it at the top: its highest bin averages 8.2% against an observed 13.7%. Its scores should not be read as probabilities without recalibration, for example isotonic regression fit on month 5. Its ranking, and with it recall at 5% FPR, is unaffected.

### What drives the scores

![LightGBM permutation importance](figures/feature_importance.png)

Housing status, device operating system, a valid home phone, having other cards and months at the previous address carry the most weight in LightGBM's permutation importance (the drop in test ROC AUC when one feature is shuffled; [lightgbm_permutation_importance.csv](results/lightgbm_permutation_importance.csv)). Importance describes this model on this data and is not a causal effect.

## What changed from the course version

The first version of this project, written in R for BUS 598, used a 40,000-row sample rebalanced to 25% fraud from an unrecorded BAF variant and sampling procedure. Its real-world-rate figures were therefore reweighted estimates. This rebuild uses all 1,000,000 Base rows at their real fraud rate, so that caveat no longer applies. The original paper, presentation, R script and sample are kept in [`archive/course-version-r/`](archive/course-version-r/).

| | Course version (R) | This version (Python) |
|---|---|---|
| Data | 40,000-row sample, 25% fraud | 1,000,000 rows, real rate (1.1%) |
| Test | Month 7 | Months 6–7 (BAF protocol) |
| Models | Decision tree, KNN, random forest | Logistic regression, random forest, LightGBM |
| Headline metric | ROC AUC (best 0.804) | Recall at 5% FPR (best 55.0%), ROC AUC 0.894 |
| Uncertainty | None | Paired bootstrap CIs |
| Fairness | Flagged as a concern | Measured (age FPR ratio), two fixes tested |
| Calibration | Not checked | Reliability curves, Brier scores |

## Limitations

- **Synthetic account applications.** BAF mimics a real dataset, but these numbers are not evidence of how a model would perform at a particular bank, and they say nothing about payment fraud such as authorized push payment (APP) scams.
- **Two test months.** That is better than one, but it is still a short window, and the drift seen in thresholds suggests performance would need ongoing monitoring.
- **Illustrative costs.** The 10:1 ratio is an assumption. Real costs would include investigator time, customer attrition from false alarms and fraud losses that vary by case.
- **Light tuning.** Each model had a three-point grid. More thorough tuning (for example with Optuna) might add a point or two of recall, but probably would not change the ordering.
- **Not deployment-ready.** Features have not been audited for availability at decision time. Age-specific thresholds close the false-positive gap cheaply, but they use age directly and would need legal review. Proxies such as housing status would need a fairness review before any real use.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put Base.csv in data/ (see data/README.md)
python src/baf_fraud.py --data data/Base.csv
python src/fairness_calibration.py --data data/Base.csv   # age fix + calibration; run after baf_fraud.py
```

The script uses seed 123 and writes every table to `results/` and every chart to `figures/`. The committed results come from Python 3.13, scikit-learn 1.9.1 and LightGBM 4.7.0 ([run_info.json](results/run_info.json)). A full run takes about 10 minutes on two CPU cores, most of it for the random forest. `fairness_calibration.py` reads the chosen settings from `results/run_info.json`, refits the same models and takes about 4 more minutes.

## Citation

If you use this analysis, please cite it as (APA 7th edition):

Holmquist, M. T. (2026). *Bank account application fraud: Benchmarking and cost-sensitive thresholds* [Computer software]. GitHub. https://github.com/micahth/bank-account-fraud

The data come from:

Jesus, S., Pombal, J., Alves, D., Cruz, A., Saleiro, P., Ribeiro, R. P., Gama, J., & Bizarro, P. (2022). Turning the tables: Biased, imbalanced, dynamic tabular datasets for ML evaluation. *Advances in Neural Information Processing Systems, 35*. https://proceedings.neurips.cc/paper_files/paper/2022/hash/d9696563856bd350e4e7ac5e5812f23c-Abstract-Datasets_and_Benchmarks.html

Data license CC BY-NC-SA 4.0; code license MIT.

The same citation is in [`CITATION.cff`](CITATION.cff), so GitHub's **Cite this repository** button (in the About sidebar) gives it in APA and BibTeX.
