# Bank Account Application Fraud: Cost-Sensitive Modeling

**Question:** Can simple machine-learning models rank bank account applications by fraud risk well enough to focus manual review?

**Answer:** The random forest ranks best (test ROC AUC 0.804). With an illustrative rule that a missed fraud costs 10 times a false alarm, it would flag about **21 of every 1,000 applications** and catch about **23% of fraud**. At the real-world fraud rate, roughly **1 in 8 flags** would be fraud.

**Why it matters:** Banks need to stop fraud without slowing honest customers. Authorized push payment (APP) fraud, where victims are tricked into sending money, was the motivating case for this BUS 598 project. The public data available model a related problem, fraudulent account applications, so the results describe that problem rather than APP payments.

![Random forest permutation importance](rf_variable_importance.png)

Housing status, credit risk score and proposed credit limit carry the most predictive weight. Importance is model- and sample-dependent and is not a causal effect.

## Data

Jesus et al. (2022), [Bank Account Fraud Dataset Suite (NeurIPS 2022), Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022); see also the [dataset documentation](https://github.com/feedzai/bank-account-fraud). The source suite contains one-million-row synthetic datasets; the Base variant has about 1.1029% fraud. The workbook's columns match BAF, but its exact variant and sampling procedure were not recorded.

The working sample has 40,000 applications: 30,000 non-fraud and 10,000 fraud. This **25% fraud rate is a deliberate rebalance**, not the source rate, so results are also reported at the real-world rate.

## Method

| Split | Months | Rows | Fraud | Fraud rate |
|---|---|---:|---:|---:|
| Train | 0–5 | 31,203 | 7,396 | 23.7% |
| Validation | 6 | 4,558 | 1,320 | 29.0% |
| Test | 7 | 4,239 | 1,284 | 30.3% |

- **Chronological split.** Models train on earlier months and are tested on a later month they never saw. `month` defines the split and is not used as a predictor, leaving 15 inputs.
- **Tuning on validation only.** Tree pruning, forest size and KNN neighbor count are chosen by validation ROC AUC.
- **Thresholds chosen by cost.** Each model's alert threshold minimizes expected cost at the 1.1029% real-world fraud rate, assuming a missed fraud costs 10 times a false alarm. The costs are illustrative, not bank loss estimates. Thresholds are frozen before the test month is scored.
- Negative session lengths are treated as missing and filled with the training median.

## Results on held-out month 7

| Model | ROC AUC | PR AUC¹ | Recall | Precision¹ | Flags per 1,000 applications¹ |
|---|---:|---:|---:|---:|---:|
| Random forest (600 trees) | **0.804** | **0.078** | **22.9%** | 11.9% | 21 |
| KNN (k = 51) | 0.793 | 0.061 | 11.1% | 12.3% | 10 |
| Decision tree | 0.771 | 0.071 | 18.1% | 11.7% | 17 |

¹ Estimated at the 1.1029% real-world fraud rate. PR AUC is average precision.

The random forest leads on ROC AUC, PR AUC and recall. On the rebalanced test sample it catches 294 of 1,284 fraud cases with 56 false alarms. KNN is slightly more precise but catches half as much fraud. Full figures, including accuracy on the rebalanced sample, are in [test_results.csv](test_results.csv).

## Limitations

- **Synthetic account applications, not APP payments.** These results do not show APP-fraud detection performance.
- **Real-world-rate figures are estimates.** They reweight test-set error rates to 1.1029% fraud, assuming the rebalancing sampled each class at random. The unknown sampling process means that assumption can't be checked. Scores are not calibrated probabilities.
- **One test month.** A single later month cannot establish stability over time.
- **Not deployment-ready.** Features have not been audited for availability at decision time or for leakage, and sensitive proxies such as age and housing status need a fairness review. Deployment would also need real outcomes, institution-specific costs and review-capacity limits.

## Files and reproduction

- [Paper](APP_Fraud_Paper.pdf) and [presentation](Bank_Account_Fraud_Presentation.pptx). The paper's results table was produced before `month` was removed as a predictor; this README, the presentation and `test_results.csv` show the current results.
- [`test_results.csv`](test_results.csv): held-out results for all three models.
- `data with eliminated variables for working with.xlsx`, sheet `Base potamus experiment`: the 40,000-row sample.
- [`r_script_for_final_paper.R`](r_script_for_final_paper.R): the full analysis.

From this folder, in R:

```r
install.packages(c("readxl", "randomForest", "rpart", "class", "pROC", "ggplot2"))
source("r_script_for_final_paper.R")
```

The script uses seed 123 and writes the test summary, permutation importance and chart to `outputs/`. The committed results were produced with R 4.3.3, randomForest 4.7-1.1 and class 7.3-22. A full run takes about 9 minutes.
